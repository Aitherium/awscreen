"""Unified 3-Tier OmniVision & Screen Grounding Fast Path.

Replaces cold-waking a heavy PyTorch OmniParser/VLM container with a tiered pipeline
wired directly to awzeal's already-resident 27L ViT mmproj:

* **Tier 0 (0ms GPU)** -- Structured accessibility & DOM trees:
  Windows UIA (:mod:`awscreen.uia`), browser DOM (:mod:`awscreen.dom`), and Linux
  AT-SPI (:class:`AtSpiSnapshot` / :func:`walk_atspi_focused_window`). When Tier 0
  satisfies a lookup, zero pixels hit the GPU.
* **Tier 1 (0ms GPU)** -- Lightweight CPU box + OCR region proposal:
  :mod:`awscreen.regions` (``TesseractTsvProposer``, ``BlobProposer``,
  ``AdaptiveGridProposer`` -- never waking ``OmniParser:8191``) plus
  :mod:`awscreen.ocr` (``TesseractTsvProvider`` + ``assign_lines``) and
  :mod:`awscreen.neurons` heuristics. High-confidence text/label matches return
  immediately with 0ms GPU.
* **Tier 2 (Resident mmproj)** -- Set-of-Mark (SoM) grounding:
  Renders numbered bounding-box marks onto a single downscaled frame and sends ONE
  request to awzeal's already-resident 27L ViT mmproj (``/v1/chat/completions`` with
  ``image_url``, ``X-Priority: critical``, ``X-Caller-Priority: 0``,
  ``enable_thinking: false``) on 5090 ``:8098`` or awnix0 ``:10000``.
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

from .dom import DomSnapshot
from .merge import iou
from .neurons import guess_role, run_neurons
from .ocr import OcrProvider, TesseractTsvProvider, assign_lines
from .regions import AdaptiveGridProposer, BlobProposer, TesseractTsvProposer, propose
from .state import INTERACTIVE_ROLES, ROLES
from .uia import (
    STRUCTURAL_CONTROL_TYPES,
    UiaSnapshot,
    UiaUnavailableError,
    role_for_control_type,
    walk_focused_window,
)

# ── AT-SPI (Linux Tier 0) ────────────────────────────────────────────────────

ATSPI_SCHEMA = "awscreen.atspi/1"

_ATSPI_ROLE = {
    "push button": "button",
    "pushbutton": "button",
    "toggle button": "button",
    "button": "button",
    "text": "input",
    "entry": "input",
    "password text": "input",
    "spin button": "input",
    "link": "link",
    "label": "text",
    "static": "text",
    "heading": "text",
    "icon": "icon",
    "image": "image",
    "menu item": "menuitem",
    "check menu item": "menuitem",
    "radio menu item": "menuitem",
    "check box": "checkbox",
    "checkbox": "checkbox",
    "radio button": "radio",
    "combo box": "combobox",
    "page tab": "tab",
    "slider": "slider",
    "list item": "listitem",
    "tree item": "listitem",
    "table cell": "listitem",
}

_ATSPI_STRUCTURAL = frozenset({
    "frame", "panel", "filler", "scroll pane", "scroll bar", "menu bar",
    "tool bar", "status bar", "separator", "window", "application", "desktop frame",
    "split pane", "viewport", "document frame", "layered pane", "root pane",
})


class AtSpiUnavailableError(RuntimeError):
    """Linux AT-SPI bridge is unavailable; the message explains why."""


@dataclass
class AtSpiSnapshot:
    """Recorded or live Linux AT-SPI accessibility tree."""

    nodes: List[dict] = field(default_factory=list)
    window: dict = field(default_factory=dict)
    source: str = "fixture"
    image_scale: float = 1.0
    schema: str = ATSPI_SCHEMA

    @classmethod
    def from_dict(cls, d: Any) -> "AtSpiSnapshot":
        if isinstance(d, (list, tuple)):
            d = {"nodes": list(d)}
        if not isinstance(d, dict):
            raise ValueError("AT-SPI snapshot must be a dict or node list")
        scale = float(d.get("image_scale") or 1.0)
        if scale <= 0:
            raise ValueError("AT-SPI image_scale must be positive")
        nodes: List[dict] = []
        for n in d.get("nodes") or []:
            if not isinstance(n, dict):
                continue
            rect = n.get("rect")
            if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                continue
            try:
                rect = [int(round(float(v))) for v in rect]
            except (TypeError, ValueError):
                continue
            nodes.append({
                "name": str(n.get("name") or "").strip(),
                "role": str(n.get("role") or n.get("control_type") or "").strip(),
                "rect": rect,
                "is_enabled": bool(n.get("is_enabled", True)),
                "text": str(n.get("text") or "").strip(),
                "depth": int(n.get("depth") or 0),
            })
        return cls(
            nodes=nodes,
            window=dict(d.get("window") or {}),
            source=str(d.get("source") or "fixture"),
            image_scale=scale,
        )


def walk_atspi_focused_window(platform: Optional[str] = None,
                              max_nodes: int = 800,
                              max_depth: int = 24) -> AtSpiSnapshot:
    """Walk the focused Linux window via AT-SPI (pyatspi), or raise AtSpiUnavailableError."""
    plat = platform or sys.platform
    if not plat.startswith("linux"):
        raise AtSpiUnavailableError(f"AT-SPI is Linux-only (platform={plat!r})")
    try:
        import pyatspi  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise AtSpiUnavailableError(
            f"pyatspi not importable ({type(exc).__name__}: {exc})"
        ) from exc
    try:
        desktop = pyatspi.Registry.getDesktop(0)
    except Exception as exc:  # noqa: BLE001
        raise AtSpiUnavailableError(f"AT-SPI desktop unavailable: {exc}") from exc

    active_win = None
    for app in desktop:
        if app is None:
            continue
        for win in app:
            if win is None:
                continue
            try:
                st = win.getState()
                if st.contains(pyatspi.STATE_ACTIVE):
                    active_win = win
                    break
            except Exception:  # noqa: BLE001
                continue
        if active_win is not None:
            break
    if active_win is None:
        raise AtSpiUnavailableError("AT-SPI: no active window found")

    nodes: List[dict] = []
    stack = [(active_win, 0)]
    while stack and len(nodes) < max_nodes:
        acc, depth = stack.pop()
        try:
            comp = acc.queryComponent()
            ext = comp.getExtents(pyatspi.DESKTOP_COORDS)
            st = acc.getState()
            if ext.width > 0 and ext.height > 0 and st.contains(pyatspi.STATE_VISIBLE):
                nodes.append({
                    "name": str(getattr(acc, "name", "") or "").strip(),
                    "role": str(acc.getRoleName() or "").strip(),
                    "rect": [int(ext.x), int(ext.y), int(ext.width), int(ext.height)],
                    "is_enabled": bool(st.contains(pyatspi.STATE_ENABLED)),
                    "depth": depth,
                })
        except Exception:  # noqa: BLE001
            pass
        if depth >= max_depth:
            continue
        try:
            for i in range(acc.childCount - 1, -1, -1):
                child = acc.getChildAtIndex(i)
                if child is not None:
                    stack.append((child, depth + 1))
        except Exception:  # noqa: BLE001
            continue
    if not nodes:
        raise AtSpiUnavailableError("AT-SPI walked active window and found no visible nodes")
    return AtSpiSnapshot(
        nodes=nodes,
        window={"title": str(getattr(active_win, "name", "") or "")},
        source="pyatspi",
    )


# ── Unified OmniVision Data Model ────────────────────────────────────────────

@dataclass
class OmniElement:
    """One detected UI element, compatible with both awscreen and mcp_omniparser."""

    id: int
    bbox_px: List[int]                   # [x1, y1, x2, y2] in image pixels
    bbox: List[float]                    # [x1, y1, x2, y2] normalized 0..1
    element_type: str = "other"          # button|input|text|icon|link|...
    caption: str = ""
    ocr_text: str = ""
    confidence: float = 0.5
    interactable: bool = False
    tier: str = "tier1"                  # tier0|tier1|tier2_som
    source: str = "cv"                   # dom|uia|atspi|ocr|blobs|grid|som_mmproj

    @property
    def center_px(self) -> Tuple[int, int]:
        return (
            (self.bbox_px[0] + self.bbox_px[2]) // 2,
            (self.bbox_px[1] + self.bbox_px[3]) // 2,
        )

    def to_omniparser_dict(self) -> dict:
        cx, cy = self.center_px
        return {
            "id": self.id,
            "element_type": self.element_type,
            "bbox_px": list(self.bbox_px),
            "bbox": [round(v, 4) for v in self.bbox],
            "center_px": [cx, cy],
            "caption": self.caption or self.ocr_text,
            "label": self.caption or self.ocr_text,
            "ocr_text": self.ocr_text,
            "confidence": round(float(self.confidence), 3),
            "interactable": bool(self.interactable),
            "tier": self.tier,
            "source": self.source,
        }


@dataclass
class OmniParseResult:
    success: bool
    image_width: int
    image_height: int
    elements: List[OmniElement] = field(default_factory=list)
    tier_used: str = "tier1"
    tiers_tried: List[dict] = field(default_factory=list)
    duration_ms: float = 0.0
    gpu_ms: float = 0.0
    endpoint: str = ""
    model: str = ""
    error: str = ""

    def to_omniparser_dict(self) -> dict:
        els = [e.to_omniparser_dict() for e in self.elements]
        return {
            "success": self.success,
            "engine": "omnivision-3tier",
            "tier_used": self.tier_used,
            "tiers_tried": self.tiers_tried,
            "element_count": len(els),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "image_size": f"{self.image_width}x{self.image_height}",
            "duration_ms": round(self.duration_ms, 1),
            "gpu_ms": round(self.gpu_ms, 1),
            "endpoint": self.endpoint,
            "model": self.model,
            "buttons": len([e for e in els if e["element_type"] == "button"]),
            "inputs": len([e for e in els if e["element_type"] == "input"]),
            "text_elements": len([e for e in els if e["element_type"] == "text"]),
            "icons": len([e for e in els if e["element_type"] == "icon"]),
            "elements": els,
            **({"error": self.error} if self.error else {}),
        }


@dataclass
class OmniFindResult:
    found: bool
    description: str
    element: Optional[OmniElement] = None
    click_target: Optional[Dict[str, int]] = None
    confidence: float = 0.0
    tier_used: str = "tier1"
    tiers_tried: List[dict] = field(default_factory=list)
    mark_id: Optional[int] = None
    reason: str = ""
    duration_ms: float = 0.0
    gpu_ms: float = 0.0
    endpoint: str = ""
    model: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        out: Dict[str, Any] = {
            "found": self.found,
            "engine": "omnivision-3tier",
            "description": self.description,
            "tier_used": self.tier_used,
            "tiers_tried": self.tiers_tried,
            "confidence": round(float(self.confidence), 3),
            "duration_ms": round(self.duration_ms, 1),
            "gpu_ms": round(self.gpu_ms, 1),
            "mark_id": self.mark_id,
            "reason": self.reason,
            "endpoint": self.endpoint,
            "model": self.model,
            "click_target": self.click_target,
            "element": self.element.to_omniparser_dict() if self.element else None,
        }
        if self.error:
            out["error"] = self.error
        return out


# ── Helpers ──────────────────────────────────────────────────────────────────

def _load_image(image: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    p = Path(image)
    if not p.is_file():
        raise FileNotFoundError(f"Screenshot not found: {image}")
    with Image.open(p) as raw:
        return raw.convert("RGB")


def _norm_bbox(box: Sequence[int], w: int, h: int) -> List[float]:
    fw, fh = float(max(1, w)), float(max(1, h))
    return [
        max(0.0, min(1.0, box[0] / fw)),
        max(0.0, min(1.0, box[1] / fh)),
        max(0.0, min(1.0, box[2] / fw)),
        max(0.0, min(1.0, box[3] / fh)),
    ]


def _clamp_box(box: Sequence[int], w: int, h: int) -> Optional[List[int]]:
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(0, min(w, int(box[2])))
    y2 = max(0, min(h, int(box[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _tokenize(text: str) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if t]


_ROLE_SYNONYMS = {
    "button": {"button", "btn"},
    "input": {"input", "field", "box", "textbox", "textarea", "entry"},
    "link": {"link", "hyperlink", "url", "anchor"},
    "icon": {"icon", "glyph", "symbol"},
    "text": {"text", "label", "heading", "title"},
    "checkbox": {"checkbox", "check", "toggle"},
    "menuitem": {"menu", "menuitem"},
    "tab": {"tab"},
}


def _match_score(description: str, el: OmniElement) -> float:
    """Deterministic lexical + role score in [0, 1] for Tier 0 / Tier 1 matching."""
    q = (description or "").strip().lower()
    if not q:
        return 0.0
    hay_caption = (el.caption or "").strip().lower()
    hay_ocr = (el.ocr_text or "").strip().lower()
    hay = " ".join(x for x in (hay_caption, hay_ocr) if x).strip()
    if not hay:
        return 0.0

    # Exact match on caption or OCR text
    if q == hay_caption or q == hay_ocr:
        return 0.98

    q_tokens = _tokenize(q)
    # Strip generic role words from query when comparing text tokens
    role_words = set().union(*_ROLE_SYNONYMS.values())
    q_content = [t for t in q_tokens if t not in role_words]
    h_tokens = set(_tokenize(hay))

    if not q_content:
        q_content = q_tokens

    # Role alignment bonus
    role_bonus = 0.0
    el_role = (el.element_type or "other").lower()
    for role_name, syns in _ROLE_SYNONYMS.items():
        if any(t in syns for t in q_tokens):
            if el_role == role_name:
                role_bonus = 0.12
            break

    # Substring match on content phrase
    content_phrase = " ".join(q_content)
    if content_phrase and (content_phrase == hay_caption or content_phrase == hay_ocr):
        return min(0.97, 0.90 + role_bonus)
    if content_phrase and (content_phrase in hay_caption or content_phrase in hay_ocr):
        ratio = len(content_phrase) / float(max(len(hay_caption or hay_ocr), 1))
        return min(0.95, 0.72 + 0.16 * ratio + role_bonus)

    # Token overlap (Jaccard-weighted recall over query content tokens)
    if not q_content or not h_tokens:
        return 0.0
    hits = sum(1 for t in q_content if t in h_tokens)
    if hits == 0:
        return 0.0
    recall = hits / float(len(q_content))
    precision = hits / float(max(len(h_tokens), 1))
    score = 0.65 * recall + 0.25 * precision + role_bonus
    return min(0.92, round(score, 3))


# ── Tier 0: DOM / UIA / AT-SPI (0ms GPU) ─────────────────────────────────────

def collect_tier0_elements(
    width: int,
    height: int,
    *,
    dom: Any = None,
    uia: Any = None,
    atspi: Any = None,
    origin: Tuple[int, int] = (0, 0),
) -> Tuple[List[OmniElement], dict]:
    """Extract structured UI elements from DOM, UIA, and/or AT-SPI with 0ms GPU."""
    t0 = time.perf_counter()
    elements: List[OmniElement] = []
    sources_tried: List[dict] = []
    ox, oy = origin

    # 1. Browser DOM
    if dom is not None:
        try:
            snap = dom if isinstance(dom, DomSnapshot) else DomSnapshot.from_dict(dom)
            added = 0
            for node in snap.elements:
                box = snap.css_to_image(node["rect"], width, page=bool(node.get("page")))
                clamped = _clamp_box(box, width, height)
                if not clamped:
                    continue
                tag = str(node.get("tag") or "").lower()
                role = str(node.get("role") or "").lower()
                if not role:
                    role = {
                        "button": "button", "a": "link", "input": "input",
                        "textarea": "input", "select": "input", "img": "image",
                        "svg": "icon",
                    }.get(tag, "text")
                if role not in ROLES:
                    role = "other"
                label = str(node.get("label") or "").strip()
                elements.append(OmniElement(
                    id=0,
                    bbox_px=clamped,
                    bbox=_norm_bbox(clamped, width, height),
                    element_type=role,
                    caption=label,
                    ocr_text=label,
                    confidence=0.95,
                    interactable=role in INTERACTIVE_ROLES,
                    tier="tier0",
                    source="dom",
                ))
                added += 1
            sources_tried.append({"name": "dom", "ok": True, "n": added})
        except Exception as exc:  # noqa: BLE001
            sources_tried.append({"name": "dom", "ok": False, "reason": str(exc)})

    # 2. Windows UIA
    if uia is not None and uia is not False:
        try:
            if isinstance(uia, UiaSnapshot):
                usnap = uia
            elif isinstance(uia, dict):
                usnap = UiaSnapshot.from_dict(uia)
            elif uia is True or (isinstance(uia, str) and uia.strip().lower() == "auto"):
                usnap = walk_focused_window()
            else:
                raise ValueError("uia must be UiaSnapshot, dict, True, or 'auto'")
            added = 0
            s = float(usnap.image_scale or 1.0)
            for node in usnap.nodes:
                ct = str(node.get("control_type") or "")
                norm_ct = "".join(ch for ch in ct.lower() if ch not in " ._-").replace("controltype", "", 1)
                if norm_ct in STRUCTURAL_CONTROL_TYPES:
                    continue
                rect = node.get("rect") or []
                if len(rect) != 4:
                    continue
                x, y, rw, rh = (float(v) for v in rect)
                box = [
                    int(round((x - ox) * s)),
                    int(round((y - oy) * s)),
                    int(round((x + rw - ox) * s)),
                    int(round((y + rh - oy) * s)),
                ]
                clamped = _clamp_box(box, width, height)
                if not clamped:
                    continue
                role = role_for_control_type(ct)
                enabled = bool(node.get("is_enabled", True))
                name = str(node.get("name") or "").strip()
                elements.append(OmniElement(
                    id=0,
                    bbox_px=clamped,
                    bbox=_norm_bbox(clamped, width, height),
                    element_type=role,
                    caption=name,
                    ocr_text=name,
                    confidence=0.95,
                    interactable=enabled and role in INTERACTIVE_ROLES,
                    tier="tier0",
                    source="uia",
                ))
                added += 1
            sources_tried.append({"name": "uia", "ok": True, "n": added})
        except (UiaUnavailableError, Exception) as exc:  # noqa: BLE001
            sources_tried.append({"name": "uia", "ok": False, "reason": str(exc)})

    # 3. Linux AT-SPI
    if atspi is not None and atspi is not False:
        try:
            if isinstance(atspi, AtSpiSnapshot):
                asnap = atspi
            elif isinstance(atspi, dict):
                asnap = AtSpiSnapshot.from_dict(atspi)
            elif atspi is True or (isinstance(atspi, str) and atspi.strip().lower() == "auto"):
                asnap = walk_atspi_focused_window()
            else:
                raise ValueError("atspi must be AtSpiSnapshot, dict, True, or 'auto'")
            added = 0
            s = float(asnap.image_scale or 1.0)
            for node in asnap.nodes:
                raw_role = str(node.get("role") or "").strip().lower()
                if raw_role in _ATSPI_STRUCTURAL:
                    continue
                rect = node.get("rect") or []
                if len(rect) != 4:
                    continue
                x, y, rw, rh = (float(v) for v in rect)
                box = [
                    int(round((x - ox) * s)),
                    int(round((y - oy) * s)),
                    int(round((x + rw - ox) * s)),
                    int(round((y + rh - oy) * s)),
                ]
                clamped = _clamp_box(box, width, height)
                if not clamped:
                    continue
                role = _ATSPI_ROLE.get(raw_role, "other")
                enabled = bool(node.get("is_enabled", True))
                name = str(node.get("name") or node.get("text") or "").strip()
                elements.append(OmniElement(
                    id=0,
                    bbox_px=clamped,
                    bbox=_norm_bbox(clamped, width, height),
                    element_type=role,
                    caption=name,
                    ocr_text=str(node.get("text") or name).strip(),
                    confidence=0.92,
                    interactable=enabled and role in INTERACTIVE_ROLES,
                    tier="tier0",
                    source="atspi",
                ))
                added += 1
            sources_tried.append({"name": "atspi", "ok": True, "n": added})
        except (AtSpiUnavailableError, Exception) as exc:  # noqa: BLE001
            sources_tried.append({"name": "atspi", "ok": False, "reason": str(exc)})

    elements.sort(key=lambda e: (e.bbox_px[1], e.bbox_px[0]))
    for idx, el in enumerate(elements, start=1):
        el.id = idx

    report = {
        "tier": "tier0",
        "ok": len(elements) > 0,
        "n": len(elements),
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "gpu_ms": 0.0,
        "sources": sources_tried,
    }
    return elements, report


# ── Tier 1: Lightweight CPU Box + OCR Proposal (0ms GPU) ─────────────────────

def collect_tier1_elements(
    img: Image.Image,
    *,
    include_ocr: bool = True,
    ocr_provider: Optional[OcrProvider] = None,
    max_regions: int = 48,
) -> Tuple[List[OmniElement], dict]:
    """Run lightweight CPU box + OCR region proposal (never wakes OmniParser:8191)."""
    t0 = time.perf_counter()
    w, h = img.size

    # Always run pure-PIL blobs + optional OCR; blobs give crisp UI control boxes
    # (buttons, inputs, icons) while OCR attaches exact text.
    chain: List[Any] = [BlobProposer(), AdaptiveGridProposer()]
    if include_ocr and ocr_provider is None:
        # If tesseract is installed, we can still run blobs for control shapes and
        # attach OCR lines via TesseractTsvProvider, OR fall back to OCR proposer if
        # blobs yield nothing.
        pass

    regions, prop_report = propose(img, chain)

    # Also run OCR once over the frame to attach exact text AND add any text-only
    # boxes missed by blobs.
    ocr_lines = []
    ocr_info: Dict[str, Any] = {"ok": False, "lines": 0, "provider": ""}
    if include_ocr:
        prov = ocr_provider if ocr_provider is not None else TesseractTsvProvider()
        ocr_info["provider"] = getattr(prov, "name", type(prov).__name__)
        ok, why = prov.available()
        ocr_info["ok"] = bool(ok)
        ocr_info["reason"] = why
        if ok:
            try:
                ocr_lines = prov.read(img)
                ocr_info["lines"] = len(ocr_lines)
            except Exception as exc:  # noqa: BLE001
                ocr_info["ok"] = False
                ocr_info["reason"] = f"{type(exc).__name__}: {exc}"

    pairs = [(r.id, tuple(r.bbox)) for r in regions]
    assigned = assign_lines(pairs, ocr_lines) if ocr_lines else {}

    elements: List[OmniElement] = []
    for r in regions[:max_regions]:
        clamped = _clamp_box(r.bbox, w, h)
        if not clamped:
            continue
        crop = img.crop(tuple(clamped))
        feats = run_neurons(crop)
        role_guess, conf_guess = guess_role(feats)
        if role_guess not in ROLES:
            role_guess = "other"
        ocr_text, ocr_conf = assigned.get(r.id, ("", 0.0))
        if not ocr_text and r.hint:
            ocr_text = str(r.hint.get("text") or r.hint.get("label") or "").strip()
        # Refine confidence when OCR confirmed real text inside the box
        conf = max(conf_guess, ocr_conf if ocr_text else conf_guess)
        elements.append(OmniElement(
            id=0,
            bbox_px=clamped,
            bbox=_norm_bbox(clamped, w, h),
            element_type=role_guess,
            caption=ocr_text,
            ocr_text=ocr_text,
            confidence=round(float(conf), 3),
            interactable=role_guess in INTERACTIVE_ROLES,
            tier="tier1",
            source="ocr" if ocr_text else r.proposer,
        ))

    # Add any OCR lines that didn't overlap an existing blob box
    for line in ocr_lines:
        clamped = _clamp_box(line.bbox, w, h)
        if not clamped:
            continue
        if any(iou(e.bbox_px, clamped) >= 0.3 for e in elements):
            continue
        elements.append(OmniElement(
            id=0,
            bbox_px=clamped,
            bbox=_norm_bbox(clamped, w, h),
            element_type="text",
            caption=line.text,
            ocr_text=line.text,
            confidence=round(float(line.conf or 0.7), 3),
            interactable=False,
            tier="tier1",
            source="ocr",
        ))

    elements.sort(key=lambda e: (e.bbox_px[1], e.bbox_px[0]))
    elements = elements[:max_regions]
    for idx, el in enumerate(elements, start=1):
        el.id = idx

    report = {
        "tier": "tier1",
        "ok": len(elements) > 0,
        "n": len(elements),
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "gpu_ms": 0.0,
        "proposer": prop_report,
        "ocr": ocr_info,
    }
    return elements, report


def _merge_tier0_and_tier1(tier0: List[OmniElement],
                           tier1: List[OmniElement]) -> List[OmniElement]:
    """Combine Tier 0 (authoritative) + non-overlapping Tier 1 boxes."""
    merged = list(tier0)
    for el in tier1:
        if any(iou(t0.bbox_px, el.bbox_px) >= 0.4 for t0 in tier0):
            continue
        merged.append(el)
    merged.sort(key=lambda e: (e.bbox_px[1], e.bbox_px[0]))
    for idx, el in enumerate(merged, start=1):
        el.id = idx
    return merged


# ── Tier 2: Set-of-Mark (SoM) Rendering + Resident awzeal mmproj ─────────────

_SOM_PALETTE = (
    (239, 68, 68),    # red
    (37, 99, 235),    # blue
    (22, 163, 74),    # green
    (217, 119, 6),    # amber
    (147, 51, 234),   # purple
    (8, 145, 178),    # cyan
)


def render_som_image(
    img: Image.Image,
    elements: Sequence[OmniElement],
    *,
    max_marks: int = 32,
    max_side: int = 1024,
) -> Tuple[str, str, Dict[int, OmniElement], str]:
    """Render numbered Set-of-Mark overlays onto a resized copy of ``img``.

    Returns ``(image_b64, media_type, mark_map, legend_text)``.
    """
    w, h = img.size
    scale = min(1.0, float(max_side) / float(max(w, h, 1)))
    if scale < 1.0:
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        canvas = img.resize((nw, nh), Image.LANCZOS).convert("RGB")
    else:
        canvas = img.copy().convert("RGB")

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()

    mark_map: Dict[int, OmniElement] = {}
    legend_lines: List[str] = []

    for mark_id, el in enumerate(elements[:max_marks], start=1):
        mark_map[mark_id] = el
        color = _SOM_PALETTE[(mark_id - 1) % len(_SOM_PALETTE)]
        x1 = int(round(el.bbox_px[0] * scale))
        y1 = int(round(el.bbox_px[1] * scale))
        x2 = int(round(el.bbox_px[2] * scale))
        y2 = int(round(el.bbox_px[3] * scale))
        if x2 <= x1:
            x2 = x1 + 1
        if y2 <= y1:
            y2 = y1 + 1

        # Draw box outline
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        # Draw high-contrast numeric badge at top-left corner
        tag = str(mark_id)
        tw = max(14, len(tag) * 8 + 6)
        th = 16
        bx1 = max(0, x1)
        by1 = max(0, y1 - th if y1 >= th else y1)
        bx2 = min(canvas.width - 1, bx1 + tw)
        by2 = min(canvas.height - 1, by1 + th)
        draw.rectangle([bx1, by1, bx2, by2], fill=color)
        draw.text((bx1 + 3, by1 + 1), tag, fill=(255, 255, 255), font=font)

        hint = (el.caption or el.ocr_text or "").replace("\n", " ")[:48]
        legend_lines.append(
            f"#{mark_id} role={el.element_type} box={el.bbox_px}"
            + (f' text="{hint}"' if hint else "")
        )

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, "image/jpeg", mark_map, "\n".join(legend_lines)


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _extract_json(raw: str) -> Any:
    s = (raw or "").strip()
    m = _JSON_FENCE.search(s)
    if m:
        s = m.group(1).strip()
    for cand in (s,):
        try:
            return json.loads(cand)
        except ValueError:
            pass
    # Try outermost {...} or [...]
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = s.find(open_c), s.rfind(close_c)
        if i != -1 and j > i:
            try:
                return json.loads(s[i : j + 1])
            except ValueError:
                continue
    return None


def _call_resident_mmproj(
    image_b64: str,
    media_type: str,
    prompt: str,
    *,
    mmproj_fn: Optional[Callable[..., str]] = None,
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    max_tokens: int = 256,
    timeout: float = 30.0,
) -> Tuple[str, str, str, float]:
    """Invoke resident awzeal 27L ViT mmproj with critical priority & no thinking.

    Returns ``(raw_text, endpoint_used, model_used, gpu_ms)``.
    """
    t0 = time.perf_counter()
    if mmproj_fn is not None:
        raw = mmproj_fn(
            image_b64, media_type, prompt,
            endpoint=endpoint, model=model,
            max_tokens=max_tokens, timeout=timeout,
            priority="critical", caller_priority=0,
        )
        return raw, (endpoint or "injected"), (model or "injected"), round(
            (time.perf_counter() - t0) * 1000.0, 1
        )

    from awvision.vision import ask_mmproj_b64, resolve_mmproj

    ep, mod = endpoint, model
    if ep is None or mod is None:
        res_ep, res_mod = resolve_mmproj()
        ep = ep or res_ep
        mod = mod or res_mod
    raw = ask_mmproj_b64(
        image_b64, media_type, prompt,
        endpoint=ep, model=mod,
        max_tokens=max_tokens, timeout=timeout,
        priority="critical", caller_priority=0,
        temperature=0.0,
    )
    return raw, ep, mod, round((time.perf_counter() - t0) * 1000.0, 1)


def ground_som(
    img: Image.Image,
    description: str,
    elements: Sequence[OmniElement],
    *,
    mmproj_fn: Optional[Callable[..., str]] = None,
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    max_marks: int = 32,
    timeout: float = 30.0,
) -> Tuple[Optional[OmniElement], Optional[int], float, str, str, str, float]:
    """Ground ``description`` via Set-of-Mark on resident awzeal mmproj.

    Returns ``(element, mark_id, confidence, reason, endpoint, model, gpu_ms)``.
    """
    w, h = img.size
    b64, media_type, mark_map, legend = render_som_image(
        img, elements, max_marks=max_marks
    )
    prompt = (
        f'Locate the UI element matching: "{description}".\n'
        "The image has numbered Set-of-Mark boxes (#1, #2, ...).\n"
        f"Candidate marks:\n{legend or '(none)'}\n\n"
        "Reply with ONLY a JSON object:\n"
        '{"mark_id": <integer mark number that best matches, or null if none>, '
        '"label": "<short element name>", '
        '"role": "button|input|text|icon|link|checkbox|menuitem|tab|image|other", '
        '"confidence": <0.0 to 1.0>, '
        '"point_norm": [<x 0..1000>, <y 0..1000>] or null, '
        '"reason": "<brief reason>"}'
    )
    raw, ep, mod, gpu_ms = _call_resident_mmproj(
        b64, media_type, prompt,
        mmproj_fn=mmproj_fn, endpoint=endpoint, model=model,
        max_tokens=192, timeout=timeout,
    )
    parsed = _extract_json(raw)
    if not isinstance(parsed, dict):
        # Fallback: extract first `#N` or integer if model answered tersely
        m = re.search(r"#?(\d+)", raw or "")
        if m and int(m.group(1)) in mark_map:
            mid = int(m.group(1))
            el = mark_map[mid]
            return el, mid, 0.7, (raw or "").strip()[:120], ep, mod, gpu_ms
        return None, None, 0.0, f"unparseable mmproj reply: {(raw or '')[:120]}", ep, mod, gpu_ms

    mark_id_raw = parsed.get("mark_id")
    conf = float(parsed.get("confidence") or 0.85)
    reason = str(parsed.get("reason") or "").strip()[:200]
    role = str(parsed.get("role") or "other").strip().lower()
    if role not in ROLES:
        role = "other"
    label = str(parsed.get("label") or "").strip()[:120]

    if mark_id_raw is not None:
        try:
            mid = int(mark_id_raw)
        except (TypeError, ValueError):
            mid = -1
        if mid in mark_map:
            base = mark_map[mid]
            grounded = OmniElement(
                id=base.id,
                bbox_px=list(base.bbox_px),
                bbox=list(base.bbox),
                element_type=role if role != "other" else base.element_type,
                caption=label or base.caption or description,
                ocr_text=base.ocr_text,
                confidence=round(max(0.0, min(1.0, conf)), 3),
                interactable=role in INTERACTIVE_ROLES or base.interactable,
                tier="tier2_som",
                source="som_mmproj",
            )
            return grounded, mid, grounded.confidence, reason, ep, mod, gpu_ms

    # Fallback: normalized [0..1000, 0..1000] point from mmproj when no mark covered it
    pt = parsed.get("point_norm")
    if isinstance(pt, (list, tuple)) and len(pt) == 2:
        try:
            px = int(round(float(pt[0]) * w / 1000.0))
            py = int(round(float(pt[1]) * h / 1000.0))
            pad = 16
            box = _clamp_box([px - pad, py - pad, px + pad, py + pad], w, h)
            if box:
                grounded = OmniElement(
                    id=0,
                    bbox_px=box,
                    bbox=_norm_bbox(box, w, h),
                    element_type=role,
                    caption=label or description,
                    ocr_text="",
                    confidence=round(max(0.0, min(1.0, conf)), 3),
                    interactable=role in INTERACTIVE_ROLES,
                    tier="tier2_som",
                    source="som_mmproj",
                )
                return grounded, None, grounded.confidence, reason, ep, mod, gpu_ms
        except (TypeError, ValueError):
            pass

    return None, None, 0.0, reason or "no matching mark", ep, mod, gpu_ms


def caption_som(
    img: Image.Image,
    elements: List[OmniElement],
    *,
    mmproj_fn: Optional[Callable[..., str]] = None,
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    max_marks: int = 24,
    timeout: float = 30.0,
) -> Tuple[List[OmniElement], dict]:
    """Batch-caption unlabeled UI boxes in ONE Set-of-Mark call to resident mmproj."""
    unlabeled = [e for e in elements if not (e.caption or e.ocr_text)]
    if not unlabeled:
        return elements, {"tier": "tier2_som", "ok": True, "skipped": "all elements already labeled", "gpu_ms": 0.0}

    targets = unlabeled[:max_marks]
    b64, media_type, mark_map, legend = render_som_image(
        img, targets, max_marks=max_marks
    )
    prompt = (
        "Label each numbered UI element box in this screenshot.\n"
        f"Boxes:\n{legend}\n\n"
        "Reply with ONLY a JSON array of objects:\n"
        '[{"mark_id": 1, "role": "button|input|text|icon|link|image|other", "label": "<short name>"}]'
    )
    raw, ep, mod, gpu_ms = _call_resident_mmproj(
        b64, media_type, prompt,
        mmproj_fn=mmproj_fn, endpoint=endpoint, model=model,
        max_tokens=384, timeout=timeout,
    )
    parsed = _extract_json(raw)
    updated = 0
    items = parsed if isinstance(parsed, list) else (
        parsed.get("elements") if isinstance(parsed, dict) else []
    )
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            mid_raw = item.get("mark_id", item.get("id"))
            try:
                mid = int(mid_raw)
            except (TypeError, ValueError):
                continue
            el = mark_map.get(mid)
            if el is None:
                continue
            label = str(item.get("label") or item.get("caption") or "").strip()[:120]
            role = str(item.get("role") or "").strip().lower()
            if label:
                el.caption = label
            if role in ROLES:
                el.element_type = role
                el.interactable = role in INTERACTIVE_ROLES
            el.tier = "tier2_som"
            el.source = "som_mmproj"
            el.confidence = max(el.confidence, 0.8)
            updated += 1
    return elements, {
        "tier": "tier2_som",
        "ok": True,
        "updated": updated,
        "endpoint": ep,
        "model": mod,
        "gpu_ms": gpu_ms,
    }


def visual_qa_mmproj(
    image: Union[str, Path, Image.Image],
    checks: str = "",
    *,
    mmproj_fn: Optional[Callable[..., str]] = None,
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 45.0,
) -> dict:
    """Run visual QA analysis directly on resident awzeal mmproj."""
    img = _load_image(image)
    w, h = img.size
    scale = min(1.0, 1024.0 / float(max(w, h, 1)))
    canvas = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                        Image.LANCZOS) if scale < 1.0 else img
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    qa_prompt = (
        "Analyze this UI screenshot as a QA tester. Report:\n"
        "1. Layout issues (misalignment, overflow, clipping)\n"
        "2. Visual bugs (broken images, missing icons, artifacts)\n"
        "3. Text readability (contrast, font size, truncation)\n"
        "4. Accessibility concerns (contrast, missing labels)\n"
    )
    if checks:
        qa_prompt += f"\nAlso verify: {checks}\n"
    qa_prompt += "\nFormat each finding on its own line: [PASS/FAIL/WARN] Category: Description"

    raw, ep, mod, gpu_ms = _call_resident_mmproj(
        b64, "image/jpeg", qa_prompt,
        mmproj_fn=mmproj_fn, endpoint=endpoint, model=model,
        max_tokens=384, timeout=timeout,
    )
    return {
        "analysis": raw,
        "endpoint": ep,
        "model": mod,
        "gpu_ms": gpu_ms,
    }


# ── Unified Public Fast-Path Entrypoints ─────────────────────────────────────

def parse_screen(
    image: Union[str, Path, Image.Image],
    *,
    dom: Any = None,
    uia: Any = None,
    atspi: Any = None,
    include_ocr: bool = True,
    include_captions: bool = True,
    use_som: bool = True,
    max_marks: int = 24,
    mmproj_fn: Optional[Callable[..., str]] = None,
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    ocr_provider: Optional[OcrProvider] = None,
    timeout: float = 30.0,
) -> OmniParseResult:
    """Parse a screenshot through the 3-tier OmniVision fast path.

    Tier 0 (DOM/UIA/AT-SPI) -> Tier 1 (CPU blobs + OCR) -> Tier 2 (single SoM
    captioning call on resident awzeal mmproj only when ``include_captions`` and
    unlabeled elements remain).
    """
    t_all = time.perf_counter()
    img = _load_image(image)
    w, h = img.size
    tiers_tried: List[dict] = []

    # Tier 0: Structured accessibility / DOM (0ms GPU)
    t0_els, t0_rep = collect_tier0_elements(w, h, dom=dom, uia=uia, atspi=atspi)
    if dom is not None or (uia is not None and uia is not False) or (atspi is not None and atspi is not False):
        tiers_tried.append(t0_rep)

    # If Tier 0 already returned rich elements and we don't need visual captions,
    # return immediately with 0ms GPU.
    if t0_els and not include_captions:
        return OmniParseResult(
            success=True,
            image_width=w,
            image_height=h,
            elements=t0_els,
            tier_used="tier0",
            tiers_tried=tiers_tried,
            duration_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
            gpu_ms=0.0,
        )

    # Tier 1: Lightweight CPU box + OCR region proposal (0ms GPU)
    t1_els, t1_rep = collect_tier1_elements(
        img, include_ocr=include_ocr, ocr_provider=ocr_provider
    )
    tiers_tried.append(t1_rep)

    elements = _merge_tier0_and_tier1(t0_els, t1_els) if t0_els else t1_els
    tier_used = "tier0" if (t0_els and not t1_els) else "tier1"
    gpu_ms = 0.0
    ep_used = ""
    mod_used = ""

    # Tier 2: Single Set-of-Mark batch captioning via resident awzeal mmproj
    if include_captions and use_som and elements:
        unlabeled = [e for e in elements if not (e.caption or e.ocr_text)]
        if unlabeled:
            try:
                elements, t2_rep = caption_som(
                    img, elements,
                    mmproj_fn=mmproj_fn, endpoint=endpoint, model=model,
                    max_marks=max_marks, timeout=timeout,
                )
                tiers_tried.append(t2_rep)
                gpu_ms = float(t2_rep.get("gpu_ms") or 0.0)
                ep_used = str(t2_rep.get("endpoint") or "")
                mod_used = str(t2_rep.get("model") or "")
                if t2_rep.get("updated", 0) > 0:
                    tier_used = "tier2_som"
            except Exception as exc:  # noqa: BLE001
                tiers_tried.append({
                    "tier": "tier2_som",
                    "ok": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                    "gpu_ms": 0.0,
                })

    return OmniParseResult(
        success=True,
        image_width=w,
        image_height=h,
        elements=elements,
        tier_used=tier_used,
        tiers_tried=tiers_tried,
        duration_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
        gpu_ms=gpu_ms,
        endpoint=ep_used,
        model=mod_used,
    )


def find_element(
    image: Union[str, Path, Image.Image],
    description: str,
    *,
    threshold: float = 0.3,
    dom: Any = None,
    uia: Any = None,
    atspi: Any = None,
    allow_som: bool = True,
    max_marks: int = 32,
    mmproj_fn: Optional[Callable[..., str]] = None,
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    ocr_provider: Optional[OcrProvider] = None,
    timeout: float = 30.0,
) -> OmniFindResult:
    """Find a UI element by description via the 3-tier OmniVision fast path.

    1. **Tier 0** (UIA/DOM/AT-SPI): 0ms GPU. Immediate hit if score >= max(threshold, 0.70).
    2. **Tier 1** (CPU blobs + OCR): 0ms GPU. Immediate hit if score >= max(threshold, 0.72).
    3. **Tier 2** (Set-of-Mark via resident awzeal mmproj): ONE critical-priority
       ``enable_thinking: false`` call to ground visual/unlabeled/ambiguous targets.
    """
    t_all = time.perf_counter()
    img = _load_image(image)
    w, h = img.size
    tiers_tried: List[dict] = []

    # Tier 0: DOM / UIA / AT-SPI (0ms GPU)
    t0_els, t0_rep = collect_tier0_elements(w, h, dom=dom, uia=uia, atspi=atspi)
    if dom is not None or (uia is not None and uia is not False) or (atspi is not None and atspi is not False):
        tiers_tried.append(t0_rep)
    if t0_els:
        scored0 = [(el, _match_score(description, el)) for el in t0_els]
        best0, score0 = max(scored0, key=lambda x: x[1])
        if score0 >= max(threshold, 0.70):
            cx, cy = best0.center_px
            return OmniFindResult(
                found=True,
                description=description,
                element=best0,
                click_target={"x": cx, "y": cy},
                confidence=score0,
                tier_used="tier0",
                tiers_tried=tiers_tried,
                reason=f"Tier 0 ({best0.source}) exact/lexical match",
                duration_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
                gpu_ms=0.0,
            )

    # Tier 1: Lightweight CPU box + OCR (0ms GPU)
    t1_els, t1_rep = collect_tier1_elements(
        img, include_ocr=True, ocr_provider=ocr_provider
    )
    tiers_tried.append(t1_rep)
    candidates = _merge_tier0_and_tier1(t0_els, t1_els) if t0_els else t1_els

    best1: Optional[OmniElement] = None
    score1 = 0.0
    if candidates:
        scored1 = [(el, _match_score(description, el)) for el in candidates]
        best1, score1 = max(scored1, key=lambda x: x[1])
        if score1 >= max(threshold, 0.72):
            cx, cy = best1.center_px
            return OmniFindResult(
                found=True,
                description=description,
                element=best1,
                click_target={"x": cx, "y": cy},
                confidence=score1,
                tier_used="tier1",
                tiers_tried=tiers_tried,
                reason=f"Tier 1 ({best1.source}) OCR/box match",
                duration_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
                gpu_ms=0.0,
            )

    # Tier 2: Set-of-Mark grounding via resident awzeal mmproj
    if allow_som:
        try:
            grounded, mark_id, conf, reason, ep, mod, gpu_ms = ground_som(
                img, description, candidates,
                mmproj_fn=mmproj_fn, endpoint=endpoint, model=model,
                max_marks=max_marks, timeout=timeout,
            )
            tiers_tried.append({
                "tier": "tier2_som",
                "ok": grounded is not None,
                "mark_id": mark_id,
                "endpoint": ep,
                "model": mod,
                "gpu_ms": gpu_ms,
                "reason": reason,
            })
            if grounded is not None and conf >= threshold:
                cx, cy = grounded.center_px
                return OmniFindResult(
                    found=True,
                    description=description,
                    element=grounded,
                    click_target={"x": cx, "y": cy},
                    confidence=conf,
                    tier_used="tier2_som",
                    tiers_tried=tiers_tried,
                    mark_id=mark_id,
                    reason=reason or f"Tier 2 SoM mark #{mark_id}",
                    duration_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
                    gpu_ms=gpu_ms,
                    endpoint=ep,
                    model=mod,
                )
        except Exception as exc:  # noqa: BLE001
            tiers_tried.append({
                "tier": "tier2_som",
                "ok": False,
                "reason": f"{type(exc).__name__}: {exc}",
                "gpu_ms": 0.0,
            })

    # Fallback: if Tier 1 had a partial match above threshold, return it honestly
    if best1 is not None and score1 >= threshold:
        cx, cy = best1.center_px
        return OmniFindResult(
            found=True,
            description=description,
            element=best1,
            click_target={"x": cx, "y": cy},
            confidence=score1,
            tier_used="tier1",
            tiers_tried=tiers_tried,
            reason="Tier 1 partial match (Tier 2 did not improve)",
            duration_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
            gpu_ms=0.0,
        )

    return OmniFindResult(
        found=False,
        description=description,
        tier_used="tier2_som" if allow_som else "tier1",
        tiers_tried=tiers_tried,
        reason="No matching element found across tiers",
        duration_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
        gpu_ms=0.0,
    )
