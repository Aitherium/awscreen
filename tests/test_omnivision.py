"""Unit tests for the unified 3-tier OmniVision & Set-of-Mark grounding fast path
plus mcp_omniparser integration (zero legacy OmniParser:8191 wakes).
"""
import asyncio
import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from awscreen.ocr import OcrLine
from awscreen.omnivision import (
    AtSpiSnapshot,
    OmniElement,
    find_element,
    parse_screen,
    render_som_image,
)


class _FakeOcr:
    name = "fake-ocr"

    def __init__(self, lines):
        self._lines = lines

    def available(self):
        return True, "fake"

    def read(self, img):
        return list(self._lines)


def _make_ui_image(tmp_path: Path) -> Path:
    """Create a synthetic 640x400 dark UI screenshot with 3 distinct controls."""
    img = Image.new("RGB", (640, 400), (20, 24, 34))
    draw = ImageDraw.Draw(img)
    # Control 1: blue Submit button
    draw.rectangle([40, 40, 200, 90], fill=(37, 99, 235), outline=(255, 255, 255), width=2)
    draw.text((85, 58), "SUBMIT", fill=(255, 255, 255))
    # Control 2: white Search input box
    draw.rectangle([240, 40, 560, 90], fill=(245, 245, 245), outline=(100, 116, 139), width=2)
    draw.text((255, 58), "Search...", fill=(80, 80, 80))
    # Control 3: red circular icon (no text — needs Tier 2 SoM to identify!)
    draw.ellipse([50, 200, 110, 260], fill=(220, 38, 38), outline=(255, 255, 255), width=2)
    out = tmp_path / "ui.png"
    img.save(out, "PNG")
    return out


def test_tier0_dom_resolves_with_zero_gpu(tmp_path):
    img_path = _make_ui_image(tmp_path)
    dom = {
        "viewport": {"dpr": 1.0, "vw": 640, "vh": 400, "sx": 0, "sy": 0},
        "origin_px": [0, 0],
        "elements": [
            {"tag": "button", "role": "button", "label": "Submit", "rect": [40, 40, 160, 50]},
            {"tag": "input", "role": "input", "label": "Search", "rect": [240, 40, 320, 50]},
        ],
    }
    called = []
    res = find_element(
        img_path, "Submit button", dom=dom,
        mmproj_fn=lambda *a, **k: called.append(1) or "{}",
    )
    assert res.found is True
    assert res.tier_used == "tier0"
    assert res.gpu_ms == 0.0
    assert res.click_target == {"x": 120, "y": 65}
    assert called == []


def test_tier0_uia_resolves_with_zero_gpu(tmp_path):
    img_path = _make_ui_image(tmp_path)
    uia = {
        "schema": "awscreen.uia/1",
        "source": "fixture",
        "nodes": [
            {"name": "Save", "control_type": "MenuItem", "rect": [40, 40, 160, 50], "is_enabled": True},
        ],
    }
    res = find_element(img_path, "Save menu", uia=uia, allow_som=False)
    assert res.found is True
    assert res.tier_used == "tier0"
    assert res.gpu_ms == 0.0
    assert res.element.element_type == "menuitem"
    assert res.click_target == {"x": 120, "y": 65}


def test_tier0_atspi_resolves_with_zero_gpu(tmp_path):
    img_path = _make_ui_image(tmp_path)
    atspi = AtSpiSnapshot.from_dict({
        "nodes": [
            {"name": "Search", "role": "entry", "rect": [240, 40, 320, 50], "is_enabled": True},
        ]
    })
    res = find_element(img_path, "Search box", atspi=atspi, allow_som=False)
    assert res.found is True
    assert res.tier_used == "tier0"
    assert res.gpu_ms == 0.0
    assert res.element.element_type == "input"
    assert res.click_target == {"x": 400, "y": 65}


def test_tier1_ocr_resolves_with_zero_gpu(tmp_path):
    img_path = _make_ui_image(tmp_path)
    fake_ocr = _FakeOcr([
        OcrLine(text="SUBMIT", bbox=(70, 52, 160, 76), conf=0.96, provider="fake-ocr"),
        OcrLine(text="Search...", bbox=(250, 52, 340, 76), conf=0.92, provider="fake-ocr"),
    ])
    called = []
    res = find_element(
        img_path, "Submit button", ocr_provider=fake_ocr,
        mmproj_fn=lambda *a, **k: called.append(1) or "{}",
    )
    assert res.found is True
    assert res.tier_used == "tier1"
    assert res.gpu_ms == 0.0
    assert 40 <= res.click_target["x"] <= 200
    assert 40 <= res.click_target["y"] <= 90
    assert called == []


def test_tier2_som_grounds_unlabeled_visual_icon(tmp_path):
    img_path = _make_ui_image(tmp_path)
    fake_ocr = _FakeOcr([])
    calls = []

    def fake_mmproj(b64, media_type, prompt, **kwargs):
        calls.append({"media_type": media_type, "prompt": prompt, "kwargs": kwargs, "b64_len": len(b64)})
        # Pick the mark closest to the red circle [50, 200, 110, 260]
        # Legend lines look like: #N role=... box=[x1, y1, x2, y2]
        import re
        chosen = 1
        for m in re.finditer(r"#(\d+)\s+role=\S+\s+box=\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]", prompt):
            mid, x1, y1, x2, y2 = (int(m.group(i)) for i in range(1, 6))
            if y1 >= 180:
                chosen = mid
                break
        return json.dumps({
            "mark_id": chosen,
            "label": "Red record icon",
            "role": "icon",
            "confidence": 0.94,
            "reason": "Red circle at bottom-left",
        })

    res = find_element(
        img_path, "red circular record icon",
        ocr_provider=fake_ocr,
        mmproj_fn=fake_mmproj,
    )
    assert res.found is True
    assert res.tier_used == "tier2_som"
    assert res.mark_id is not None
    assert len(calls) == 1
    assert calls[0]["kwargs"]["priority"] == "critical"
    assert calls[0]["kwargs"]["caller_priority"] == 0
    assert calls[0]["b64_len"] > 100
    assert 45 <= res.click_target["x"] <= 115
    assert 195 <= res.click_target["y"] <= 265


def test_tier2_som_point_norm_fallback(tmp_path):
    img_path = _make_ui_image(tmp_path)
    fake_ocr = _FakeOcr([])

    def fake_mmproj(b64, media_type, prompt, **kwargs):
        return json.dumps({
            "mark_id": None,
            "label": "Custom widget",
            "role": "button",
            "confidence": 0.88,
            "point_norm": [500, 500],
            "reason": "Centered widget",
        })

    res = find_element(img_path, "centered widget", ocr_provider=fake_ocr, mmproj_fn=fake_mmproj)
    assert res.found is True
    assert res.tier_used == "tier2_som"
    assert res.mark_id is None
    assert res.click_target == {"x": 320, "y": 200}


def test_parse_screen_batches_unlabeled_captions_in_one_som_call(tmp_path):
    img_path = _make_ui_image(tmp_path)
    fake_ocr = _FakeOcr([])
    calls = []

    def fake_mmproj(b64, media_type, prompt, **kwargs):
        calls.append(prompt)
        return json.dumps([
            {"mark_id": 1, "role": "button", "label": "Submit"},
            {"mark_id": 2, "role": "input", "label": "Search"},
            {"mark_id": 3, "role": "icon", "label": "Record"},
        ])

    res = parse_screen(
        img_path, include_ocr=True, include_captions=True, use_som=True,
        ocr_provider=fake_ocr, mmproj_fn=fake_mmproj,
    )
    assert res.success is True
    assert res.tier_used == "tier2_som"
    assert len(calls) == 1
    d = res.to_omniparser_dict()
    assert d["engine"] == "omnivision-3tier"
    assert d["element_count"] >= 3
    labels = {e["caption"] for e in d["elements"]}
    assert "Submit" in labels and "Search" in labels


def test_render_som_image_produces_valid_jpeg_and_legend(tmp_path):
    img = Image.open(_make_ui_image(tmp_path)).convert("RGB")
    els = [
        OmniElement(id=1, bbox_px=[40, 40, 200, 90], bbox=[0.06, 0.1, 0.31, 0.22],
                    element_type="button", caption="SUBMIT"),
    ]
    b64, media_type, mark_map, legend = render_som_image(img, els)
    assert media_type == "image/jpeg"
    assert len(b64) > 200
    assert 1 in mark_map
    assert '#1 role=button box=[40, 40, 200, 90] text="SUBMIT"' in legend


def _load_mcp_omniparser():
    """Load mcp_omniparser.py directly without executing tools/mcp/__init__.py."""
    import importlib.util
    import types

    parents = Path(__file__).resolve().parents
    if len(parents) <= 3:
        pytest.skip("monorepo apps/awnode/tools/mcp not present in standalone checkout")
    aitheros_root = parents[3]
    mcp_dir = aitheros_root / "apps" / "awnode" / "tools" / "mcp"
    if not all((mcp_dir / f"{mod}.py").is_file() for mod in ("_http", "_compat", "mcp_omniparser")):
        pytest.skip("monorepo apps/awnode/tools/mcp not present in standalone checkout")
    pkg_name = "_test_mcp_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(mcp_dir)]
        sys.modules[pkg_name] = pkg
    for mod in ("_http", "_compat", "mcp_omniparser"):
        full = f"{pkg_name}.{mod}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, mcp_dir / f"{mod}.py")
            m = importlib.util.module_from_spec(spec)
            sys.modules[full] = m
            spec.loader.exec_module(m)
    return sys.modules[f"{pkg_name}.mcp_omniparser"]


def test_mcp_omniparser_uses_3tier_without_waking_legacy_container(tmp_path, monkeypatch):
    """Ensure mcp_omniparser tools use omnivision-3tier and never call _post('OmniParser')."""
    mcp = _load_mcp_omniparser()

    async def _forbid_post(*args, **kwargs):
        raise AssertionError("Legacy OmniParser:8191 HTTP POST must not be called!")

    monkeypatch.setattr(mcp, "_post", _forbid_post)
    monkeypatch.delenv("OMNIPARSER_LEGACY", raising=False)

    img_path = str(_make_ui_image(tmp_path))

    # 1. detect_ui_elements (Tier 1 CPU-only, 0ms GPU)
    det = json.loads(asyncio.run(mcp.detect_ui_elements(img_path)))
    assert det["engine"] == "omnivision-3tier"
    assert det["gpu_ms"] == 0.0
    assert det["element_count"] >= 3

    # 2. find_ui_element with Tier 0 DOM (0ms GPU)
    dom = {
        "viewport": {"dpr": 1.0, "vw": 640, "vh": 400, "sx": 0, "sy": 0},
        "elements": [{"tag": "button", "role": "button", "label": "Submit", "rect": [40, 40, 160, 50]}],
    }
    found = json.loads(asyncio.run(mcp.find_ui_element(img_path, "Submit button", dom=dom)))
    assert found["found"] is True
    assert found["tier_used"] == "tier0"
    assert found["gpu_ms"] == 0.0
    assert found["click_target"] == {"x": 120, "y": 65}
