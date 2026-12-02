"""Structural tests for the p22-05 hold-to-swap A/B comparison viewer."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from celcam.review.compare import ComparePanel, write_compare_viewer


def _panels(directory: Path) -> list[ComparePanel]:
    return [
        ComparePanel(
            axis="gel_material",
            level="intermediate tau 1.20",
            frame="00721",
            png=directory / "physical_k75p_halation_0x_00721.png",
            caption="no halation",
        ),
        ComparePanel(
            axis="gel_material",
            level="intermediate tau 1.20",
            frame="00826",
            png=directory / "physical_k75p_halation_0x_00826.png",
        ),
        ComparePanel(
            axis="gel_material",
            level="none",
            frame="00721",
            png=directory / "physical_k75p_halation_2x_00721.png",
            caption="2x halation",
        ),
        ComparePanel(
            axis="remjet",
            level="0.5x",
            frame="00721",
            png=directory / "physical_k75p_defocus_0.5x_00721.png",
        ),
    ]


def _write(tmp_path: Path, **kwargs) -> tuple[Path, list[ComparePanel]]:
    for name in (
        "physical_k75p_halation_0x_00721.png",
        "physical_k75p_halation_0x_00826.png",
        "physical_k75p_halation_2x_00721.png",
        "physical_k75p_defocus_0.5x_00721.png",
    ):
        (tmp_path / name).write_bytes(b"not a real png, just a sibling to reference")
    panels = _panels(tmp_path)
    path = write_compare_viewer(
        tmp_path / "compare.html", panels, title="p22-05 hand check", **kwargs
    )
    return path, panels


def test_writes_exactly_two_img_tags(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    html = path.read_text()
    assert len(re.findall(r"<img\b", html)) == 2


def test_pngs_appear_as_bare_filenames_and_no_absolute_or_data_uri(tmp_path: Path) -> None:
    path, panels = _write(tmp_path)
    html = path.read_text()
    for panel in panels:
        assert f'"{panel.png.name}"' in html or f"{panel.png.name}" in html
        assert str(panel.png) not in html
        assert str(panel.png.parent) not in html
    assert "data:" not in html


def _script(path: Path) -> str:
    html = path.read_text()
    return html[html.index("<script>") : html.rindex("</script>")]


def _function_body(script: str, name: str) -> str:
    """The source of one top-level ``function name(...) { ... }``, brace-matched."""
    start = script.index(f"function {name}(")
    opening = script.index("{", start)
    depth = 0
    for offset in range(opening, len(script)):
        if script[offset] == "{":
            depth += 1
        elif script[offset] == "}":
            depth -= 1
            if depth == 0:
                return script[opening : offset + 1]
    raise AssertionError(f"unbalanced braces in {name}")


def test_script_never_assigns_dot_src(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    assert re.search(r"\.src\s*=", _script(path)) is None


def test_the_swap_path_never_touches_src_at_all(tmp_path: Path) -> None:
    """The load-bearing property, and the one the ``.src`` grep above misses.

    A reviewer judging a 1% difference cannot tell "the image changed" from
    "the browser repainted", so the hold-to-swap path must toggle visibility
    and nothing else. Reassigning the source there -- by *any* spelling,
    including ``setAttribute`` -- reintroduces a decode and the flicker with
    it. Panel *reselection* may set a source; that is a different, slower
    action and is not what this pins.
    """
    script = _script(_write(tmp_path)[0])
    for name in ("renderVisual", "beginHold", "endHold"):
        body = _function_body(script, name)
        assert "src" not in body, f"{name} touches src: {body}"


def test_decode_and_pixelated_zoom_are_present(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    html = path.read_text()
    assert "decode(" in html
    assert "image-rendering:pixelated" in html.replace(" ", "")


def test_embedded_manifest_round_trips(tmp_path: Path) -> None:
    path, panels = _write(tmp_path)
    html = path.read_text()
    match = re.search(
        r'<script type="application/json" id="manifest">(.*?)</script>', html, re.DOTALL
    )
    assert match is not None
    decoded = json.loads(match.group(1))
    assert decoded == [
        {
            "axis": panel.axis,
            "level": panel.level,
            "frame": panel.frame,
            "png": panel.png.name,
            "caption": panel.caption,
        }
        for panel in panels
    ]


def test_footer_and_title_present(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    html = path.read_text()
    assert "HUMAN REVIEW — diagnostic only, never a release gate" in html
    assert "p22-05 hand check" in html


def test_default_a_and_default_b_select_named_panels(tmp_path: Path) -> None:
    path, _panels = _write(
        tmp_path,
        default_a=("gel_material", "intermediate tau 1.20", "00721"),
        default_b=("gel_material", "none", "00721"),
    )
    html = path.read_text()
    assert '"gel_material"' in html
    match = re.search(r"const DEFAULT_A = (.*?);", html)
    assert match is not None
    assert json.loads(match.group(1)) == ["gel_material", "intermediate tau 1.20", "00721"]


def test_empty_manifest_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        write_compare_viewer(tmp_path / "compare.html", [], title="x")


def test_non_sibling_png_raises(tmp_path: Path) -> None:
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "a.png").write_bytes(b"x")
    panel = ComparePanel(axis="a", level="a", frame="0", png=other / "a.png")
    with pytest.raises(ValueError, match="sibling"):
        write_compare_viewer(tmp_path / "compare.html", [panel], title="x")


def test_unknown_default_a_raises(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"x")
    panel = ComparePanel(axis="a", level="a", frame="0", png=tmp_path / "a.png")
    with pytest.raises(ValueError, match="default_a"):
        write_compare_viewer(
            tmp_path / "compare.html",
            [panel],
            title="x",
            default_a=("a", "a", "999"),
        )


def test_unknown_default_b_raises(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"x")
    panel = ComparePanel(axis="a", level="a", frame="0", png=tmp_path / "a.png")
    with pytest.raises(ValueError, match="default_b"):
        write_compare_viewer(
            tmp_path / "compare.html",
            [panel],
            title="x",
            default_b=("a", "a", "999"),
        )
