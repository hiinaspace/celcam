"""Write ``shots/night_street_sparkles.toml``: night_street with the neon at s = 0.5 of its
Academy-equivalent softening (the R7 ladder rung) plus a ``sparkles`` T-light pass.

The derived spec is committed; this script documents how it was made.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEON_DEFOCUS_FRAME = 0.005529604917
NEON_SPREAD_FRAME = 0.004700292053
TOML_S = 0.5  # night_street.toml declares the neon at s = 0.5 since 2026-10-21
S = 0.5

HEADER = """# night_street plus a T-light sparkle pass (R7). Derived from night_street.toml by
# probes/r7_sparkles_spec.py: the neon is at s = 0.5 of its Academy-equivalent softening
# (the ladder rung), and a `sparkles` pass is added: pinholes punched in a black card
# (assets/shots/night_street/make_sparkles.py), back-lit through a pale gel, heavily
# over-exposed (ratio 400 left the stars invisible; 4000 showed them, 8000 is declared),
# so a point highlight can carry a lens-front star filter.
"""

PASS = """
[[t_passes]]               # sparkles: 8 pinholes (lamp bulb, 3 chrome glints, 4 sky), in focus
name = "sparkles"
mask = "t_sparkles.png"
gel = { srgb = "#fffaf0" }
exposure_ratio = 8000.0
"""


def main() -> None:
    text = (ROOT / "shots/night_street.toml").read_text()
    for old, new in (
        (
            f"defocus_frame = {NEON_DEFOCUS_FRAME * TOML_S:.10g}",
            f"defocus_frame = {NEON_DEFOCUS_FRAME * S:.10g}",
        ),
        (
            f"spread_frame = {NEON_SPREAD_FRAME * TOML_S:.10g}",
            f"spread_frame = {NEON_SPREAD_FRAME * S:.10g}",
        ),
    ):
        assert old in text
        text = text.replace(old, new)
    (ROOT / "shots/night_street_sparkles.toml").write_text(HEADER + text + PASS)


if __name__ == "__main__":
    main()
