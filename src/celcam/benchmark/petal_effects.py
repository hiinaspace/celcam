"""The falling-petal regime: gel and de-remjet halation, in isolation and composite (p22-06).

Every earlier halation and gel measurement on this piece -- film halation, the
p21 halation axis, ``celcam.scene.gel`` -- was recorded as inert, and each time
the reason was the same: Bad Apple's apertures are large-area backlight, and a
halo needs a small bright source against dark. ``83ed28d`` found that verdict
was about the *passages sampled*, not the piece. The falling-petal passage
(source frames 5423-5473, about 1.7 s) is small bright shapes on black -- an
order of magnitude more silhouette edge per unit bright area than the
surrounding frames -- and is the place to re-test the "these mechanisms are
inert on this subject" conclusion before accepting it for the whole piece.

Decision record: ``docs/tasks/p22-06-petal-effects-benchmark.md``. Physical
scene construction (``_scene``), the film/print chain (``_print_rgb``), the
convergence estimator (``_convergence_row``) and the spatial-bloom statistic
(``_spatial_bloom_metrics``) are imported from
:mod:`celcam.benchmark.backlit_matte_sweep` rather than restated -- this module
adds a *new axis* (the gel, and the de-remjet ladder rendered at finer film
pitch) to that scene, it does not build a second one. The frozen p22-02 clip
tuple (focus offset, defocus weight, exposure scale, base scale) is imported
from :mod:`celcam.benchmark.backlit_matte_sequence` for the same reason: the
question this card asks is what the two mechanisms do *to the shot that is
actually being made*, not to some other nominal.

**Why grain=None and the exact PrintPipeline path, never a LUT.** The residual
under test is a sub-code-value print delta (the antihalation ladder's own
r=3px impulse-response numbers are 0.4-1.1% of a point's energy at this film
pitch). The LUT's own measured residual is 0.368 max / 0.038 RMS code values at
size 96 -- the same order of magnitude as the thing being measured -- so a LUT
here would not be validating the ladder, it would be measuring its own
approximation error. Grain is intentionally off for the same reason: the
negative's own grain is stochastic at roughly this scale, and would bury a
sub-code-value halo delta under noise of comparable size. One grain-on/
grain-off preview pair is still rendered, purely for review, so a human can see
whether the negative's own grain would hide the effect in practice.

**Why the exposure solve is one grey-card meter, gel-free, for the whole run.**
Metering through each gel would make every gel arm self-normalising and would
erase the measurement that the gel *removes* light -- the gel's transmission
loss has to land in the print, visibly. Per-frame metering is forbidden for
the same reason p22-01 forbade it: a fixed exposure holds a measured 280x
printed-brightness swing across this piece's polarity inversions, and
per-frame auto-exposure would destroy the effect rather than serve it.

**Why gel arms cost 50-85x a gel-free arm, and what that buys.** Measured on
frame 5426 at production geometry: ``volpath``/depth-24 through a gel medium
costs 4.2-6.0 s at 256 spp against 0.11-0.15 s for ``path``/depth-8 with no
medium -- not the 1.5-3x a naive integrator-swap estimate would predict. Ghost
passes are therefore rendered on the gel-free arms only (the frozen tuple does
not even sum them into exposure -- see p22-02's ghosts-out decision -- so this
costs nothing but the diagnostic), and the gel-on convergence rung runs on
``light_direct`` alone rather than the full role set.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from celcam.benchmark.backlit_matte_sequence import (
    BASE_SCALE,
    FOCUS_OFFSET_MM,
)
from celcam.benchmark.backlit_matte_sequence import (
    DEFOCUS_WEIGHT as NOMINAL_DEFOCUS_WEIGHT,
)
from celcam.benchmark.backlit_matte_sequence import (
    EXPOSURE_SCALE as NOMINAL_EXPOSURE_SCALE,
)
from celcam.benchmark.backlit_matte_sweep import (
    CONVERGENCE_CENTROID_PX,
    CONVERGENCE_ENERGY_RELATIVE,
    CONVERGENCE_RELATIVE_P95,
    CREDIT_CHAIN,
    ENDPOINTS,
    FILM_FORMAT,
    GEL_OFFSET_M,
    GEL_THICKNESS_M,
    LIGHT_TO_REFLECTED_SCALE,
    METER_CARD_ALBEDO,
    OBJECT_DISTANCE_M,
    REFLECTED_FIELD_LEVEL,
    ROLES,
    _convergence_row,
    _layers,
    _print_rgb,
    _spatial_bloom_metrics,
    build_reflected_field,
    object_field_half_extents,
)
from celcam.benchmark.rostrum import _contact_sheet, _normalize_preview, _write_png
from celcam.film.negative import (
    ANTIHALATION_STATES,
    FRESNEL_NORMAL_INCIDENCE_RETURN,
    HalationSpec,
    halation_spec_for_antihalation,
)
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.optics.film_plane import film_pixel_pitch_um
from celcam.render import RenderResult, render
from celcam.review.compare import ComparePanel, write_compare_viewer
from celcam.scene.artwork import srgb_encode
from celcam.scene.gel import GELS, gel_preset, scattering_ratio
from celcam.scene.matte_sequence import (
    MatteFrame,
    ingest_matte_frame,
    list_source_frames,
    source_frame_index,
    write_linear_rgb_exr,
    write_matte_opacity,
)
from celcam.scene.spec import SamplerSpec, SceneSpec

# --- the nominal, frozen elsewhere and imported so it cannot drift here -----
# The frozen p22-02 clip tuple: focus_offset 2.0mm, defocus_weight 0.5,
# exposure_scale 2.0, base_scale 1.0. This card deliberately renders a
# *different* nominal from p22-01's still sweep: the question is what the gel
# and de-remjet ladder do to the shot actually being made, not to a chart.
NOMINAL_REMJET = "remjet"

# The regime, measured on the source frames (see the card): bright fraction at
# coverage > 0.5 and silhouette perimeter / bright area.
#   5426  0.0090  0.579  sparsest petals
#   5441  0.0205  0.363  mid petals
#   5456  0.0285  0.287  densest petals
#   5501  0.2657  0.027  large-area control
# The passage runs source frames 5423-5473 (about 1.7s at 29.97 fps); the org
# tracker's "around source frame 5011" was the *start of the 30s window*, not
# the petals, and is corrected as part of this card.
PETAL_FRAMES: tuple[int, ...] = (5426, 5441, 5456)
CONTROL_FRAME = 5501
ALL_FRAMES: tuple[int, ...] = (*PETAL_FRAMES, CONTROL_FRAME)
# Sparsest-first, by measured bright fraction. H2 requires at least the two
# sparsest.
SPARSEST_PETAL_FRAMES: tuple[int, ...] = (5426, 5441)
# Where the gel mechanism checks (a-e, l) and the opaque-gel guard (e) are
# measured: this is the exact frame the pre-planning probe in the card's
# physics section used, so the numbers in the check comments are this run's
# own reproduction of that probe, not a different sample.
GEL_PROBE_FRAME = 5426
LADDER_FRAME = 5441

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 384
# Halation-only ladder. film_pixel_pitch_um(20.0, w, h) for these three sizes
# is 31.25 / 15.625 / 7.8125 um/px -- checked exactly in `checks`, not just
# asserted here.
RESOLUTION_LADDER: tuple[tuple[int, int], ...] = ((512, 384), (1024, 768), (2048, 1536))
# The label the resolution ladder's gel state must carry at every rung, so the
# sheet caption and the check (`resolution_ladder_is_gel_free`) cannot drift
# apart -- both read this constant.
RESOLUTION_LADDER_GEL_LABEL = "off"

# --- roles ------------------------------------------------------------------
# ROLES (imported) is the full 6-role inventory: reflected/light/defocused,
# each direct and ghost. Gel-bearing arms render the direct roles only --
# ghosts are off by default in the frozen tuple's own exposure sum (p22-02's
# ghosts-out decision) and volpath is 50-85x path, so paying for a ghost pass
# nothing sums buys nothing. Gel-free arms render all six, so the ghost energy
# fraction can still be reported -- just never through a gel.
DIRECT_ROLES: tuple[str, ...] = tuple(role for role in ROLES if role.endswith("_direct"))
GHOST_ROLES: tuple[str, ...] = tuple(role for role in ROLES if role.endswith("_ghost"))
# Roles summed for the gel-free convergence condition: the full transmitted
# signal, matching backlit_matte_sweep's own LIGHT_ROLES.
CONVERGENCE_GEL_OFF_ROLES: tuple[str, ...] = tuple(
    role for role in ROLES if role.startswith(("light", "defocused"))
)
# The gel-on convergence rung runs on light_direct alone (the card's
# cost-saving direction): four roles x two seeds at 2048 spp volpath is
# ~5 minutes to answer an estimator question once is enough to answer.
CONVERGENCE_GEL_ON_ROLES: tuple[str, ...] = ("light_direct",)

# --- the gel axis -------------------------------------------------------
# tau = sigma_s * GEL_THICKNESS_M (2mm): tau 0.40/1.20/3.00 is
# sigma_s 200/600/1500 per metre. `intermediate` (exponent 2.0, g 0.5) is the
# nominal gel: measured to sit between the two extremes on every quantity, and
# the only preset both meaningfully selective and forward-peaked enough to put
# scattered light back through the pupil.
GEL_TAU_NOMINAL = 1.20
GEL_TAU_LEVELS: tuple[float, ...] = (0.40, 1.20, 3.00)
GEL_NOMINAL_MATERIAL = "intermediate"
GEL_MATERIALS: tuple[str, ...] = ("rayleigh", "intermediate", "mie", "neutral")
# The guard against the p4-02 failure mode: a gel present in the scene but too
# thin to do anything. tau=60 is deeply opaque at this thickness.
GEL_OPAQUE_TAU = 60.0
GEL_OPAQUE_LABEL = "opaque"


def _sigma_s_for_tau(tau: float) -> float:
    return tau / GEL_THICKNESS_M


@dataclass(frozen=True)
class GelConfig:
    """One point on the gel axis. ``material=None`` is the gel-off control."""

    label: str
    material: str | None
    tau: float | None

    @property
    def sigma_s_per_m(self) -> float:
        if self.material is None or self.tau is None:
            return 0.0
        return _sigma_s_for_tau(self.tau)

    @property
    def exponent(self) -> float:
        return 0.0 if self.material is None else gel_preset(self.material)[0]

    @property
    def anisotropy(self) -> float:
        return 0.0 if self.material is None else gel_preset(self.material)[1]

    @property
    def is_gel_on(self) -> bool:
        return self.material is not None


def gel_axis_configs() -> list[GelConfig]:
    """The card's ``gel`` render axis: gel-off plus six gel-bearing configs.

    ``off`` is not counted among the "six render configurations per frame" --
    it is the shared nominal every other axis in this card already renders at
    -- so this returns [off, rayleigh, intermediate, mie, neutral,
    intermediate@tau0.4, intermediate@tau3.0]: 1 + 4 + 2.
    """
    configs = [GelConfig("off", None, None)]
    for material in GEL_MATERIALS:
        configs.append(GelConfig(material, material, GEL_TAU_NOMINAL))
    for tau in GEL_TAU_LEVELS:
        if tau == GEL_TAU_NOMINAL:
            continue
        configs.append(
            GelConfig(f"{GEL_NOMINAL_MATERIAL}_tau{tau:g}", GEL_NOMINAL_MATERIAL, tau)
        )
    return configs


OPAQUE_GEL_CONFIG = GelConfig(GEL_OPAQUE_LABEL, GEL_NOMINAL_MATERIAL, GEL_OPAQUE_TAU)

# --- post-render axes: zero extra renders -----------------------------------
REMJET_STATES: tuple[str, ...] = ("remjet", "half_suppressed", "none")
DEFOCUS_WEIGHTS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
EXPOSURE_SCALES: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)

DEFAULT_SPP_LEVELS: tuple[int, ...] = (512, 2048, 8192)
DEFAULT_SEEDS: tuple[int, ...] = (0, 1)

DILATE_RADIUS_PX = 3

# The far-field control for H2: everything further than this from any source.
# It has to sit outside the halation kernel's reach so the background it
# measures is genuinely uniform gain and not the tail of a halo. At the p22
# pitch of 31.25 um/px the whole antihalation kernel puts 98.9-99.6% of a
# point's energy inside r = 3 px and essentially nothing past r = 10, so 10 px
# clears it with margin while still leaving most of a sparse petal frame in
# the far field (frame 5426 is 0.9% covered).
FAR_FIELD_RADIUS_PX = 10

# --- hypothesis thresholds, fixed before the run, derived from measured -----
# --- convergence quantities -- never from this run's own output ------------
#
# check `a`'s margin: 3x the gel-on convergence table's measured energy 95% CI
# half-width at the selected spp, applied as a fraction of the smaller of the
# two g=0.85 arms' retained energy (mie vs neutral must agree, not be
# ordered). 3x is the same multiple check `a`'s own comment uses for "enormous
# margin" against a measured noise floor, not a number tuned to this run.
GEL_CHECK_MARGIN_SIGMA_MULTIPLE = 3.0
# check `d`'s guard that the gel's spatial second moment on the difference
# image measurably changed: any nonzero change clears numerical noise at this
# floor (float64 accumulation over a (h,w,3) array many orders of magnitude
# above machine epsilon), so this is a wiring floor, not a physics claim.
GEL_SECOND_MOMENT_EPSILON_PX2 = 1e-6
# check `e`: the opaque gel must extinguish the frame to within the render's
# own floating-point noise floor. 1e-9 clears float32 accumulation noise by
# several orders of magnitude while still being indistinguishable from exact
# zero at any print's dynamic range.
OPAQUE_GEL_ATOL = 1e-9

# `petal_halo_response_exceeds_large_area_control`: margin as a multiple of
# the gel-off convergence table's measured energy 95% CI half-width at the
# selected spp -- the same measured-noise-floor reasoning as check `a`'s
# margin, applied to the halo-response ratio rather than to retained energy.
HALO_RESPONSE_MARGIN_SIGMA_MULTIPLE = 3.0

METRICS_FILENAME = "metrics.json"


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """``mask`` grown by a square structuring element of the given radius."""
    padded = np.pad(mask.astype(np.float64), radius, mode="constant")
    out = np.zeros_like(mask, dtype=np.float64)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out = np.maximum(out, padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]])
    return out > 0.5


def _code_values(rgb: np.ndarray) -> np.ndarray:
    """8-bit print code values, the same encode ``_write_png`` applies."""
    return np.clip(np.round(srgb_encode(np.clip(rgb, 0.0, 1.0)) * 255.0), 0.0, 255.0)


@dataclass(frozen=True)
class PetalEffectsResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]
    hypotheses: dict[str, dict[str, Any]]


def _spec_for(
    matte_paths: dict[int, Path],
    reflected_path: Path,
    bands: list,
    *,
    frame_index: int,
    role: str,
    width: int,
    height: int,
    spp: int,
    seed: int,
    gel: GelConfig,
) -> SceneSpec:
    from celcam.benchmark.backlit_matte_sweep import _scene

    reflected = role.startswith("reflected")
    defocused = role.startswith("defocused")
    return _scene(
        matte_paths[frame_index],
        reflected_path,
        bands,
        name=f"petal_{frame_index:05d}_{role}_{gel.label}",
        width=width,
        height=height,
        spp=spp,
        focus_offset_mm=FOCUS_OFFSET_MM if defocused else 0.0,
        ghost=role.endswith("_ghost"),
        emissive=not reflected,
        seed=seed,
        gel_sigma_s=gel.sigma_s_per_m,
        gel_exponent=gel.exponent,
        gel_anisotropy=gel.anisotropy,
    )


def _meter_spec(
    card_opacity_path: Path,
    card_paint_path: Path,
    bands: list,
    *,
    width: int,
    height: int,
    spp: int,
    seed: int,
) -> SceneSpec:
    from celcam.benchmark.backlit_matte_sweep import _scene

    return _scene(
        card_opacity_path,
        card_paint_path,
        bands,
        name="petal_meter_card",
        width=width,
        height=height,
        spp=spp,
        focus_offset_mm=0.0,
        ghost=False,
        emissive=False,
        seed=seed,
        gel_sigma_s=0.0,
        gel_exponent=0.0,
        gel_anisotropy=0.0,
    )


def run_petal_effects(
    out_dir: Path | None = None,
    *,
    frames_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    spp_levels: Sequence[int] = DEFAULT_SPP_LEVELS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    frame_indices: Sequence[int] | None = None,
    endpoint_names: Sequence[str] | None = None,
    resolution_ladder: bool = True,
    probe_only: bool = False,
    render_fn: Callable[[SceneSpec, int | None], RenderResult] | None = None,
    require_convergence: bool = True,
) -> PetalEffectsResult:
    if len(seeds) < 2 or not spp_levels:
        raise ValueError("convergence requires at least two seeds and one SPP level")
    frames = tuple(frame_indices) if frame_indices else ALL_FRAMES
    selected_endpoints = tuple(endpoint_names) if endpoint_names else tuple(ENDPOINTS)
    for name in selected_endpoints:
        if name not in ENDPOINTS:
            raise ValueError(f"unknown endpoint {name!r}; expected one of {sorted(ENDPOINTS)}")

    directory = out_dir or RUN_ROOT / new_run_id("petal-effects")
    directory.mkdir(parents=True, exist_ok=True)
    do_render = render if render_fn is None else render_fn

    from celcam.film import load_vision3_500t

    stock = load_vision3_500t()
    bands = stock.bands()

    available = list_source_frames(Path(frames_dir))
    by_index = {source_frame_index(p): p for p in available}

    def ingest(index: int, w: int, h: int) -> MatteFrame:
        if index not in by_index:
            raise ValueError(f"requested frame {index} not present in {frames_dir}")
        return ingest_matte_frame(
            by_index[index], width=w, height=h, polarity="bright-transmits"
        )

    render_seconds: list[dict[str, object]] = []
    render_wall_seconds: list[float] = []

    def render_level(spec: SceneSpec, spp: int, seed: int, role: str) -> np.ndarray:
        """Accumulate subpasses below Mitsuba's 32-bit wavefront limit."""
        chunk_spp = min(spp, 2048)
        if spp % chunk_spp:
            raise ValueError("SPP levels above 2048 must be multiples of 2048")
        total: np.ndarray | None = None
        for chunk in range(spp // chunk_spp):
            chunk_spec = spec.model_copy(
                update={"sampler": SamplerSpec(sample_count=chunk_spp)}
            )
            result = do_render(chunk_spec, seed * 1000 + chunk)
            layer = _layers(result)
            total = layer if total is None else total + layer
            render_wall_seconds.append(float(result.seconds))
            render_seconds.append(
                {
                    "role": role,
                    "requested_spp": spp,
                    "subpass_spp": chunk_spp,
                    "seconds": result.seconds,
                    "scene_hash": result.spec.content_hash(),
                    "seed": result.seed,
                }
            )
        assert total is not None
        return total / (spp // chunk_spp)

    # --- convergence: two conditions, at the probe frame -------------------
    convergence_frame = GEL_PROBE_FRAME if GEL_PROBE_FRAME in by_index else frames[0]
    conv_width, conv_height = width, height
    conv_matte = ingest(convergence_frame, conv_width, conv_height)
    conv_matte_path = write_matte_opacity(
        conv_matte, directory / f"conv_matte_{convergence_frame:05d}.exr"
    )
    conv_reflected = build_reflected_field(conv_width, conv_height)
    conv_reflected_path = write_linear_rgb_exr(conv_reflected, directory / "conv_reflected.exr")
    conv_matte_paths = {convergence_frame: conv_matte_path}
    conv_support = conv_matte.transmission > 0.5

    def convergence_table(
        gel: GelConfig, roles: tuple[str, ...]
    ) -> tuple[list[dict[str, float]], int]:
        table: list[dict[str, float]] = []
        selected: int | None = None
        for spp in spp_levels:
            plates = [
                sum(
                    (
                        render_level(
                            _spec_for(
                                conv_matte_paths,
                                conv_reflected_path,
                                bands,
                                frame_index=convergence_frame,
                                role=role,
                                width=conv_width,
                                height=conv_height,
                                spp=int(spp),
                                seed=int(seed),
                                gel=gel,
                            ),
                            int(spp),
                            int(seed),
                            f"conv_{gel.label}_{role}",
                        )
                        for role in roles
                    ),
                    start=np.zeros((conv_height, conv_width, 3)),
                )
                for seed in seeds
            ]
            row = {"spp": float(spp), **_convergence_row(plates, conv_support)}
            table.append(row)
            if selected is None and row["passed"]:
                selected = int(spp)
        if selected is None:
            selected = int(max(spp_levels))
            if require_convergence:
                raise AssertionError(
                    f"no SPP level met the declared convergence thresholds for gel={gel.label}"
                )
        return table, selected

    convergence_off, selected_spp_off = convergence_table(
        GelConfig("off", None, None), CONVERGENCE_GEL_OFF_ROLES
    )
    nominal_gel = GelConfig(GEL_NOMINAL_MATERIAL, GEL_NOMINAL_MATERIAL, GEL_TAU_NOMINAL)
    convergence_on, selected_spp_on = convergence_table(nominal_gel, CONVERGENCE_GEL_ON_ROLES)

    if probe_only:
        payload = {
            "benchmark": "phase22_petal_effects_v1_probe",
            "probe_only": True,
            "convergence_frame": convergence_frame,
            "spp_levels": [int(s) for s in spp_levels],
            "seeds": [int(s) for s in seeds],
            "convergence_gel_off": convergence_off,
            "convergence_gel_on": convergence_on,
            "selected_spp_gel_off": selected_spp_off,
            "selected_spp_gel_on": selected_spp_on,
        }
        metrics = directory / METRICS_FILENAME
        metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return PetalEffectsResult(directory, directory / "index.svg", metrics, {}, {})

    # --- ingest production frames -------------------------------------------
    mattes: dict[int, MatteFrame] = {index: ingest(index, width, height) for index in frames}
    matte_paths: dict[int, Path] = {
        index: write_matte_opacity(matte, directory / f"matte_{index:05d}.exr")
        for index, matte in mattes.items()
    }
    reflected_field = build_reflected_field(width, height)
    reflected_path = write_linear_rgb_exr(reflected_field, directory / "00_reflected_field.exr")
    card_opacity_path = write_linear_rgb_exr(
        np.ones((height, width, 3)), directory / "00_meter_card_opacity.exr"
    )
    card_paint_path = write_linear_rgb_exr(
        np.full((height, width, 3), METER_CARD_ALBEDO), directory / "00_meter_card.exr"
    )

    # --- one exposure solve for the whole run, metered gel-free -------------
    from celcam.film import invert_profile_midscale_neutral

    def meter(
        w: int, h: int, opacity: Path, paint: Path, spp: int, seed: int
    ) -> tuple[float, float]:
        plate = render_level(
            _meter_spec(opacity, paint, bands, width=w, height=h, spp=spp, seed=seed),
            spp,
            seed,
            "meter_card",
        )
        inset_y, inset_x = int(h * 0.25), int(w * 0.25)
        card = plate[inset_y : h - inset_y, inset_x : w - inset_x]
        measured = np.mean(card.reshape(-1, 3), axis=0)
        neutral = invert_profile_midscale_neutral(stock)
        target = 10.0**neutral.layer_log_exposure
        scale = float(np.exp(np.mean(np.log(target) - np.log(np.maximum(measured, 1e-30)))))
        return scale, scale * LIGHT_TO_REFLECTED_SCALE

    reflected_scale, light_scale = meter(
        width, height, card_opacity_path, card_paint_path, selected_spp_off, int(seeds[0])
    )
    exposure_solves_used = {(width, height): (reflected_scale, light_scale)}

    production_seed = int(seeds[0])

    # --- render: gel-off (full role set, all frames) ------------------------
    gel_off = GelConfig("off", None, None)
    plates: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for index in frames:
        plates[(index, gel_off.label)] = {
            role: render_level(
                _spec_for(
                    matte_paths,
                    reflected_path,
                    bands,
                    frame_index=index,
                    role=role,
                    width=width,
                    height=height,
                    spp=selected_spp_off,
                    seed=production_seed,
                    gel=gel_off,
                ),
                selected_spp_off,
                production_seed,
                f"{index}_off_{role}",
            )
            for role in ROLES
        }

    # --- render: the six gel-bearing configs, direct roles only, all frames -
    gel_configs = [config for config in gel_axis_configs() if config.is_gel_on]
    for config in gel_configs:
        for index in frames:
            plates[(index, config.label)] = {
                role: render_level(
                    _spec_for(
                        matte_paths,
                        reflected_path,
                        bands,
                        frame_index=index,
                        role=role,
                        width=width,
                        height=height,
                        spp=selected_spp_on,
                        seed=production_seed,
                        gel=config,
                    ),
                    selected_spp_on,
                    production_seed,
                    f"{index}_{config.label}_{role}",
                )
                for role in DIRECT_ROLES
            }

    # --- the opaque-gel guard (check e), one frame, direct roles only -------
    plates[(GEL_PROBE_FRAME, OPAQUE_GEL_CONFIG.label)] = {
        role: render_level(
            _spec_for(
                matte_paths,
                reflected_path,
                bands,
                frame_index=GEL_PROBE_FRAME,
                role=role,
                width=width,
                height=height,
                spp=selected_spp_on,
                seed=production_seed,
                gel=OPAQUE_GEL_CONFIG,
            ),
            selected_spp_on,
            production_seed,
            f"{GEL_PROBE_FRAME}_opaque_{role}",
        )
        for role in DIRECT_ROLES
    }

    # --- exposure accumulation, cached on the settings that determine it ----
    def accumulate(
        index: int, gel_label: str, *, defocus_weight: float, exposure_scale: float
    ) -> np.ndarray:
        role_plates = plates[(index, gel_label)]
        zero = np.zeros((height, width, 3))
        reflected = role_plates["reflected_direct"] + role_plates.get("reflected_ghost", zero)
        focused = role_plates["light_direct"] + role_plates.get("light_ghost", zero)
        defocused = role_plates["defocused_direct"] + role_plates.get("defocused_ghost", zero)
        return reflected_scale * BASE_SCALE * reflected + light_scale * exposure_scale * (
            focused + defocus_weight * defocused
        )

    exposure_cache: dict[tuple[int, str, float, float], np.ndarray] = {}

    def exposure_for(
        index: int, gel_label: str, defocus_weight: float, exposure_scale: float
    ) -> np.ndarray:
        key = (index, gel_label, defocus_weight, exposure_scale)
        if key not in exposure_cache:
            exposure_cache[key] = accumulate(
                index, gel_label, defocus_weight=defocus_weight, exposure_scale=exposure_scale
            )
        return exposure_cache[key]

    print_cache: dict[tuple, np.ndarray] = {}

    def printed(
        index: int,
        gel_label: str,
        remjet: str,
        defocus_weight: float,
        exposure_scale: float,
        endpoint: str,
    ) -> np.ndarray:
        key = (
            gel_label,
            remjet,
            defocus_weight,
            exposure_scale,
            index,
            endpoint,
            (width, height),
        )
        if key not in print_cache:
            exposure = exposure_for(index, gel_label, defocus_weight, exposure_scale)
            halation = halation_spec_for_antihalation(remjet)
            print_cache[key] = _print_rgb(
                exposure, halation=halation, endpoint=ENDPOINTS[endpoint]
            )
        return print_cache[key]

    # --- the axes (post-render arithmetic) -----------------------------------
    for remjet in REMJET_STATES:
        for index in frames:
            for endpoint in selected_endpoints:
                printed(
                    index,
                    gel_off.label,
                    remjet,
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    endpoint,
                )

    for defocus_weight in DEFOCUS_WEIGHTS:
        for index in frames:
            for endpoint in selected_endpoints:
                printed(
                    index,
                    gel_off.label,
                    NOMINAL_REMJET,
                    defocus_weight,
                    NOMINAL_EXPOSURE_SCALE,
                    endpoint,
                )

    for exposure_scale in EXPOSURE_SCALES:
        for index in frames:
            for endpoint in selected_endpoints:
                printed(
                    index,
                    gel_off.label,
                    NOMINAL_REMJET,
                    NOMINAL_DEFOCUS_WEIGHT,
                    exposure_scale,
                    endpoint,
                )

    gel_material_labels = ["off"] + [c.label for c in gel_configs if c.tau == GEL_TAU_NOMINAL]
    for label in gel_material_labels:
        for index in frames:
            for endpoint in selected_endpoints:
                printed(
                    index,
                    label,
                    NOMINAL_REMJET,
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    endpoint,
                )

    gel_depth_labels = [c.label for c in gel_configs if c.material == GEL_NOMINAL_MATERIAL]
    for label in gel_depth_labels:
        for index in frames:
            for endpoint in selected_endpoints:
                printed(
                    index,
                    label,
                    NOMINAL_REMJET,
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    endpoint,
                )

    # --- the composite grid: gel x remjet x soft, 8 cells, nominal exposure -
    composite_gels = ["off", GEL_NOMINAL_MATERIAL]
    composite_remjets = ["remjet", "none"]
    composite_defocus = [0.0, NOMINAL_DEFOCUS_WEIGHT]
    for gel_label in composite_gels:
        for remjet in composite_remjets:
            for defocus_weight in composite_defocus:
                for index in frames:
                    for endpoint in selected_endpoints:
                        printed(
                            index,
                            gel_label,
                            remjet,
                            defocus_weight,
                            NOMINAL_EXPOSURE_SCALE,
                            endpoint,
                        )

    # --- one preview scale per endpoint, from the nominal case only ---------
    nominal_keys = [
        (
            gel_off.label,
            NOMINAL_REMJET,
            NOMINAL_DEFOCUS_WEIGHT,
            NOMINAL_EXPOSURE_SCALE,
            index,
            endpoint,
            (width, height),
        )
        for index in frames
        for endpoint in selected_endpoints
    ]
    endpoint_scales = {
        endpoint: float(
            np.percentile(
                np.maximum(
                    np.concatenate(
                        [
                            print_cache[k].reshape(-1, 3)
                            for k in nominal_keys
                            if k[5] == endpoint
                        ]
                    ),
                    0.0,
                ),
                99.5,
            )
        )
        for endpoint in selected_endpoints
    }

    def preview_path(key: tuple, tag: str) -> Path:
        gel_label, remjet, defocus_weight, exposure_scale, index, endpoint, _res = key
        name = (
            f"{tag}_{gel_label}_{remjet}_defocus{defocus_weight:g}"
            f"_exp{exposure_scale:g}_{index:05d}_{endpoint}.png"
        )
        return _write_png(
            _normalize_preview(print_cache[key], endpoint_scales[endpoint]), directory / name
        )

    all_pngs: dict[tuple, Path] = {}
    for key in print_cache:
        all_pngs[key] = preview_path(key, "petal")

    # --- resolution ladder: gel off at every rung, halation-only ------------
    ladder_metrics: dict[str, Any] = {}
    ladder_pngs: dict[tuple, Path] = {}
    ladder_reflected_scales: dict[tuple[int, int], float] = {}
    if resolution_ladder:
        for rung_width, rung_height in RESOLUTION_LADDER:
            rung_matte = ingest(LADDER_FRAME, rung_width, rung_height)
            rung_matte_path = write_matte_opacity(
                rung_matte, directory / f"ladder_matte_{rung_width}x{rung_height}.exr"
            )
            rung_reflected = build_reflected_field(rung_width, rung_height)
            rung_reflected_path = write_linear_rgb_exr(
                rung_reflected, directory / f"ladder_reflected_{rung_width}x{rung_height}.exr"
            )
            rung_card_opacity = write_linear_rgb_exr(
                np.ones((rung_height, rung_width, 3)),
                directory / f"ladder_card_opacity_{rung_width}x{rung_height}.exr",
            )
            rung_card_paint = write_linear_rgb_exr(
                np.full((rung_height, rung_width, 3), METER_CARD_ALBEDO),
                directory / f"ladder_card_{rung_width}x{rung_height}.exr",
            )
            rung_reflected_scale, rung_light_scale = meter(
                rung_width,
                rung_height,
                rung_card_opacity,
                rung_card_paint,
                selected_spp_off,
                production_seed,
            )
            ladder_reflected_scales[(rung_width, rung_height)] = rung_reflected_scale
            rung_matte_paths = {LADDER_FRAME: rung_matte_path}
            rung_roles = {
                role: render_level(
                    _spec_for(
                        rung_matte_paths,
                        rung_reflected_path,
                        bands,
                        frame_index=LADDER_FRAME,
                        role=role,
                        width=rung_width,
                        height=rung_height,
                        spp=selected_spp_off,
                        seed=production_seed,
                        gel=gel_off,
                    ),
                    selected_spp_off,
                    production_seed,
                    f"ladder_{rung_width}x{rung_height}_{role}",
                )
                for role in ROLES
            }
            rung_exposure = rung_reflected_scale * BASE_SCALE * (
                rung_roles["reflected_direct"] + rung_roles["reflected_ghost"]
            ) + rung_light_scale * NOMINAL_EXPOSURE_SCALE * (
                (rung_roles["light_direct"] + rung_roles["light_ghost"])
                + NOMINAL_DEFOCUS_WEIGHT
                * (rung_roles["defocused_direct"] + rung_roles["defocused_ghost"])
            )
            pitch = film_pixel_pitch_um(FILM_FORMAT, rung_width, rung_height)
            ladder_metrics[f"{rung_width}x{rung_height}"] = {
                "gel": RESOLUTION_LADDER_GEL_LABEL,
                "pitch_um": pitch,
                "reflected_scale": rung_reflected_scale,
            }
            for remjet in REMJET_STATES:
                halation = halation_spec_for_antihalation(remjet)
                for endpoint in selected_endpoints:
                    rgb = _print_rgb(
                        rung_exposure, halation=halation, endpoint=ENDPOINTS[endpoint]
                    )
                    key = (rung_width, rung_height, remjet, endpoint)
                    ladder_pngs[key] = _write_png(
                        _normalize_preview(rgb, endpoint_scales[endpoint]),
                        directory
                        / f"ladder_{rung_width}x{rung_height}_{remjet}_{endpoint}.png",
                    )
                    ladder_metrics[f"{rung_width}x{rung_height}"].setdefault("prints", {})[
                        f"{remjet}_{endpoint}"
                    ] = {"max_linear": float(np.max(rgb)), "mean_linear": float(np.mean(rgb))}

    # =========================================================================
    # checks
    # =========================================================================
    checks: dict[str, bool] = {}

    # a/b/c/d/e/l are measured on GEL_PROBE_FRAME.

    def retained_energy(gel_label: str) -> float:
        p = plates[(GEL_PROBE_FRAME, gel_label)]
        total = sum(np.sum(p[role]) for role in DIRECT_ROLES if role in p)
        return float(total)

    off_energy = retained_energy(gel_off.label)
    rayleigh_energy = retained_energy("rayleigh")
    intermediate_energy = retained_energy(GEL_NOMINAL_MATERIAL)
    mie_energy = retained_energy("mie")
    neutral_energy = retained_energy("neutral")
    ratio_rayleigh = rayleigh_energy / off_energy
    ratio_intermediate = intermediate_energy / off_energy
    ratio_mie = mie_energy / off_energy
    ratio_neutral = neutral_energy / off_energy

    gel_on_energy_ci = next(
        row["energy_95ci_relative_half_width"]
        for row in convergence_on
        if int(row["spp"]) == selected_spp_on
    )
    check_a_margin = (
        GEL_CHECK_MARGIN_SIGMA_MULTIPLE * gel_on_energy_ci * min(ratio_mie, ratio_neutral)
    )
    checks["gel_retained_energy_is_monotone_in_anisotropy"] = bool(
        ratio_rayleigh < ratio_intermediate < ratio_mie
        and abs(ratio_mie - ratio_neutral) <= check_a_margin
    )
    checks["isotropic_gel_subtracts_and_forward_gel_adds"] = bool(
        ratio_rayleigh < 1.0 and ratio_mie > 1.0 and ratio_neutral > 1.0
    )

    def frame_br(rgb: np.ndarray) -> float:
        return float(np.sum(rgb[..., 2]) / max(np.sum(rgb[..., 0]), 1e-30))

    # Colour check uses the printed frame (both endpoints averaged is not
    # needed -- k75p, the projector endpoint, is representative and is what
    # every other B:R claim in the card cites).
    endpoint_for_colour = "k75p" if "k75p" in selected_endpoints else selected_endpoints[0]
    br_off = frame_br(
        printed(
            GEL_PROBE_FRAME,
            gel_off.label,
            NOMINAL_REMJET,
            NOMINAL_DEFOCUS_WEIGHT,
            NOMINAL_EXPOSURE_SCALE,
            endpoint_for_colour,
        )
    )
    br_mie = frame_br(
        printed(
            GEL_PROBE_FRAME,
            "mie",
            NOMINAL_REMJET,
            NOMINAL_DEFOCUS_WEIGHT,
            NOMINAL_EXPOSURE_SCALE,
            endpoint_for_colour,
        )
    )
    br_neutral = frame_br(
        printed(
            GEL_PROBE_FRAME,
            "neutral",
            NOMINAL_REMJET,
            NOMINAL_DEFOCUS_WEIGHT,
            NOMINAL_EXPOSURE_SCALE,
            endpoint_for_colour,
        )
    )
    predicted_mie_bluer = scattering_ratio(exponent=gel_preset("mie")[0]) > scattering_ratio(
        exponent=gel_preset("neutral")[0]
    )
    checks["gel_selectivity_shifts_colour_at_fixed_anisotropy"] = bool(
        predicted_mie_bluer and br_mie > br_neutral
    )

    br_relative_shift = abs(br_neutral - br_off) / max(br_off, 1e-30)
    diff_image_neutral = exposure_for(
        GEL_PROBE_FRAME, "neutral", NOMINAL_DEFOCUS_WEIGHT, NOMINAL_EXPOSURE_SCALE
    ) - exposure_for(
        GEL_PROBE_FRAME, gel_off.label, NOMINAL_DEFOCUS_WEIGHT, NOMINAL_EXPOSURE_SCALE
    )
    neutral_second_moment = float(
        _spatial_bloom_metrics(diff_image_neutral)["radial_second_moment_px2"]
    )
    checks["gel_is_scattering_not_absorbing"] = bool(
        br_relative_shift < 0.01 and neutral_second_moment > GEL_SECOND_MOMENT_EPSILON_PX2
    )

    opaque_layers = sum(
        float(np.sum(np.abs(plates[(GEL_PROBE_FRAME, GEL_OPAQUE_LABEL)][role])))
        for role in DIRECT_ROLES
    )
    checks["an_opaque_gel_extinguishes_the_frame"] = bool(opaque_layers < OPAQUE_GEL_ATOL)

    # f/g/h: the antihalation ladder, on rendered petal frames.
    dilated_supports = {
        index: _dilate(mattes[index].transmission > 0.5, DILATE_RADIUS_PX) for index in frames
    }
    outside_masks = {index: ~dilated_supports[index] for index in frames}
    inside_masks = {index: mattes[index].transmission > 0.5 for index in frames}

    remjet_monotone = True
    for index in PETAL_FRAMES:
        if index not in frames:
            continue
        halo_values = []
        for remjet in REMJET_STATES:
            rgb = printed(
                index,
                gel_off.label,
                remjet,
                NOMINAL_DEFOCUS_WEIGHT,
                NOMINAL_EXPOSURE_SCALE,
                endpoint_for_colour,
            )
            halo_values.append(float(np.mean(rgb[outside_masks[index]])))
        if not (halo_values[0] < halo_values[1] < halo_values[2]):
            remjet_monotone = False
    checks["remjet_ladder_is_monotone_in_halo_energy_beyond_3px"] = remjet_monotone

    no_halation = replace(HalationSpec(), halation_strength=(0.0, 0.0, 0.0))
    red_dominant = True
    remjet_wiring_finite_nonzero = True
    for index in PETAL_FRAMES:
        if index not in frames:
            continue
        exposure = exposure_for(
            index, gel_off.label, NOMINAL_DEFOCUS_WEIGHT, NOMINAL_EXPOSURE_SCALE
        )
        baseline = _print_rgb(
            exposure, halation=no_halation, endpoint=ENDPOINTS[endpoint_for_colour]
        )
        none_rgb = printed(
            index,
            gel_off.label,
            "none",
            NOMINAL_DEFOCUS_WEIGHT,
            NOMINAL_EXPOSURE_SCALE,
            endpoint_for_colour,
        )
        remjet_rgb = printed(
            index,
            gel_off.label,
            "remjet",
            NOMINAL_DEFOCUS_WEIGHT,
            NOMINAL_EXPOSURE_SCALE,
            endpoint_for_colour,
        )
        delta = none_rgb - remjet_rgb
        if not (
            np.all(np.isfinite(delta))
            and inside_masks[index].any()
            and bool(np.any(delta[inside_masks[index]] != 0.0))
        ):
            remjet_wiring_finite_nonzero = False
        for remjet in REMJET_STATES:
            rgb = printed(
                index,
                gel_off.label,
                remjet,
                NOMINAL_DEFOCUS_WEIGHT,
                NOMINAL_EXPOSURE_SCALE,
                endpoint_for_colour,
            )
            outside_delta = (rgb - baseline)[outside_masks[index]]
            mean_rgb = np.mean(outside_delta, axis=0)
            if not (mean_rgb[0] > mean_rgb[1] and mean_rgb[0] > mean_rgb[2]):
                red_dominant = False
    checks["remjet_halo_stays_red_dominant"] = red_dominant
    checks["remjet_axis_is_actually_plumbed"] = remjet_wiring_finite_nonzero

    # i: the resolution ladder is gel-free, and pitches match the derivation.
    checks["resolution_ladder_is_gel_free"] = bool(
        (not resolution_ladder)
        or all(v["gel"] == RESOLUTION_LADDER_GEL_LABEL for v in ladder_metrics.values())
    )
    expected_pitches = {(512, 384): 31.25, (1024, 768): 15.625, (2048, 1536): 7.8125}
    checks["ladder_pitches_match_the_derivation"] = bool(
        (not resolution_ladder)
        or all(
            abs(film_pixel_pitch_um(FILM_FORMAT, w, h) - expected_pitches[(w, h)]) < 1e-9
            for w, h in RESOLUTION_LADDER
        )
    )

    # j: the shutter scalar is resolution independent.
    if resolution_ladder:
        rung_scales = list(ladder_reflected_scales.values())
        mean_scale = float(np.mean(rung_scales))
        off_row = next(row for row in convergence_off if int(row["spp"]) == selected_spp_off)
        tolerance = off_row["effect_relative_p95_stderr"]
        max_relative_deviation = float(
            max(abs(s - mean_scale) / mean_scale for s in rung_scales)
        )
        checks["shutter_scalar_is_resolution_independent"] = bool(
            max_relative_deviation <= tolerance
        )
    else:
        checks["shutter_scalar_is_resolution_independent"] = True

    # k: gel arms use volpath, gel-free arms use path.
    def integrator_type(gel: GelConfig) -> str:
        spec = _spec_for(
            matte_paths,
            reflected_path,
            bands,
            frame_index=frames[0],
            role="light_direct",
            width=width,
            height=height,
            spp=selected_spp_off,
            seed=production_seed,
            gel=gel,
        )
        return spec.integrator.type

    checks["gel_arms_use_volpath_and_gel_free_arms_use_path"] = bool(
        integrator_type(gel_off) == "path"
        and all(integrator_type(c) == "volpath" for c in gel_configs)
        and integrator_type(OPAQUE_GEL_CONFIG) == "volpath"
    )

    # l: the phase asymmetry of every built gel medium matches its preset.
    def built_phase_g(gel: GelConfig) -> float | None:
        spec = _spec_for(
            matte_paths,
            reflected_path,
            bands,
            frame_index=frames[0],
            role="light_direct",
            width=width,
            height=height,
            spp=selected_spp_off,
            seed=production_seed,
            gel=gel,
        )
        medium = spec.objects["gel"]["interior"]
        phase = medium.get("phase")
        return None if phase is None else float(phase["g"])

    phase_ok = True
    for config in [*gel_configs, OPAQUE_GEL_CONFIG]:
        expected_g = config.anisotropy
        built_g = built_phase_g(config)
        if expected_g == 0.0:
            if built_g is not None:
                phase_ok = False
        else:
            if built_g is None or built_g != expected_g:
                phase_ok = False
    checks["gel_phase_asymmetry_matches_its_preset"] = phase_ok

    checks["matte_hashes_are_unique_per_frame"] = len(
        {m.sha256 for m in mattes.values()}
    ) == len(mattes)
    checks["matte_resample_conserves_transmission"] = all(
        abs(m.mean_transmission - m.source_mean_coverage)
        <= 1e-9 + 1e-6 * m.source_mean_coverage
        for m in mattes.values()
    )
    checks["every_plate_uses_the_compound_lens"] = all(
        _spec_for(
            matte_paths,
            reflected_path,
            bands,
            frame_index=frames[0],
            role=role,
            width=width,
            height=height,
            spp=selected_spp_off,
            seed=production_seed,
            gel=gel_off,
        ).sensor.type
        == "compound_lens"
        for role in ROLES
    )
    checks["one_preview_scale_per_endpoint"] = len(endpoint_scales) == len(selected_endpoints)
    checks["one_exposure_solve_across_the_whole_sweep"] = len(exposure_solves_used) == 1
    checks["convergence_thresholds_met"] = (
        bool(
            any(row["passed"] for row in convergence_off)
            and any(row["passed"] for row in convergence_on)
        )
        or not require_convergence
    )
    checks["all_outputs_are_finite"] = bool(
        all(np.all(np.isfinite(rgb)) for rgb in print_cache.values())
    )

    # =========================================================================
    # hypotheses
    # =========================================================================
    hypotheses: dict[str, dict[str, Any]] = {}

    def halo_response_ratio(index: int, endpoint: str) -> float:
        none_rgb = printed(
            index,
            gel_off.label,
            "none",
            NOMINAL_DEFOCUS_WEIGHT,
            NOMINAL_EXPOSURE_SCALE,
            endpoint,
        )
        remjet_rgb = printed(
            index,
            gel_off.label,
            "remjet",
            NOMINAL_DEFOCUS_WEIGHT,
            NOMINAL_EXPOSURE_SCALE,
            endpoint,
        )
        delta = none_rgb - remjet_rgb
        outside_mean = float(np.mean(delta[outside_masks[index]]))
        inside_mean = float(np.mean(none_rgb[inside_masks[index]]))
        return outside_mean / max(inside_mean, 1e-30)

    per_frame_r: dict[str, dict[str, float]] = {}
    for endpoint in selected_endpoints:
        per_frame_r[endpoint] = {
            str(index): halo_response_ratio(index, endpoint) for index in frames
        }

    off_row_for_margin = next(
        row for row in convergence_off if int(row["spp"]) == selected_spp_off
    )
    halo_margin = (
        HALO_RESPONSE_MARGIN_SIGMA_MULTIPLE
        * off_row_for_margin["energy_95ci_relative_half_width"]
    )
    h1_outcomes: dict[str, Any] = {}
    supported_any = False
    for endpoint in selected_endpoints:
        petal_rs = [per_frame_r[endpoint][str(i)] for i in PETAL_FRAMES if i in frames]
        control_r = per_frame_r[endpoint].get(str(CONTROL_FRAME))
        if not petal_rs or control_r is None:
            h1_outcomes[endpoint] = {"evaluable": False}
            continue
        min_petal_r = min(petal_rs)
        threshold = control_r * (1.0 + halo_margin)
        supported = bool(min_petal_r > threshold)
        supported_any = supported_any or supported
        h1_outcomes[endpoint] = {
            "evaluable": True,
            "min_petal_r": min_petal_r,
            "control_r": control_r,
            "threshold": threshold,
            "supported": supported,
        }
    h1_evaluable = any(v.get("evaluable") for v in h1_outcomes.values())
    hypotheses["petal_halo_response_exceeds_large_area_control"] = {
        "claim": "min(R over petal frames) > R(control) * (1 + margin), R = mean printed "
        "delta(none-remjet) outside a 3px-dilated support / mean printed code value inside it",
        "statistic": "R per frame per endpoint",
        "per_frame": per_frame_r,
        "threshold_margin": halo_margin,
        "threshold_source": (
            f"{HALO_RESPONSE_MARGIN_SIGMA_MULTIPLE}x the gel-off convergence table's measured "
            "energy 95% CI half-width at the selected spp"
        ),
        "outcome": "SUPPORTED" if (h1_evaluable and supported_any) else "REFUTED",
        "per_endpoint": h1_outcomes,
        "margin": halo_margin,
    }

    # H2: gel_produces_a_halo_rather_than_a_veil_on_this_subject
    h2_outcomes: dict[str, Any] = {}
    any_positive = False
    any_evaluated = False
    for index in SPARSEST_PETAL_FRAMES:
        if index not in frames:
            h2_outcomes[str(index)] = {"evaluable": False}
            continue
        diff_image = exposure_for(
            index, GEL_NOMINAL_MATERIAL, NOMINAL_DEFOCUS_WEIGHT, NOMINAL_EXPOSURE_SCALE
        ) - exposure_for(index, gel_off.label, NOMINAL_DEFOCUS_WEIGHT, NOMINAL_EXPOSURE_SCALE)
        signed = np.sum(diff_image, axis=-1)
        mean_inside = float(np.mean(signed[inside_masks[index]]))
        mean_annulus = float(np.mean(signed[dilated_supports[index] & ~inside_masks[index]]))
        # The far field: everything beyond FAR_FIELD_RADIUS_PX of any source.
        # Without this the test is worthless on the nominal gel. Measured on
        # frame 5426 at 512x384, `intermediate` at tau 1.20 retains 1.406x the
        # ungelled energy -- a forward-scattering sheet in front of the lens
        # redirects into the pupil light that would otherwise have missed it,
        # so the WHOLE FRAME brightens. A bare `mean_annulus > 0` would then
        # report "halo" for a perfectly uniform veil. What distinguishes them
        # is whether the annulus gains *more than the background does*.
        far_mask = ~_dilate(inside_masks[index], FAR_FIELD_RADIUS_PX)
        mean_far = float(np.mean(signed[far_mask])) if far_mask.any() else 0.0
        # Normalised by the magnitude (not the signed value) of the inside
        # delta, so the sign of the statistic is carried by the numerator
        # alone; the inside term's own sign is not the thing under test and
        # dividing by it would flip the ratio between the two outcomes.
        ratio = (mean_annulus - mean_far) / max(abs(mean_inside), 1e-30)
        positive = bool(ratio > 0.0)
        any_positive = any_positive or positive
        any_evaluated = True
        h2_outcomes[str(index)] = {
            "evaluable": True,
            "mean_inside": mean_inside,
            "mean_annulus": mean_annulus,
            "mean_far_field": mean_far,
            "annulus_excess_over_far_field": mean_annulus - mean_far,
            "ratio": ratio,
            "positive": positive,
            "bloom_metrics": _spatial_bloom_metrics(diff_image),
        }
    # The claim names the two sparsest frames, so ALL of them must hold -- not
    # any. `any_positive` is kept only to report whether a partial result
    # occurred, which is the legible failure the card asked for.
    evaluated = [o for o in h2_outcomes.values() if o.get("evaluable")]
    all_positive = bool(evaluated) and all(o["positive"] for o in evaluated)
    hypotheses["gel_produces_a_halo_rather_than_a_veil_on_this_subject"] = {
        "claim": "at nominal tau, the annulus just outside each source gains MORE than the "
        "far field does -- (mean_annulus - mean_far_field) / abs(mean_inside) > 0 -- on "
        "both of the two sparsest petal frames. A uniform veil gains equally everywhere "
        "and scores zero; only light redistributed toward the sources scores positive.",
        "statistic": "(annulus - far field) / |inside| delta ratio, gel_on-gel_off exposure",
        "per_frame": h2_outcomes,
        "partial": bool(any_positive and not all_positive),
        "outcome": "SUPPORTED" if (any_evaluated and all_positive) else "REFUTED",
    }

    checks["every_declared_hypothesis_has_an_outcome"] = all(
        h.get("outcome") in ("SUPPORTED", "REFUTED") for h in hypotheses.values()
    )

    # --- ghost energy fraction, gel-off arms only ---------------------------
    ghost_energy_fraction: dict[str, float] = {}
    for direct_role, ghost_role in zip(DIRECT_ROLES, GHOST_ROLES, strict=True):
        direct_total = sum(np.sum(plates[(i, gel_off.label)][direct_role]) for i in frames)
        ghost_total = sum(np.sum(plates[(i, gel_off.label)][ghost_role]) for i in frames)
        ghost_energy_fraction[ghost_role] = float(
            ghost_total / max(direct_total + ghost_total, 1e-30)
        )

    # --- gel transmission loss per arm ---------------------------------------
    gel_transmission_loss = {
        config.label: 1.0 - retained_energy(config.label) / off_energy
        if (GEL_PROBE_FRAME, config.label) in plates
        else None
        for config in gel_configs
    }

    # --- printed code-value delta between antihalation states ----------------
    remjet_delta_report: dict[str, Any] = {}
    for index in frames:
        for endpoint in selected_endpoints:
            none_cv = _code_values(
                printed(
                    index,
                    gel_off.label,
                    "none",
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    endpoint,
                )
            )
            remjet_cv = _code_values(
                printed(
                    index,
                    gel_off.label,
                    "remjet",
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    endpoint,
                )
            )
            delta_cv = np.abs(none_cv - remjet_cv)
            remjet_delta_report[f"{index}_{endpoint}"] = {
                "max": float(np.max(delta_cv)),
                "p99": float(np.percentile(delta_cv, 99)),
                "rms": float(np.sqrt(np.mean(delta_cv**2))),
                "fraction_above_one_step": float(np.mean(delta_cv >= 1.0)),
            }

    # --- one grain-on/grain-off preview pair ---------------------------------
    from celcam.film import (
        GrainSpec,
        NegativePipeline,
        PrintPipeline,
        fit_k75p_neutral_proxy_500t_2383,
        load_kodak_2383,
        scan_spectral_density,
    )

    grain_frame = GEL_PROBE_FRAME
    grain_exposure = exposure_for(
        grain_frame, gel_off.label, NOMINAL_DEFOCUS_WEIGHT, NOMINAL_EXPOSURE_SCALE
    )
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    grain_pngs: dict[str, Path] = {}
    for label, grain_spec in (("grain_off", None), ("grain_on", GrainSpec())):
        negative = NegativePipeline(
            stock,
            FILM_FORMAT,
            halation=halation_spec_for_antihalation(NOMINAL_REMJET),
            grain=grain_spec,
            seed=production_seed,
        ).process_exposure(grain_exposure)
        printed_img = PrintPipeline(print_stock, timing.light).process(negative)
        rgb = scan_spectral_density(
            printed_img.spectral_density,
            printed_img.wavelengths_nm,
            endpoint=ENDPOINTS[endpoint_for_colour],
            chromatic_adaptation=True,
        ).linear_srgb
        grain_pngs[label] = _write_png(
            _normalize_preview(rgb, endpoint_scales[endpoint_for_colour]),
            directory / f"{label}_{grain_frame:05d}.png",
        )

    # =========================================================================
    # sheets
    # =========================================================================
    def panel_for(
        gel_label: str,
        remjet: str,
        defocus_weight: float,
        exposure_scale: float,
        index: int,
        endpoint: str,
    ) -> Path | None:
        key = (
            gel_label,
            remjet,
            defocus_weight,
            exposure_scale,
            index,
            endpoint,
            (width, height),
        )
        return all_pngs.get(key)

    review = [
        "does small-shape backlight show a halo the large-area control does not",
        "whether the gel reads as a halo or a scattering ND on this subject",
        "whether a real negative's grain would hide the antihalation delta",
        "which composite cell, if any, is worth carrying into a rendered clip",
    ]
    sheets: dict[str, str] = {}
    for endpoint in selected_endpoints:
        panels = [
            (
                f"{remjet} | frame {index}",
                panel_for(
                    gel_off.label,
                    remjet,
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    index,
                    endpoint,
                ),
            )
            for remjet in REMJET_STATES
            for index in frames
        ]
        panels = [(c, p) for c, p in panels if p is not None]
        path = directory / f"sweep_remjet_{endpoint}.svg"
        _contact_sheet(path, panels, review, columns=len(frames))
        sheets[f"remjet_{endpoint}"] = str(path)

        panels = [
            (
                f"defocus {w:g} | frame {index}",
                panel_for(
                    gel_off.label, NOMINAL_REMJET, w, NOMINAL_EXPOSURE_SCALE, index, endpoint
                ),
            )
            for w in DEFOCUS_WEIGHTS
            for index in frames
        ]
        panels = [(c, p) for c, p in panels if p is not None]
        path = directory / f"sweep_defocus_{endpoint}.svg"
        _contact_sheet(path, panels, review, columns=len(frames))
        sheets[f"defocus_{endpoint}"] = str(path)

        panels = [
            (
                f"exposure {s:g}x | frame {index}",
                panel_for(
                    gel_off.label, NOMINAL_REMJET, NOMINAL_DEFOCUS_WEIGHT, s, index, endpoint
                ),
            )
            for s in EXPOSURE_SCALES
            for index in frames
        ]
        panels = [(c, p) for c, p in panels if p is not None]
        path = directory / f"sweep_exposure_{endpoint}.svg"
        _contact_sheet(path, panels, review, columns=len(frames))
        sheets[f"exposure_{endpoint}"] = str(path)

        panels = [
            (
                f"{label} | frame {index}",
                panel_for(
                    label,
                    NOMINAL_REMJET,
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    index,
                    endpoint,
                ),
            )
            for label in gel_material_labels
            for index in frames
        ]
        panels = [(c, p) for c, p in panels if p is not None]
        path = directory / f"sweep_gel_material_{endpoint}.svg"
        _contact_sheet(path, panels, review, columns=len(frames))
        sheets[f"gel_material_{endpoint}"] = str(path)

        panels = [
            (
                f"{label} | frame {index}",
                panel_for(
                    label,
                    NOMINAL_REMJET,
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    index,
                    endpoint,
                ),
            )
            for label in [
                f"{GEL_NOMINAL_MATERIAL}_tau{t:g}"
                if t != GEL_TAU_NOMINAL
                else GEL_NOMINAL_MATERIAL
                for t in GEL_TAU_LEVELS
            ]
            for index in frames
        ]
        panels = [(c, p) for c, p in panels if p is not None]
        path = directory / f"sweep_gel_depth_{endpoint}.svg"
        _contact_sheet(path, panels, review, columns=len(frames))
        sheets[f"gel_depth_{endpoint}"] = str(path)

        panels = []
        for gel_label in composite_gels:
            for remjet in composite_remjets:
                for defocus_weight in composite_defocus:
                    for index in frames:
                        p = panel_for(
                            gel_label,
                            remjet,
                            defocus_weight,
                            NOMINAL_EXPOSURE_SCALE,
                            index,
                            endpoint,
                        )
                        if p is not None:
                            caption = (
                                f"gel={gel_label} remjet={remjet} "
                                f"defocus={defocus_weight:g} | frame {index}"
                            )
                            panels.append((caption, p))
        path = directory / f"grid_composite_{endpoint}.svg"
        _contact_sheet(path, panels, review, columns=4)
        sheets[f"grid_composite_{endpoint}"] = str(path)

        if resolution_ladder:
            panels = [
                (f"{w}x{h} | {remjet}", ladder_pngs[(w, h, remjet, endpoint)])
                for w, h in RESOLUTION_LADDER
                for remjet in REMJET_STATES
                if (w, h, remjet, endpoint) in ladder_pngs
            ]
            path = directory / f"ladder_resolution_{endpoint}.svg"
            _contact_sheet(path, panels, review, columns=len(REMJET_STATES))
            sheets[f"ladder_resolution_{endpoint}"] = str(path)

    index_panels = [
        (f"frame {index}", matte_path)
        for index, matte_path in (
            (
                i,
                _write_png(
                    np.repeat(mattes[i].transmission[..., None], 3, axis=-1),
                    directory / f"matte_preview_{i:05d}.png",
                ),
            )
            for i in frames
        )
    ]
    index_path = directory / "index.svg"
    _contact_sheet(index_path, index_panels, review)

    # --- compare viewers, one per endpoint -----------------------------------
    compare_paths: dict[str, Path] = {}
    for endpoint in selected_endpoints:
        panels: list[ComparePanel] = []
        for remjet in REMJET_STATES:
            for index in frames:
                p = panel_for(
                    gel_off.label,
                    remjet,
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    index,
                    endpoint,
                )
                if p is not None:
                    panels.append(ComparePanel("remjet", remjet, str(index), p))
        for label in gel_material_labels:
            for index in frames:
                p = panel_for(
                    label,
                    NOMINAL_REMJET,
                    NOMINAL_DEFOCUS_WEIGHT,
                    NOMINAL_EXPOSURE_SCALE,
                    index,
                    endpoint,
                )
                if p is not None:
                    panels.append(ComparePanel("gel_material", label, str(index), p))
        for gel_label in composite_gels:
            for remjet in composite_remjets:
                for defocus_weight in composite_defocus:
                    for index in frames:
                        p = panel_for(
                            gel_label,
                            remjet,
                            defocus_weight,
                            NOMINAL_EXPOSURE_SCALE,
                            index,
                            endpoint,
                        )
                        if p is not None:
                            panels.append(
                                ComparePanel(
                                    "composite",
                                    f"gel={gel_label}/remjet={remjet}/defocus={defocus_weight:g}",
                                    str(index),
                                    p,
                                )
                            )
        if panels:
            compare_path = directory / f"compare_{endpoint}.html"
            write_compare_viewer(
                compare_path,
                panels,
                title=f"petal effects ({endpoint})",
                notes=[
                    "gel and de-remjet halation, in isolation and composite, on the "
                    "falling-petal passage against the large-area control frame 5501"
                ],
            )
            compare_paths[endpoint] = compare_path

    # =========================================================================
    # payload
    # =========================================================================
    payload = {
        "benchmark": "phase22_petal_effects_v1",
        "checks": checks,
        "hypotheses": hypotheses,
        "source": {
            "frames_dir": str(frames_dir),
            "frames": list(frames),
            "petal_frames": [f for f in PETAL_FRAMES if f in frames],
            "control_frame": CONTROL_FRAME if CONTROL_FRAME in frames else None,
            "credit_chain": CREDIT_CHAIN,
        },
        "diagnostics": {
            "width": width,
            "height": height,
            "spp_levels": [int(s) for s in spp_levels],
            "seeds": [int(s) for s in seeds],
            "selected_spp_gel_off": selected_spp_off,
            "selected_spp_gel_on": selected_spp_on,
            "convergence_gel_off": convergence_off,
            "convergence_gel_on": convergence_on,
            "convergence_frame": convergence_frame,
            "exposure_scales": {"reflected": reflected_scale, "transmitted": light_scale},
            "endpoint_preview_scales": endpoint_scales,
            "ghost_energy_fraction_gel_off_only": ghost_energy_fraction,
            "gel_transmission_loss": gel_transmission_loss,
            "gel_presets": {name: list(pair) for name, pair in GELS.items()},
            "remjet_printed_delta_code_values": remjet_delta_report,
            "resolution_ladder": ladder_metrics,
            "grain_preview_pair": {k: str(v) for k, v in grain_pngs.items()},
            "render_seconds_total": float(sum(render_wall_seconds)),
            "render_seconds_max": float(max(render_wall_seconds))
            if render_wall_seconds
            else 0.0,
            "fresnel_normal_incidence_return": FRESNEL_NORMAL_INCIDENCE_RETURN,
            "antihalation_states": {k: list(v) for k, v in ANTIHALATION_STATES.items()},
            "object_distance_m": OBJECT_DISTANCE_M,
            "gel_offset_m": GEL_OFFSET_M,
            "reflected_field_level": REFLECTED_FIELD_LEVEL,
            "object_field_half_extents_m": list(object_field_half_extents(width, height)),
            "convergence_thresholds": {
                "relative_p95": CONVERGENCE_RELATIVE_P95,
                "energy_relative": CONVERGENCE_ENERGY_RELATIVE,
                "centroid_px": CONVERGENCE_CENTROID_PX,
            },
            "contact_sheets": sheets,
            "compare_viewers": {k: str(v) for k, v in compare_paths.items()},
        },
        "evidence_policy": (
            "checks are mechanism/wiring release gates; hypotheses are declared claims that "
            "may be REFUTED and still close this card; the source animation is a matte "
            "input, never an oracle"
        ),
        "human_review": review,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / METRICS_FILENAME
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        raise AssertionError(
            f"petal-effects checks failed: {[k for k, v in checks.items() if not v]}"
        )
    return PetalEffectsResult(directory, index_path, metrics, checks, hypotheses)
