"""Backlit holdout-matte still sweep through the dangerous-light chain (p22-01).

Drives the accepted Phase 12/16 transmitted-light chain with an *external*
silhouette frame sequence instead of an authored aperture chart, and sweeps the
handful of settings that are a matter of taste until one tuple can be frozen and
carried into a rendered clip.

Why this needs its own module rather than a flag on ``dangerous-light-still``:

* **The subject is a different optical regime.** Every earlier dangerous-light
  subject is small bright apertures against dark, sized so the chart stays clear
  of the frame edge. A silhouette animation is large-area backlight that fills
  the frame and whose polarity inverts, so the plate must be sized to *exactly*
  the imaged object field rather than comfortably larger than it.

* **The film is not square.** 4:3 is the first non-square film here.
  ``FilmSpec`` already carries independent width/height and the compound-lens
  sensor derives its extents from the film aspect
  (``celcam.optics.sensor``), so nothing in the optics changes — but the plate
  has to be given the same aspect, or the matte would be anamorphically
  stretched onto it.

The comparator boundary is **not** re-derived here. It is the p16-01 one, used
verbatim: the neutralised sharp transmitted-light plate, aperture white fixed to
4.0 scene-linear, bloom applied there, the scalar undone for a common preview,
and never bloom applied to an independently normalised PNG.

**There is no Gaussian control arm.** p16-01 carried one to establish that
Eevee's pyramid is not a single blur of matched width and energy; that point is
made and reviewed, and the question this card asks is narrower — how the physical
chain differs from the post-process people actually ship. Eevee's kernel width is
still measured and recorded (:func:`eevee_impulse_sigma`), because it is what
makes the radius and intensity sweeps readable.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from celcam.benchmark.rostrum import _contact_sheet, _normalize_preview, _write_png
from celcam.benchmark.shimmer_mixtures import _halation_spec
from celcam.bloom import BloomResult, BloomSettings, bright_pass, eevee_bloom
from celcam.film import (
    HalationSpec,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    invert_profile_midscale_neutral,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.fixtures.lens import DATA
from celcam.imageio import SpectralImage, read_exr, write_exr
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.optics.film_format import LEGACY_20MM_DIAGONAL
from celcam.optics.paraxial import finite_conjugate
from celcam.optics.prescription import parse_pbrt_lens
from celcam.render import RenderResult, render
from celcam.scene.gel import FORWARD_ANISOTROPY, RAYLEIGH_EXPONENT, gel_object
from celcam.scene.lighting import blackbody_area_light, blackbody_spectrum
from celcam.scene.matte_sequence import (
    MATTE_FILTER_TYPE,
    MatteFrame,
    Polarity,
    area_resample,
    frame_statistics,
    ingest_matte_frame,
    list_source_frames,
    read_source_coverage,
    source_frame_index,
    write_linear_rgb_exr,
    write_matte_opacity,
)
from celcam.scene.spec import FilmSpec, IntegratorSpec, SamplerSpec, SceneSpec, SensorSpec

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 384
DEFAULT_SPP_LEVELS = (512, 2048, 8192)
DEFAULT_SEEDS = (0, 1, 2, 3)
DEFAULT_REVIEW_FRAMES = 6
DEFAULT_SCAN_STRIDE = 15

# Inherited unchanged from the Phase 12/16 still so the two are comparable.
FOCUS_OFFSET_MM = 4.0
GHOST_PATH = (2, 4)
# Declared, not derived: the pre-p23-04 20 mm diagonal, kept so this
# benchmark's historical outputs reproduce exactly (celcam.optics.film_format).
FILM_FORMAT = LEGACY_20MM_DIAGONAL
OBJECT_DISTANCE_M = 2.0
LIGHT_TO_REFLECTED_SCALE = 0.25
HDR_SCALE = 4.0

# No PIXEL_SIZE_UM constant. The film pitch is not free to declare: it follows
# from FILM_FORMAT and the render size exactly as the sensor derives its
# own extents, and every benchmark that wrote 10.0 by hand was modelling a
# different format from the one it shot. See celcam.optics.film_plane.

# The stand lamp, front lights and light box alike. 3200 K is the practical
# animation-stand tungsten p1-05 declared, and it is a *guess about the rig*,
# not a fit: bisecting the bundled 500T profile's own inverted neutral puts that
# profile at 2936 K, so 3200 K leaves a measured 0.39 stops of red-to-blue.
# Choosing 2936 K instead would fit a lamp to a profile digitisation and would
# silently go wrong the day a better profile lands. The mismatch stays visible.
#
# A real light box also carries opal diffuser and heat-absorbing glass, which
# would make it bluer than the front lights -- 0.63 stops against 0.39 using the
# printer's KG3 as a stand-in. No light-box glass has been measured here, and
# borrowing the printer's would dress a prior as a measurement, so the box is
# bare. See the p22-01 card for the full table.
LAMP_TEMPERATURE_K = 3200.0

# The light box sits behind the cel, far enough back not to be in focus with it
# and wide enough to fill the apertures at every field angle the lens accepts.
LIGHTBOX_OFFSET_M = 0.05
LIGHTBOX_MARGIN = 1.5

# The gel sits in a holder just in front of the taking lens, not against the
# cel: a diffuser at the artwork would blur the artwork, while one at the lens
# spreads the *image* of it, which is the effect described on real rostrums.
GEL_OFFSET_M = 0.15
GEL_THICKNESS_M = 0.002

# The reflected field behind the matte. Not zero: a literal zero exposure sits
# off the bottom of the H-D curve, so print black would be set by the profile's
# clamp rather than by the stock, and every dark-frame comparison would be
# measuring the clamp. Matches ``dangerous_light_still.build_still_artwork``.
REFLECTED_FIELD_LEVEL = 0.025
REFLECTED_FIELD_VIGNETTE = 0.008

# The grey card the shutter is metered off. 0.18 is the standard photographic
# card, and it is deliberately *not* any surface in the shot: metering the
# holdout paint would drive black to profile neutral and cancel whatever albedo
# REFLECTED_FIELD_LEVEL was given. At these two numbers the paint sits
# log2(0.18 / 0.025) = 2.85 stops under the card.
METER_CARD_ALBEDO = 0.18

# The plate is sized to the paraxial object field times this margin, so real
# distortion cannot pull the plate's own edge into frame. The cost is that the
# outermost ~2% of the source frame is cropped, which is declared rather than
# hidden.
FIELD_MARGIN = 1.02

# Coarse scan grid for frame selection. Small because it only has to rank
# frames by gross coverage and silhouette perimeter, never to be rendered.
SCAN_WIDTH, SCAN_HEIGHT = 64, 48

EXPOSURE_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
HALATION_SCALES = (0.0, 0.5, 1.0, 2.0)
BASE_SCALES = (0.0, 0.5, 1.0, 2.0)
EEVEE_THRESHOLDS = (0.5, 0.8, 1.2, 2.0)
EEVEE_KNEES = (0.1, 0.5, 1.0)
EEVEE_INTENSITIES = (0.025, 0.05, 0.10, 0.20)

# The defocused pass, on two independent axes. `FOCUS_OFFSETS_MM` moves the film
# plane for that pass and needs a re-render; `DEFOCUS_WEIGHTS` scales how much of
# it is added to the sharp pass and does not, the transmitted passes being summed
# linearly. They are separate because they answer different questions: how *wide*
# the soft component is, and how *much* of the shoulder comes from defocus rather
# than from halation. The nominal 4.0 mm was inherited unchanged from the p12/p16
# still, whose subject was small bright apertures; human review of the first real
# run read it as excessive on large-area backlight, which is the expected
# outcome for a value that was never chosen for this regime.
FOCUS_OFFSETS_MM = (1.0, 2.0, 4.0, 8.0)
DEFOCUS_WEIGHTS = (0.0, 0.25, 0.5, 1.0)

NOMINAL_EXPOSURE_SCALE = 1.0
NOMINAL_HALATION_SCALE = 1.0
NOMINAL_BASE_SCALE = 1.0
NOMINAL_FOCUS_OFFSET_MM = FOCUS_OFFSET_MM
NOMINAL_DEFOCUS_WEIGHT = 1.0

ROLES = (
    "reflected_direct",
    "reflected_ghost",
    "light_direct",
    "light_ghost",
    "defocused_direct",
    "defocused_ghost",
)
LIGHT_ROLES = ("light_direct", "light_ghost", "defocused_direct", "defocused_ghost")
DEFOCUSED_ROLES = ("defocused_direct", "defocused_ghost")
SHARP_ROLES = tuple(role for role in ROLES if role not in DEFOCUSED_ROLES)


@dataclass(frozen=True)
class PhysicalCase:
    """One point on one physical axis. Every other axis sits at its nominal."""

    label: str
    exposure_scale: float = NOMINAL_EXPOSURE_SCALE
    halation_scale: float = NOMINAL_HALATION_SCALE
    base_scale: float = NOMINAL_BASE_SCALE
    focus_offset_mm: float = NOMINAL_FOCUS_OFFSET_MM
    defocus_weight: float = NOMINAL_DEFOCUS_WEIGHT

    def settings(self) -> dict[str, float]:
        return {
            "exposure_scale": self.exposure_scale,
            "halation_scale": self.halation_scale,
            "base_scale": self.base_scale,
            "focus_offset_mm": self.focus_offset_mm,
            "defocus_weight": self.defocus_weight,
        }


ENDPOINTS: dict[str, Literal["d65_scan", "k75p_projector"]] = {
    "k75p": "k75p_projector",
    "d65": "d65_scan",
}

# Recorded into every run's metrics.json. The driving input for this card is
# the Bad Apple!! shadow-art PV, whose canonical form is the official upload
# rather than the far more widely linked unauthorised reprint. No permissive
# licence exists at any link in the chain, so this is credit, not a licence,
# and it belongs in the provenance record rather than in a comment.
CREDIT_CHAIN = (
    "composition: ZUN, Bad Apple!!, Touhou 4 Lotus Land Story, 1998",
    "arrangement: Masayoshi Minoshima / Alstroemeria Records feat. nomico, "
    "Lovelight, 2007-05-20",
    "storyboard: MMM, niconico nm3601701, 2008-06",
    "shadow-art animation: Anira, niconico sm8628149, 2009-10-27",
    "official MV: Alstroemeria Records, YouTube i41KoE0iMYU, 2020-05-21",
)
RIGHTS_STATUS = (
    "no permissive licence at any link in the credit chain; source frames are read from an "
    "external directory and never committed; publication of rendered output is a separate "
    "unresolved decision"
)

# p12-01's declared convergence gate, unchanged: the claim is about the
# estimator, not about the subject, so it transfers to a new subject at a new
# resolution while the *selected spp* does not.
CONVERGENCE_RELATIVE_P95 = 0.10
CONVERGENCE_ENERGY_RELATIVE = 0.05
CONVERGENCE_CENTROID_PX = 0.25


@dataclass(frozen=True)
class BacklitMatteSweepResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


@dataclass(frozen=True)
class FrameScan:
    """A coarse read of one source frame, used only to choose review frames."""

    index: int
    path: Path
    mean_transmission: float
    edge_density: float


def build_reflected_field(width: int, height: int) -> np.ndarray:
    """Dark neutral reflected field behind the matte, at the film aspect."""
    yy, xx = np.indices((height, width))
    u, v = (xx + 0.5) / width, (yy + 0.5) / height
    vignette = np.clip(((u - 0.5) ** 2 + (v - 0.5) ** 2) / 0.5, 0.0, 1.0)
    value = REFLECTED_FIELD_LEVEL - REFLECTED_FIELD_VIGNETTE * vignette
    return np.repeat(value[..., None], 3, axis=-1)


def object_field_half_extents(width: int, height: int) -> tuple[float, float]:
    """Paraxial object-side half-extents, in metres, that fill the film exactly.

    The film's physical extents come from the declared ``FILM_FORMAT`` and the
    render size, exactly as ``celcam.optics.sensor`` derives them; dividing by the
    paraxial transverse magnification gives the object-side footprint the sensor
    images. Sizing the plate from this rather than from a hand-picked constant
    is what lets the matte fill the frame edge to edge.
    """
    lens = parse_pbrt_lens(DATA)
    conjugate = finite_conjugate(lens, OBJECT_DISTANCE_M)
    film_width_mm, film_height_mm = FILM_FORMAT.extents_mm(width, height)
    film_width_m, film_height_m = film_width_mm * 1e-3, film_height_mm * 1e-3
    magnification = abs(conjugate.transverse_magnification)
    return (
        float(film_width_m / magnification / 2.0 * FIELD_MARGIN),
        float(film_height_m / magnification / 2.0 * FIELD_MARGIN),
    )


def _scene(
    opacity_path: Path,
    paint_path: Path,
    bands: list,
    *,
    name: str,
    width: int,
    height: int,
    spp: int,
    focus_offset_mm: float,
    ghost: bool,
    emissive: bool,
    seed: int,
    gel_sigma_s: float = 0.0,
    gel_exponent: float = RAYLEIGH_EXPONENT,
    gel_anisotropy: float = FORWARD_ANISOTROPY,
) -> SceneSpec:
    """One rostrum pass: a holdout cel over a light box, front lights on or off.

    Both passes see the same geometry. What changes is which source is lit --
    the light box behind for the transmitted pass, the front lights for the
    reflected pass -- which is what an operator actually switches at the stand.
    Keeping them as two renders rather than one is what lets the sweep scale the
    base against the backlight without re-rendering either.
    """
    import mitsuba as mi

    lens = parse_pbrt_lens(DATA)
    conjugate = finite_conjugate(lens, OBJECT_DISTANCE_M)
    lens_length = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    object_z = conjugate.image_distance_m + lens_length + OBJECT_DISTANCE_M
    half_x, half_y = object_field_half_extents(width, height)
    # The matte is a holdout: opaque paint with cut apertures, not a light. Its
    # structure therefore lives in the mask's opacity, leaving the light box
    # uniform and able to carry a real lamp spectrum. ``raw`` is True here and
    # only here -- opacity is geometric coverage and must stay flat across
    # wavelength. See ``matte_sequence.write_matte_opacity``.
    plate: dict[str, Any] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f()
        .translate([0, 0, object_z])
        .rotate(axis=[1, 0, 0], angle=180)
        .scale([half_x, half_y, 1]),
        "bsdf": {
            "type": "mask",
            "opacity": {
                "type": "bitmap",
                "filename": str(opacity_path),
                "filter_type": MATTE_FILTER_TYPE,
                "raw": True,
            },
            "nested": {
                "type": "diffuse",
                "reflectance": {
                    "type": "bitmap",
                    "filename": str(paint_path),
                    "filter_type": MATTE_FILTER_TYPE,
                    # Never raw=true: the paint EXR is already linear so no
                    # decode happens, but the spectral upsample must. See
                    # ``celcam.scene.artwork``.
                    "raw": False,
                },
            },
        },
    }
    # The light box sits just behind the cel. It is present in both passes: with
    # the lamp off it is a dark diffusing surface, and it has to keep occluding
    # the apertures or the reflected pass would see the front-light environment
    # straight through the holes.
    lightbox: dict[str, Any] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f()
        .translate([0, 0, object_z + LIGHTBOX_OFFSET_M])
        .rotate(axis=[1, 0, 0], angle=180)
        .scale([half_x * LIGHTBOX_MARGIN, half_y * LIGHTBOX_MARGIN, 1]),
    }
    if emissive:
        lightbox["emitter"] = blackbody_area_light(LAMP_TEMPERATURE_K)
    else:
        lightbox["bsdf"] = {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}}
    objects: dict[str, Any] = {"plate": plate, "lightbox": lightbox}
    if gel_sigma_s > 0.0:
        # A filter holder in front of the lens, which is where a rostrum
        # operator actually puts a gel -- between the artwork and the taking
        # lens, not against the cel. Scattering is wavelength-selective and
        # forward-peaked; see celcam.scene.gel for why both are needed.
        #
        # exponent and anisotropy are a pair, not independent knobs: particle
        # size sets selectivity and forward-peaking together, and
        # celcam.scene.gel's GELS/gel_preset is what keeps them consistent. A
        # caller here should draw both from gel_preset(name), never set one
        # without the other.
        objects["gel"] = gel_object(
            z_m=GEL_OFFSET_M,
            thickness_m=GEL_THICKNESS_M,
            half_extent_m=max(half_x, half_y) * LIGHTBOX_MARGIN,
            sigma_s_per_m=gel_sigma_s,
            exponent=gel_exponent,
            anisotropy=gel_anisotropy,
        )
    if not emissive:
        # Front lighting, as a furnace rather than two lamps on arms. The
        # furnace is a declared simplification: it fixes the spectrum, which is
        # the error this pass exists to remove, but it cannot produce the
        # centre-to-edge falloff that real lamps at +/-35 degrees do. That
        # falloff is currently painted into the paint texture instead, which is
        # the artwork carrying the lamps' job -- see the p22-01 card.
        objects["env"] = {
            "type": "constant",
            "radiance": blackbody_spectrum(LAMP_TEMPERATURE_K),
        }
    return SceneSpec(
        name=name,
        description="finite-conjugate backlit holdout matte through compound lens",
        film=FilmSpec(width=width, height=height, bands=bands),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0, 0, 0],
            target=[0, 0, 1],
            lens_file=str(DATA),
            film_diagonal_mm=FILM_FORMAT.sensor_diagonal_mm(width, height),
            film_distance_mm=conjugate.image_distance_m * 1000.0 + focus_offset_mm,
            ghost_path=GHOST_PATH if ghost else None,
        ),
        sampler=SamplerSpec(sample_count=spp),
        # volpath only when there is a medium to traverse: it is the same
        # estimator otherwise, but it is not free, and a scene with no gel should
        # not pay for one.
        integrator=IntegratorSpec(
            type="volpath" if gel_sigma_s > 0.0 else "path",
            max_depth=24 if gel_sigma_s > 0.0 else 8,
        ),
        seed=seed,
        objects=objects,
    )


def _layers(result: RenderResult) -> np.ndarray:
    return np.stack(
        [result.image.channel(f"film_{c}") for c in ("red", "green", "blue")], axis=-1
    ).astype(np.float64)


def _print_rgb(
    exposure: np.ndarray,
    *,
    halation: HalationSpec | None,
    endpoint: Literal["d65_scan", "k75p_projector"],
) -> np.ndarray:
    negative_stock = load_vision3_500t()
    negative = NegativePipeline(
        negative_stock,
        FILM_FORMAT,
        halation=halation,
        grain=None,
    ).process_exposure(exposure)
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    printed = PrintPipeline(print_stock, timing.light).process(negative)
    return scan_spectral_density(
        printed.spectral_density,
        printed.wavelengths_nm,
        endpoint=endpoint,
        chromatic_adaptation=endpoint == "k75p_projector",
    ).linear_srgb


def _spatial_bloom_metrics(
    bloom: np.ndarray, support: np.ndarray | None = None
) -> dict[str, Any]:
    energy_map = np.maximum(np.sum(bloom, axis=-1), 0.0)
    energy = float(np.sum(energy_map))
    yy, xx = np.indices(energy_map.shape)
    cx = float(np.sum(xx * energy_map) / max(energy, 1e-30))
    cy = float(np.sum(yy * energy_map) / max(energy, 1e-30))
    radius2 = (xx - cx) ** 2 + (yy - cy) ** 2
    rgb_energy = np.sum(np.maximum(bloom, 0.0), axis=(0, 1))
    result: dict[str, Any] = {
        "energy": energy,
        "centroid_xy": [cx, cy],
        "radial_second_moment_px2": float(np.sum(radius2 * energy_map) / max(energy, 1e-30)),
        "energy_rgb_chromaticity": (
            rgb_energy / max(float(np.sum(rgb_energy)), 1e-30)
        ).tolist(),
    }
    if support is not None:
        result["core_energy"] = float(np.sum(energy_map[support]))
        result["spill_outside_matte"] = float(np.sum(energy_map[~support]))
    return result


def eevee_impulse_sigma(height: int, width: int, settings: BloomSettings) -> float:
    """Width of Eevee's bloom kernel at this resolution, from its impulse response.

    Reported so the radius and intensity sweeps can be read in pixels rather
    than in Eevee's unitless ``radius`` parameter, and kept as the answer to a
    question p16-01 got right only by accident of its subject.

    p16-01 measured the same quantity from the image, as the second moment
    Eevee's pyramid added: ``sigma = sqrt((M2(bloom) - M2(bright_pass)) / 2)``.
    That is a correct reading of a convolution's variance addition **only when
    the source is compact**. It is not correct here, and the failure is not
    subtle — measured at 512x384 with the legacy defaults, against an
    impulse-response sigma of 46.68 px:

    ==========================  ==========  ===================================
    source geometry             p16 sigma   note
    ==========================  ==========  ===================================
    4 px aperture                   46.83   0.3% from impulse; p16's own regime
    disc, 35% of frame              44.16   95% of impulse; still usable
    disc, 70% of frame              16.99   36% of impulse; badly wrong
    inverted (bright periphery)      0.50   *negative* difference; degenerate
    ==========================  ==========  ===================================

    Blurring only increases the radial second moment about the centroid if the
    energy is concentrated there. For a source bright at the *periphery* —
    which is exactly what a polarity-inverted silhouette frame is — blurring
    pulls energy inward and the difference goes negative, so the estimator
    clamps to its floor. A silhouette animation inverts polarity throughout, so
    the p16 estimator swings between 46.8 px and 0.5 px from frame to frame
    while describing a kernel that never changed. Anything matched to it — as
    p16's Gaussian control was — would not be matched to anything.

    Measuring the same quantity from a centred delta instead removes the
    subject from the estimate entirely: what is wanted is the width of Eevee's
    kernel at this resolution, which is a property of the pyramid depth and
    sample scale alone. It reproduces p16's answer in p16's regime to 0.3%, so
    this is a repair of an estimator outside its domain, not a new measurement.

    ``dangerous_light_still`` deliberately keeps the original formula: its
    subject is compact, its result is reviewed and accepted, and there is no
    reason to disturb it.
    """
    impulse = np.zeros((height, width, 3))
    impulse[height // 2, width // 2] = 1.0e4
    return float(
        np.sqrt(
            max(
                float(
                    _spatial_bloom_metrics(eevee_bloom(impulse, settings).bloom)[
                        "radial_second_moment_px2"
                    ]
                )
                / 2.0,
                0.25,
            )
        )
    )


def _filmic_display_proxy(image: np.ndarray) -> np.ndarray:
    """The p16-01 declared display proxy, unchanged. Not an OCIO LUT port."""
    positive = np.maximum(np.nan_to_num(image, nan=0.0, posinf=1e20, neginf=0.0), 0.0)
    luminance = positive @ np.array([0.2126, 0.7152, 0.0722])
    return positive * (luminance / (1.0 + luminance) / np.maximum(luminance, 1e-12))[..., None]


def scan_source_frames(
    frames: Sequence[Path], *, stride: int, polarity: Polarity
) -> list[FrameScan]:
    """Coarsely read every ``stride``-th frame, for selection only."""
    if stride < 1:
        raise ValueError("scan stride must be at least 1")
    scans: list[FrameScan] = []
    for path in frames[::stride]:
        coverage = read_source_coverage(path)
        transmission = area_resample(
            coverage if polarity == "bright-transmits" else 1.0 - coverage,
            height=SCAN_HEIGHT,
            width=SCAN_WIDTH,
        )
        gy, gx = np.gradient(transmission)
        scans.append(
            FrameScan(
                index=source_frame_index(path),
                path=path,
                mean_transmission=float(np.mean(transmission)),
                edge_density=float(np.mean(np.hypot(gy, gx))),
            )
        )
    return scans


def select_review_frames(scans: Sequence[FrameScan], count: int) -> list[FrameScan]:
    """Pick review stills by a declared coverage rule, not by eye.

    The rule targets the states that stress different parts of the chain: a
    white-dominant frame (large-area backlight, where the H-D shoulder is
    tested), a dark-dominant one (where print black and halation spill are
    tested), the frame with the most silhouette perimeter (edge transfer), the
    largest coverage jump between consecutive scanned frames (a polarity
    inversion or cut), and two interior quantiles so the sweep is not decided
    entirely by extremes.
    """
    if not scans:
        raise ValueError("no scanned frames to select from")
    if count < 1:
        raise ValueError("review frame count must be positive")
    means = np.array([s.mean_transmission for s in scans])
    edges = np.array([s.edge_density for s in scans])
    picks: list[int] = [
        int(np.argmax(means)),
        int(np.argmin(means)),
        int(np.argmax(edges)),
    ]
    if len(scans) > 1:
        picks.append(int(np.argmax(np.abs(np.diff(means)))) + 1)
    for quantile in (0.5, 0.25, 0.75):
        picks.append(int(np.argmin(np.abs(means - np.quantile(means, quantile)))))
    ordered: list[int] = []
    for pick in picks:
        if pick not in ordered:
            ordered.append(pick)
    # Pad from evenly spaced positions if the rule collapsed onto few frames.
    for pick in np.linspace(0, len(scans) - 1, num=count).astype(int):
        if len(ordered) >= count:
            break
        if int(pick) not in ordered:
            ordered.append(int(pick))
    return [scans[index] for index in sorted(ordered[:count])]


def _convergence_row(plates: Sequence[np.ndarray], support: np.ndarray) -> dict[str, float]:
    stack = np.stack(plates)
    mean = np.mean(stack, axis=0)
    stderr = np.std(stack, axis=0, ddof=1) / np.sqrt(stack.shape[0])
    effect = float(np.mean(np.sum(mean[support], axis=-1)))
    relative = float(np.percentile(np.sum(stderr[support], axis=-1), 95)) / max(effect, 1e-30)
    weights = np.maximum(np.sum(stack, axis=-1), 0.0)
    energies = np.sum(weights, axis=(1, 2))
    energy_relative = (1.96 * float(np.std(energies, ddof=1)) / np.sqrt(len(energies))) / max(
        float(np.mean(energies)), 1e-30
    )
    yy, xx = np.indices(weights.shape[1:])
    centroids = np.stack(
        [
            np.sum(weights * xx, axis=(1, 2)) / energies,
            np.sum(weights * yy, axis=(1, 2)) / energies,
        ],
        axis=-1,
    )
    centroid_se = float(np.max(np.std(centroids, axis=0, ddof=1) / np.sqrt(len(energies))))
    return {
        "effect_relative_p95_stderr": relative,
        "energy_95ci_relative_half_width": energy_relative,
        "centroid_standard_error_px": centroid_se,
        "passed": float(
            relative < CONVERGENCE_RELATIVE_P95
            and energy_relative < CONVERGENCE_ENERGY_RELATIVE
            and centroid_se < CONVERGENCE_CENTROID_PX
        ),
    }


def run_backlit_matte_sweep(
    out_dir: Path | None = None,
    *,
    frames_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    spp_levels: Sequence[int] = DEFAULT_SPP_LEVELS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    frame_indices: Sequence[int] | None = None,
    review_frames: int = DEFAULT_REVIEW_FRAMES,
    scan_stride: int = DEFAULT_SCAN_STRIDE,
    polarity: Polarity = "bright-transmits",
    focus_offsets_mm: Sequence[float] = FOCUS_OFFSETS_MM,
    render_fn: Callable[[SceneSpec, int | None], RenderResult] | None = None,
    require_convergence: bool = True,
) -> BacklitMatteSweepResult:
    if len(seeds) < 2 or not spp_levels:
        raise ValueError("convergence requires at least two seeds and one SPP level")
    focus_offsets = tuple(dict.fromkeys(float(offset) for offset in focus_offsets_mm))
    if NOMINAL_FOCUS_OFFSET_MM not in focus_offsets:
        # Every non-focus axis is evaluated at the nominal offset, so it has to
        # be rendered even when a caller sweeps somewhere else entirely.
        focus_offsets += (NOMINAL_FOCUS_OFFSET_MM,)
    directory = out_dir or RUN_ROOT / new_run_id("backlit-matte-sweep")
    directory.mkdir(parents=True, exist_ok=True)
    do_render = render if render_fn is None else render_fn
    stock = load_vision3_500t()
    bands = stock.bands()

    # --- ingest -------------------------------------------------------------
    available = list_source_frames(Path(frames_dir))
    if frame_indices:
        by_index = {source_frame_index(p): p for p in available}
        missing = [i for i in frame_indices if i not in by_index]
        if missing:
            raise ValueError(f"requested frames not present in {frames_dir}: {missing}")
        selected_paths = [by_index[i] for i in frame_indices]
        scans: list[FrameScan] = []
        selection_rule = "explicit --frame list"
    else:
        scans = scan_source_frames(available, stride=scan_stride, polarity=polarity)
        selected_paths = [scan.path for scan in select_review_frames(scans, review_frames)]
        selection_rule = (
            f"declared coverage rule over every {scan_stride}th frame at "
            f"{SCAN_WIDTH}x{SCAN_HEIGHT}"
        )
    # Ordered by open fraction, closed to open, because that is the column order
    # every sweep sheet inherits: reading across a row should walk the subject
    # from one polarity extreme to the other.
    mattes: list[MatteFrame] = sorted(
        (
            ingest_matte_frame(path, width=width, height=height, polarity=polarity)
            for path in selected_paths
        ),
        key=lambda matte: matte.mean_transmission,
    )
    matte_paths: dict[int, Path] = {}
    matte_panels: list[tuple[str, Path]] = []
    for matte in mattes:
        matte_paths[matte.index] = write_matte_opacity(
            matte, directory / f"matte_{matte.index:05d}.exr"
        )
        preview = _write_png(
            np.repeat(matte.transmission[..., None], 3, axis=-1),
            directory / f"matte_{matte.index:05d}.png",
        )
        matte_panels.append((f"frame {matte.index} ({matte.mean_transmission:.3f})", preview))
    # The reference frame carries the convergence measurement and the comparator
    # matching. It is the one with the most open aperture, so both are set where
    # the transmitted signal is strongest. It deliberately no longer carries the
    # metering: see the grey-card solve below.
    reference = max(mattes, key=lambda m: m.mean_transmission)
    # The paint on the opaque side of the holdout, and the only texture the
    # reflected pass reads. The mask means it is now seen *only* where the matte
    # is opaque: an aperture is a hole, and a hole has no paint to reflect. The
    # earlier emitter form painted this across the full frame including inside
    # the apertures, which double-counted the surround under the backlight.
    reflected_field = build_reflected_field(width, height)
    reflected_path = write_linear_rgb_exr(reflected_field, directory / "00_reflected_field.exr")
    _write_png(reflected_field / REFLECTED_FIELD_LEVEL, directory / "00_reflected_field.png")
    # The grey card the shutter is metered off: fully opaque, uniform 18%, under
    # the same front lights and the same lens. Written as textures rather than
    # special-cased in ``_scene`` so the metering render goes through exactly the
    # path every other reflected plate does.
    card_opacity_path = write_linear_rgb_exr(
        np.ones((height, width, 3)), directory / "00_meter_card_opacity.exr"
    )
    card_paint_path = write_linear_rgb_exr(
        np.full((height, width, 3), METER_CARD_ALBEDO), directory / "00_meter_card.exr"
    )

    # --- renders ------------------------------------------------------------
    def meter_spec(spp: int, seed: int) -> SceneSpec:
        return _scene(
            card_opacity_path,
            card_paint_path,
            bands,
            name="backlit_matte_meter_card",
            width=width,
            height=height,
            spp=spp,
            focus_offset_mm=0.0,
            ghost=False,
            emissive=False,
            seed=seed,
        )

    def spec_for(
        matte: MatteFrame,
        role: str,
        spp: int,
        seed: int,
        focus_offset_mm: float = NOMINAL_FOCUS_OFFSET_MM,
    ) -> SceneSpec:
        reflected = role.startswith("reflected")
        defocused = role in DEFOCUSED_ROLES
        suffix = f"_focus{focus_offset_mm:g}mm" if defocused else ""
        return _scene(
            matte_paths[matte.index],
            reflected_path,
            bands,
            name=f"backlit_matte_{matte.index:05d}_{role}{suffix}",
            width=width,
            height=height,
            spp=spp,
            focus_offset_mm=focus_offset_mm if defocused else 0.0,
            ghost=role.endswith("ghost"),
            emissive=not reflected,
            seed=seed,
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

    support = reference.transmission > 0.5
    convergence: list[dict[str, float]] = []
    selected_spp: int | None = None
    for spp in spp_levels:
        plates = [
            sum(
                (
                    render_level(
                        spec_for(reference, role, int(spp), int(seed)),
                        int(spp),
                        int(seed),
                        role,
                    )
                    for role in LIGHT_ROLES
                ),
                start=np.zeros((height, width, 3)),
            )
            for seed in seeds
        ]
        row = {"spp": float(spp), **_convergence_row(plates, support)}
        convergence.append(row)
        if selected_spp is None and row["passed"]:
            selected_spp = int(spp)
    if selected_spp is None:
        selected_spp = int(max(spp_levels))
        if require_convergence:
            raise AssertionError("no SPP level met the declared convergence thresholds")

    # One declared seed for every final plate: the convergence table above is
    # what licenses a single seed, and re-averaging would make per-frame noise
    # depend on how many seeds happened to be passed in.
    production_seed = int(seeds[0])
    plates: dict[int, dict[str, np.ndarray]] = {}
    # The defocused pass is the one thing that genuinely varies with the focus
    # axis, so it is rendered once per offset and the sharp passes are shared.
    # Keyed on the offset rather than folded into the role name so the sharp/soft
    # split stays visible at the point where the exposure is accumulated.
    defocused_plates: dict[int, dict[float, np.ndarray]] = {}
    for matte in mattes:
        plates[matte.index] = {
            role: render_level(
                spec_for(matte, role, selected_spp, production_seed),
                selected_spp,
                production_seed,
                role,
            )
            for role in SHARP_ROLES
        }
        defocused_plates[matte.index] = {
            offset: sum(
                (
                    render_level(
                        spec_for(matte, role, selected_spp, production_seed, offset),
                        selected_spp,
                        production_seed,
                        f"{role}_focus{offset:g}mm",
                    )
                    for role in DEFOCUSED_ROLES
                ),
                start=np.zeros((height, width, 3)),
            )
            for offset in focus_offsets
        }

    # --- one exposure solve, used everywhere --------------------------------
    # Metered off an 18% grey card under the same front lights, not off the
    # artwork. Metering the holdout paint instead would drive *black* to profile
    # neutral by construction, which makes the dark surround print as midgrey and
    # leaves REFLECTED_FIELD_LEVEL with no effect at all -- the meter would simply
    # cancel whatever albedo it was given. This is what `ordinary_rostrum` already
    # does with the chart's `neutral_18` patch, and what an operator does at the
    # stand: meter the card, set the shutter, and let every other surface fall
    # where its own albedo puts it. The 2.5% paint then sits 2.85 stops below the
    # card, which is where a dark surround belongs.
    #
    # It is also matte-independent, which the mask arrangement now requires. The
    # reference frame is chosen for the *most open* aperture so the transmitted
    # signal is strongest, and that is precisely the frame whose reflected plate
    # is almost entirely holes; metering it would read partial-coverage edge
    # texels rather than paint.
    meter_plate = render_level(
        meter_spec(selected_spp, production_seed), selected_spp, production_seed, "meter_card"
    )
    # The central region only: the furnace is uniform, but the plate's own edge
    # and the lens's falloff are not what a spot meter reads off a card.
    inset_y, inset_x = int(height * 0.25), int(width * 0.25)
    card = meter_plate[inset_y : height - inset_y, inset_x : width - inset_x]
    measured_layers = np.mean(card.reshape(-1, 3), axis=0)
    neutral = invert_profile_midscale_neutral(stock)
    target_layers = 10.0**neutral.layer_log_exposure
    reflected_scale = float(
        np.exp(np.mean(np.log(target_layers) - np.log(np.maximum(measured_layers, 1e-30))))
    )
    light_scale = reflected_scale * LIGHT_TO_REFLECTED_SCALE

    # --- physical sweeps ----------------------------------------------------
    # Independent 1-D axes through one nominal, never a factorial.
    #
    # `exposure` scales the transmitted passes only. The reflected field is what
    # the single metering solve fixed, so moving both would turn the axis into a
    # global brightness knob rather than a "how hot is the light box" knob.
    #
    # `base` scales the reflected term instead, and for this subject it is the
    # axis that sets *black*. It exists because the first real run measured a
    # fully-closed frame printing at 0.0900 mean / 0.2566 peak linear: on a chart
    # the base field is an unremarkable dark surround, but here black is half the
    # composition. The reflected pass is linear in its texel values, so scaling
    # the rendered plate by k is exactly the render of a field at k times the
    # level and vignette — no re-render is needed, and k=0 is included to show
    # why the level is nonzero in the first place.
    #
    # `focus` moves the film plane for the defocused pass only, and `defocus`
    # scales how much of that pass is added. Together they separate "how wide is
    # the soft component" from "how much of the shoulder is defocus rather than
    # halation" — the two readings that the single inherited 4.0 mm conflated.
    physical_cases: list[PhysicalCase] = [
        PhysicalCase(f"exposure_{scale:g}x", exposure_scale=scale) for scale in EXPOSURE_SCALES
    ]
    physical_cases += [
        PhysicalCase(f"halation_{scale:g}x", halation_scale=scale)
        for scale in HALATION_SCALES
        if scale != NOMINAL_HALATION_SCALE
    ]
    physical_cases += [
        PhysicalCase(f"base_{scale:g}x", base_scale=scale)
        for scale in BASE_SCALES
        if scale != NOMINAL_BASE_SCALE
    ]
    physical_cases += [
        PhysicalCase(f"focus_{offset:g}mm", focus_offset_mm=offset)
        for offset in focus_offsets
        if offset != NOMINAL_FOCUS_OFFSET_MM
    ]
    physical_cases += [
        PhysicalCase(f"defocus_{weight:g}x", defocus_weight=weight)
        for weight in DEFOCUS_WEIGHTS
        if weight != NOMINAL_DEFOCUS_WEIGHT
    ]
    physical_metrics: dict[str, dict[str, Any]] = {}
    endpoint_prints: dict[tuple[str, str, int], np.ndarray] = {}
    for case in physical_cases:
        label = case.label
        case_metrics: dict[str, Any] = {**case.settings(), "frames": {}}
        for matte in mattes:
            role_plates = plates[matte.index]
            reflected = role_plates["reflected_direct"] + role_plates["reflected_ghost"]
            focused = role_plates["light_direct"] + role_plates["light_ghost"]
            defocused = defocused_plates[matte.index][case.focus_offset_mm]
            exposure = (
                reflected_scale * case.base_scale * reflected
                + light_scale
                * case.exposure_scale
                * (focused + case.defocus_weight * defocused)
            )
            frame_row: dict[str, Any] = {
                "accumulated_exposure_mean": float(np.mean(exposure)),
                "endpoints": {},
            }
            for endpoint, endpoint_name in ENDPOINTS.items():
                rgb = _print_rgb(
                    exposure,
                    halation=_halation_spec(case.halation_scale),
                    endpoint=endpoint_name,
                )
                endpoint_prints[(label, endpoint, matte.index)] = rgb
                frame_row["endpoints"][endpoint] = {
                    "max_linear": float(np.max(rgb)),
                    "mean_linear": float(np.mean(rgb)),
                    "pixels_above_linear_unity": int(
                        np.count_nonzero(np.max(rgb, axis=-1) > 1.0)
                    ),
                }
            case_metrics["frames"][str(matte.index)] = frame_row
        physical_metrics[label] = case_metrics

    # One fixed preview scale per endpoint across the entire sweep, derived from
    # the nominal case alone. Deriving it from the whole sweep would let the 4x
    # exposure case decide how the 0.25x case is displayed.
    nominal_label = f"exposure_{NOMINAL_EXPOSURE_SCALE:g}x"
    endpoint_scales = {
        endpoint: float(
            np.percentile(
                np.maximum(
                    np.concatenate(
                        [
                            endpoint_prints[(nominal_label, endpoint, matte.index)].reshape(
                                -1, 3
                            )
                            for matte in mattes
                        ]
                    ),
                    0.0,
                ),
                99.5,
            )
        )
        for endpoint in ENDPOINTS
    }
    physical_pngs = {
        key: _write_png(
            _normalize_preview(rgb, endpoint_scales[key[1]]),
            directory / f"physical_{key[1]}_{key[0]}_{key[2]:05d}.png",
        )
        for key, rgb in endpoint_prints.items()
    }
    clipped_pixels = {
        endpoint: int(
            sum(
                row["endpoints"][endpoint]["pixels_above_linear_unity"]
                for case in physical_metrics.values()
                for row in case["frames"].values()
            )
        )
        for endpoint in ENDPOINTS
    }

    # --- comparator arm, p16-01 boundary verbatim ---------------------------
    # Eevee's source is an emissive render buffer, not a print scan: neutralise
    # the three film-response channels on the reference frame's aperture white,
    # keep their spatial transport, and put the transmitted pass on black.
    #
    # There is no Gaussian control arm. p16-01 carried one to show that Eevee's
    # pyramid differs from a single blur of matched width and energy; that point is
    # already made and reviewed, and the question here is only how the physical
    # chain differs from the post-process everyone actually ships. Eevee's kernel
    # width is still measured and recorded, because it is what makes the radius
    # and intensity sweeps below readable.
    aperture_white = np.percentile(
        np.maximum(plates[reference.index]["light_direct"][support], 0.0), 99.0, axis=0
    )
    bloom_settings = BloomSettings()
    artistic_sources = {
        matte.index: plates[matte.index]["light_direct"]
        / np.maximum(aperture_white, 1e-12)
        * HDR_SCALE
        for matte in mattes
    }
    nominal_base = artistic_sources[reference.index]
    nominal_eevee = eevee_bloom(nominal_base, bloom_settings)
    extracted = _spatial_bloom_metrics(
        bright_pass(nominal_base, bloom_settings.threshold, bloom_settings.knee)
    )
    eevee_reference = _spatial_bloom_metrics(nominal_eevee.bloom)
    kernel_sigma = eevee_impulse_sigma(height, width, bloom_settings)
    p16_image_space_sigma = float(
        np.sqrt(
            max(
                (
                    float(eevee_reference["radial_second_moment_px2"])
                    - float(extracted["radial_second_moment_px2"])
                )
                / 2.0,
                0.25,
            )
        )
    )

    def artistic_result(base: np.ndarray, settings: BloomSettings) -> BloomResult:
        display_base = _filmic_display_proxy(base)
        hdr = eevee_bloom(base, settings)
        composite = _filmic_display_proxy(hdr.composite)
        return BloomResult(
            bloom=np.maximum(composite - display_base, 0.0),
            composite=composite,
            iterations=hdr.iterations,
            sample_scale=hdr.sample_scale,
        )

    artistic_scale = float(
        np.percentile(np.maximum(_filmic_display_proxy(nominal_base), 0.0), 99.5)
    )
    comparator_metrics: dict[str, Any] = {}
    comparator_panels: list[tuple[str, Path]] = []
    threshold_fractions: list[float] = []
    for matte in mattes:
        base = artistic_sources[matte.index]
        result = artistic_result(base, bloom_settings)
        matte_support = matte.transmission > 0.5
        fraction = float(np.mean(np.max(base, axis=-1) > bloom_settings.threshold))
        threshold_fractions.append(fraction)
        comparator_metrics[str(matte.index)] = {
            "hdr_max_rgb": float(np.max(base)),
            "hdr_fraction_above_threshold": fraction,
            "eevee_bloom": _spatial_bloom_metrics(result.bloom, matte_support),
        }
        comparator_panels.append(
            (
                f"frame {matte.index} | eevee",
                _write_png(
                    _normalize_preview(result.composite, artistic_scale),
                    directory / f"comparator_eevee_{matte.index:05d}.png",
                ),
            )
        )
        write_exr(
            SpectralImage(base.astype(np.float32), ("R", "G", "B")),
            directory / f"comparator_source_{matte.index:05d}.exr",
        )

    # --- Eevee parameter sweeps ---------------------------------------------
    eevee_cases: list[tuple[str, BloomSettings]] = [
        (f"threshold_{value:g}", BloomSettings(threshold=value)) for value in EEVEE_THRESHOLDS
    ]
    eevee_cases += [
        (f"knee_{value:g}", BloomSettings(knee=value))
        for value in EEVEE_KNEES
        if value != BloomSettings().knee
    ]
    eevee_cases += [
        (f"intensity_{value:g}", BloomSettings(intensity=value))
        for value in EEVEE_INTENSITIES
        if value != BloomSettings().intensity
    ]
    eevee_sweep: dict[str, Any] = {}
    eevee_panels: list[tuple[str, Path]] = []
    for label, settings in eevee_cases:
        result = artistic_result(nominal_base, settings)
        eevee_sweep[label] = {
            "settings": settings.__dict__,
            "bloom": _spatial_bloom_metrics(result.bloom, support),
        }
        eevee_panels.append(
            (
                label,
                _write_png(
                    _normalize_preview(result.composite, artistic_scale),
                    directory / f"eevee_sweep_{label}.png",
                ),
            )
        )

    # --- sheets -------------------------------------------------------------
    review = [
        "does large-area backlight read as photographed light or as flat glow",
        "where the H-D shoulder sits on a white-dominant frame",
        "whether halation over a big white field reads as film or as a defect",
        "how the physical arm differs from Eevee at matched bloom energy",
        "which exposure, halation and bloom tuple to freeze for the clip",
        "how much of the shoulder should be defocus rather than halation: compare "
        "the focus and defocus sheets against halation at matched apparent width",
    ]
    sheets: dict[str, str] = {}
    for endpoint in ENDPOINTS:
        for axis in ("exposure", "halation", "base", "focus", "defocus"):
            # Matched with the trailing underscore so "focus" cannot also claim
            # the "defocus_" labels; the two axes are deliberately separate.
            labels = [
                case.label for case in physical_cases if case.label.startswith(f"{axis}_")
            ]
            panels = [
                (
                    f"{label} | frame {matte.index}",
                    physical_pngs[(label, endpoint, matte.index)],
                )
                for label in labels
                for matte in mattes
            ]
            if not panels:
                continue
            path = directory / f"sweep_{axis}_{endpoint}.svg"
            # One row per sweep point, one column per frame: the panels are
            # emitted label-major above, so this puts the same frame in the same
            # column and makes reading down a column a read of the axis alone.
            _contact_sheet(path, panels, review, columns=len(mattes))
            sheets[f"{axis}_{endpoint}"] = str(path)
    comparator_sheet = directory / "comparator_nominal.svg"
    _contact_sheet(comparator_sheet, comparator_panels, review)
    sheets["comparator"] = str(comparator_sheet)
    eevee_sheet = directory / "eevee_sweep.svg"
    _contact_sheet(eevee_sheet, eevee_panels, review)
    sheets["eevee_sweep"] = str(eevee_sheet)
    index = directory / "index.svg"
    _contact_sheet(index, matte_panels + comparator_panels, review)

    # --- checks -------------------------------------------------------------
    # The defocused pass exists once per focus offset, so it is reported at the
    # nominal offset as a single combined entry rather than split by ghost path:
    # the split is a property of the offset sweep, not of the role inventory.
    role_energy = {
        role: float(sum(np.sum(plates[matte.index][role]) for matte in mattes))
        for role in SHARP_ROLES
    }
    role_energy["defocused_at_nominal_focus"] = float(
        sum(np.sum(defocused_plates[matte.index][NOMINAL_FOCUS_OFFSET_MM]) for matte in mattes)
    )
    transmitted_keys = ("light_direct", "light_ghost", "defocused_at_nominal_focus")
    transmitted_energy = sum(role_energy[role] for role in transmitted_keys)
    reference_light = plates[reference.index]["light_direct"]
    edge_illumination = min(
        float(np.min(np.sum(reference_light[(0, -1), :], axis=-1))),
        float(np.min(np.sum(reference_light[:, (0, -1)], axis=-1))),
    )
    # The reflected field spans linear 0.017036..0.025000. Routed through an
    # 8-bit sRGB PNG that is ten code values, one step being 11.7% of the field's
    # own contrast, and those ten levels print as ring contours on a dark frame.
    # This asserts the texture the renderer actually reads still carries the
    # analytic field, so the regression cannot come back silently.
    field_roundtrip = np.stack(
        [read_exr(reflected_path).channel(c) for c in ("R", "G", "B")], axis=-1
    )
    field_contrast = float(np.max(reflected_field) - np.min(reflected_field))
    field_error = float(np.max(np.abs(field_roundtrip - reflected_field)))

    checks = {
        "matte_hashes_are_unique_per_frame": len({m.sha256 for m in mattes}) == len(mattes),
        "reflected_field_texture_is_not_quantised": field_error < 1e-6 * field_contrast,
        "matte_resample_conserves_transmission": all(
            abs(matte.mean_transmission - matte.source_mean_coverage)
            <= 1e-9 + 1e-6 * matte.source_mean_coverage
            for matte in mattes
        ),
        "every_plate_uses_the_compound_lens": all(
            spec_for(reference, role, selected_spp, production_seed).sensor.type
            == "compound_lens"
            for role in ROLES
        ),
        "matte_reaches_every_frame_edge": edge_illumination > 0.0,
        "camera_neutral_scalar_is_log_layer_least_squares": abs(
            float(
                np.mean(
                    np.log(np.maximum(measured_layers * reflected_scale, 1e-30))
                    - np.log(target_layers)
                )
            )
        )
        < 5e-7,
        "one_preview_scale_per_endpoint": len(endpoint_scales) == len(ENDPOINTS),
        # A property of the review *set*, not of any one frame. The first real
        # run showed why: this source contains a 99.5%-open flash frame and a
        # fully closed one, so per-frame fractions of exactly 1.0 and exactly
        # 0.0 are legitimate content rather than a mis-set threshold. What must
        # hold is that the threshold discriminates — it still fails if the
        # threshold is so low that every frame saturates, so high that none
        # crosses, or if the review set does not span any range.
        "bloom_threshold_discriminates_across_frames": bool(
            any(0.0 < value < 1.0 for value in threshold_fractions)
            and max(threshold_fractions) - min(threshold_fractions) > 0.1
        ),
        "eevee_kernel_width_is_measured": kernel_sigma > 1.0,
        "transmitted_roles_carry_energy": transmitted_energy > 0.0,
        "convergence_thresholds_met": (
            any(bool(row["passed"]) for row in convergence) or not require_convergence
        ),
        "all_outputs_are_finite": bool(
            all(np.all(np.isfinite(rgb)) for rgb in endpoint_prints.values())
        ),
    }

    payload = {
        "benchmark": "phase22_backlit_matte_sweep_v1",
        "checks": checks,
        "source": {
            "frames_dir": str(frames_dir),
            "available_frames": len(available),
            "selection_rule": selection_rule,
            "scan_stride": scan_stride,
            "polarity": polarity,
            "review_frames": [frame_statistics(matte) for matte in mattes],
            "reference_frame_index": reference.index,
            "credit_chain": CREDIT_CHAIN,
            "rights_status": RIGHTS_STATUS,
        },
        "diagnostics": {
            "width": width,
            "height": height,
            "spp_levels": [int(value) for value in spp_levels],
            "seeds": [int(value) for value in seeds],
            "selected_spp": selected_spp,
            "production_seed": production_seed,
            "convergence": convergence,
            "object_field_half_extents_m": list(object_field_half_extents(width, height)),
            "field_margin": FIELD_MARGIN,
            "focus_offsets_mm": list(focus_offsets),
            "defocus_weights": list(DEFOCUS_WEIGHTS),
            "ghost_path": list(GHOST_PATH),
            "exposure_scales": {"reflected": reflected_scale, "transmitted": light_scale},
            "metering": {
                "method": (
                    "single shutter scalar, log-layer least squares to p14 profile neutral, "
                    f"metered off a {METER_CARD_ALBEDO:g} grey card under the front lights"
                ),
                "meter_card_albedo": METER_CARD_ALBEDO,
                "holdout_paint_albedo": REFLECTED_FIELD_LEVEL,
                "paint_stops_under_card": float(
                    np.log2(METER_CARD_ALBEDO / REFLECTED_FIELD_LEVEL)
                ),
                "measured_card_layers": measured_layers.tolist(),
                "target_layer_exposure": target_layers.tolist(),
                "lamp_temperature_k": LAMP_TEMPERATURE_K,
            },
            "role_energy": role_energy,
            "role_energy_fraction_of_transmitted": {
                role: role_energy[role] / max(transmitted_energy, 1e-30)
                for role in transmitted_keys
            },
            "physical_sweep": physical_metrics,
            "endpoint_preview_scales": endpoint_scales,
            "endpoint_pixels_above_linear_unity": clipped_pixels,
            "comparator": {
                "boundary": (
                    "neutralised sharp transmitted-light plate on black; aperture white fixed "
                    "to 4.0 scene-linear before bloom; declared Filmic-like display proxy after"
                ),
                "legacy_eevee_source_commit": "1449ae042ef",
                "nominal_settings": bloom_settings.__dict__,
                "iterations": nominal_eevee.iterations,
                "sample_scale": nominal_eevee.sample_scale,
                "kernel_sigma_px": kernel_sigma,
                "kernel_sigma_method": (
                    "Eevee impulse response at this resolution; the p16-01 image-space "
                    "second-moment difference degenerates on large-area and "
                    "polarity-inverted sources and is recorded only for comparison"
                ),
                "kernel_sigma_px_p16_image_space": p16_image_space_sigma,
                "gaussian_control_arm": "omitted; see the module docstring",
                "artistic_preview_scale": artistic_scale,
                "per_frame": comparator_metrics,
                "eevee_sweep": eevee_sweep,
            },
            "render_passes": render_seconds,
            "render_seconds_total": float(sum(render_wall_seconds)),
            "render_seconds_max": float(max(render_wall_seconds)),
            "contact_sheets": sheets,
        },
        "evidence_policy": (
            "demo-grade mechanism comparison; mechanical checks only, no numeric tolerance; "
            "the source animation is a matte input, never an oracle"
        ),
        "human_review": review,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        raise AssertionError(
            f"backlit-matte-sweep checks failed: {[k for k, v in checks.items() if not v]}"
        )
    return BacklitMatteSweepResult(directory, index, metrics, checks)
