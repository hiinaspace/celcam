"""The single-frame shot spec: what a rostrum operator would write on the exposure sheet.

A shot declares *everything that is a physical choice* and nothing that is a
rendering knob. The film format has no default (a film size is a declaration;
see :mod:`celcam.optics.film_format`). The stock is declared as the stand-in it
is. Lights, platen, cel gauge, lens f-stop and focus are named. Render width,
samples per pixel and variant are run arguments, not part of the shot.

The TOML layout (paths are relative to the spec file's directory)::

    [shot]
    name = "night_street"
    asset_root = "../assets/shots/night_street"
    seed = 7

    [film]
    format = "standard_16"        # required; --format overrides
    grain = true
    halation = true
    grain_structure = "dye_cloud"        # default; "white" for the legacy independent field
    print_mtf = "kodak_2383_datasheet"   # default; "none" for no print-stock MTF

    [stock]
    id = "kodak_vision3_500t"
    stand_in_for = "period EI 100T tungsten negative"

    [lens]
    f_number = 5.6                # stop diameter = EFL / N (paraxial)
    focus_layer = "scooter"       # the cel level the operator focuses on
    focus_offset_mm = 0.0

    [stand]
    field_width_mm = 304.8        # a 12-field cel
    [stand.lamps]                 # two top lights, left and right
    temperature_k = 3200.0
    [stand.platen]                # optional glass platen over the stack
    ior = 1.52

    [[layers]]                    # bottom to top; the first is the background
    kind = "background"
    name = "background"
    image = "background.png"

    [[layers]]
    kind = "cel"
    name = "scooter"
    ink = "scooter_ink.png"
    paint_id = "scooter_paint.png"
    gauge_mm = 0.125
    palette = { "1" = "#c8302c", "2" = "#7a1e2e" }

    [[t_passes]]                  # optional second exposures
    name = "headlight"
    mask = "t_headlight.png"
    gel = { srgb = "#ffe9b0" }
    exposure_ratio = 24.0
    defocus_mm = 0.5
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from celcam.optics.front_filter import FrontFilterDecl

STAND_IN_LABEL_FMT = "{id} - stand-in for {stand_in_for}"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FilmDecl(_Base):
    # No default: a film size is a declaration. --format on the CLI replaces it.
    format: str
    grain: bool = True
    halation: bool = True
    # R7 (2026-10-20): the shot defaults are the owner's pick after packet v2. The film
    # library's own defaults (GrainSpec white, PrintPipeline none) are untouched.
    # Grain is always the common-random-number draw (NegativePipeline seeds it).
    grain_structure: Literal["white", "dye_cloud"] = "dye_cloud"
    print_mtf: Literal["none", "kodak_2383_datasheet"] = "kodak_2383_datasheet"


class StockDecl(_Base):
    id: Literal["kodak_vision3_500t"]
    # Required: the project has no period EI 100T tungsten negative profile, and
    # an output that says "VISION3 500T" without this phrase would overclaim.
    stand_in_for: str = Field(min_length=3)

    @property
    def label(self) -> str:
        return STAND_IN_LABEL_FMT.format(id=self.id, stand_in_for=self.stand_in_for)


class LensDecl(_Base):
    file: Literal["dgauss.50mm"] = "dgauss.50mm"
    f_number: float = Field(gt=0.0)
    focus_layer: str
    focus_offset_mm: float = 0.0
    # Lens-front filters (fog, cross screen) on the lens for every exposure, scene side
    # first. Each is a physical element declared by construction; see
    # :mod:`celcam.optics.front_filter` and :mod:`celcam.shot.front`.
    front_filters: list[FrontFilterDecl] = []


class LampsDecl(_Base):
    """Two tungsten top lights, left and right (the ordinary rostrum path)."""

    temperature_k: float = Field(default=3200.0, gt=0.0)
    angle_deg: float = Field(default=35.0, gt=0.0, lt=89.0)
    height_m: float = Field(default=1.2, gt=0.0)
    half_extent_m: tuple[float, float] = (0.30, 0.20)


class PlatenDecl(_Base):
    """Glass platen pressing the stack. Modelled as a lossless thin dielectric sheet."""

    ior: float = Field(default=1.52, gt=1.0)
    thickness_mm: float = Field(default=6.0, gt=0.0)
    gap_mm: float = Field(default=0.2, ge=0.0)


class StandDecl(_Base):
    field_width_mm: float = Field(gt=0.0)
    lamps: LampsDecl = LampsDecl()
    platen: PlatenDecl | None = None
    paint_surface: Literal["lambertian", "smooth_coated"] = "lambertian"
    table_reflectance: float = Field(default=0.02, ge=0.0, le=1.0)
    exposure_bias_stops: float = 0.0
    paint_mm: float = Field(default=0.03, ge=0.0)


class BackgroundLayer(_Base):
    kind: Literal["background"]
    name: str
    image: str  # 8-bit sRGB RGB(A) PNG of the painting


class CelLayer(_Base):
    kind: Literal["cel"]
    name: str
    ink: str
    paint_id: str
    palette: dict[str, str]  # declared, not measured
    coverage: str = "binary"
    alpha: Literal["straight", "premultiplied"] = "straight"
    gauge_mm: float = Field(default=0.125, gt=0.0)
    # Multiplane: an air gap (mm) below this cel level, toward the camera. The level is
    # assumed painted to frame at its own height, so its sheet is scaled by distance.
    elevation_mm: float = Field(default=0.0, ge=0.0)


Layer = Annotated[BackgroundLayer | CelLayer, Field(discriminator="kind")]


class GelDecl(_Base):
    """A coloured transmission filter: an sRGB colour or a measured/declared spectrum."""

    srgb: str | None = None
    wavelengths_nm: list[float] | None = None
    transmission: list[float] | None = None

    @model_validator(mode="after")
    def _one_form(self) -> GelDecl:
        spectral = self.wavelengths_nm is not None or self.transmission is not None
        if (self.srgb is None) == (not spectral):
            raise ValueError("a gel is either {srgb} or {wavelengths_nm, transmission}")
        if spectral:
            w, t = self.wavelengths_nm, self.transmission
            if w is None or t is None or len(w) != len(t) or len(w) < 2:
                raise ValueError("gel spectrum needs matching wavelengths_nm and transmission")
            if list(w) != sorted(w):
                raise ValueError("gel wavelengths must be ascending")
            if any(v < 0.0 or v > 1.0 for v in t):
                raise ValueError("gel transmission must lie in [0, 1]")
        return self


class DiffusionDecl(_Base):
    """A milky diffusion sheet in front of the lens: a thin Beckmann rough dielectric."""

    alpha: float = Field(default=0.03, gt=0.0)
    ior: float = Field(default=1.5, gt=1.0)
    thickness_mm: float = Field(default=1.5, gt=0.0)
    distance_mm: float = Field(default=30.0, gt=0.0)  # in front of the lens front vertex
    # Frame-relative alternative to ``alpha`` (mutually exclusive): per-axis RMS radius
    # of the sheet's point spread on the film as a fraction of the gate width. Resolved
    # against the lens by :mod:`celcam.shot.tframe`.
    spread_frame: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _one_form(self) -> DiffusionDecl:
        if self.spread_frame is not None and self.alpha != 0.03:  # 0.03 = the unset default
            raise ValueError("a diffusion sheet declares alpha or spread_frame, not both")
        return self


class TPass(_Base):
    """A transmitted-light (T-hikari) second exposure.

    The first exposure leaves the glow area unexposed (painted black on the cel or
    background). For this pass the cels and background are removed and an inverse
    mask is lit from below through a gel. ``exposure_ratio`` is the film exposure of
    the *unmasked, unblurred* backlight relative to the metered 18% reflectance card
    of the main pass (mean over the three layers). ``defocus_mm`` moves the film
    from its in-focus position for this pass only (image-side offset).
    """

    name: str
    # White = open (glows), black = opaque. With coverage = "transmission" the byte / 255 is
    # the mask's linear transmission, e.g. an open mask averaged over a move during exposure.
    mask: str
    gel: GelDecl
    exposure_ratio: float = Field(gt=0.0)
    defocus_mm: float = 0.0
    # Frame-relative alternative to ``defocus_mm`` (mutually exclusive): the geometric
    # blur-circle diameter as a fraction of the gate width, so 16 mm and Academy frames
    # look alike. Resolved to a film offset by :mod:`celcam.shot.tframe`.
    defocus_frame: float | None = Field(default=None, ge=0.0)
    diffusion: DiffusionDecl | None = None
    # Added for this pass only, after the lens-level ones (e.g. a cross screen on for the
    # backlit exposures).
    front_filters: list[FrontFilterDecl] = []
    coverage: str = "binary"
    lamp_temperature_k: float = Field(default=3200.0, gt=0.0)

    @model_validator(mode="after")
    def _one_defocus_form(self) -> TPass:
        if self.defocus_frame is not None and self.defocus_mm != 0.0:  # 0.0 = the unset default
            raise ValueError("a T pass declares defocus_mm or defocus_frame, not both")
        return self


class ShotSpec(_Base):
    name: str
    seed: int = 0
    asset_root: str = "."
    # A film format may need its own raster: the artwork must frame the gate to
    # within half a film pixel, and two formats' aspects differ by ~0.1%, which is
    # more than that at 2048 px. Maps format name -> asset root (relative to the spec).
    asset_root_by_format: dict[str, str] = {}
    film: FilmDecl
    stock: StockDecl
    lens: LensDecl
    stand: StandDecl
    layers: list[Layer] = Field(min_length=1)
    t_passes: list[TPass] = []
    description: str = ""

    @model_validator(mode="after")
    def _check(self) -> ShotSpec:
        if self.layers[0].kind != "background":
            raise ValueError("the first layer must be the background painting")
        if any(layer.kind == "background" for layer in self.layers[1:]):
            raise ValueError("exactly one background, first in the list")
        names = [layer.name for layer in self.layers] + [p.name for p in self.t_passes]
        if {"main", "sum"} & {p.name for p in self.t_passes}:
            raise ValueError("t_pass names 'main' and 'sum' are reserved for the output plates")
        if len(set(names)) != len(names):
            raise ValueError("layer and pass names must be unique")
        if self.lens.focus_layer not in {layer.name for layer in self.layers}:
            raise ValueError(f"focus_layer {self.lens.focus_layer!r} is not a layer")
        return self

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True)

    def content_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:16]


class LoadedShot(_Base):
    spec: ShotSpec
    spec_path: str
    spec_file_sha256: str
    asset_dir: str

    def asset(self, relative: str) -> Path:
        return Path(self.asset_dir) / relative


def load_shot(path: str | Path, *, format_override: str | None = None) -> LoadedShot:
    """Load and validate a shot TOML. ``format_override`` replaces ``[film].format``."""
    path = Path(path).resolve()
    raw = path.read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))
    # Flatten [shot] into the top level.
    shot = data.pop("shot", {})
    data.update(shot)
    if format_override is not None:
        data.setdefault("film", {})["format"] = format_override
    spec = ShotSpec.model_validate(data)
    return LoadedShot(
        spec=spec,
        spec_path=str(path),
        spec_file_sha256=hashlib.sha256(raw).hexdigest(),
        asset_dir=str(
            (
                path.parent / spec.asset_root_by_format.get(spec.film.format, spec.asset_root)
            ).resolve()
        ),
    )


def with_hard_t_light(loaded: LoadedShot) -> LoadedShot:
    """The same shot with every T-light pass hard: no defocus, no diffusion sheet.

    The practical-effect A/B: masks, gels and exposure ratios are untouched, so the
    only change is how the glow is softened. The spec hash changes with it.
    """
    passes = [
        p.model_copy(update={"defocus_mm": 0.0, "defocus_frame": None, "diffusion": None})
        for p in loaded.spec.t_passes
    ]
    return loaded.model_copy(
        update={"spec": loaded.spec.model_copy(update={"t_passes": passes})}
    )
