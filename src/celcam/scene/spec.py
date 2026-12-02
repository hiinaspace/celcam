"""Typed scene specification.

Deliberately a *thin* layer. The typed part covers what the harness has to
reason about — resolution, sample count, seed, spectral band definitions,
camera placement — because those are what manifests record, what tolerances
depend on, and what a delegated agent is most likely to get subtly wrong.
Everything else (geometry, BSDFs, emitters) passes through as native Mitsuba
plugin dictionaries in :attr:`SceneSpec.objects`.

That split is intentional: wrapping Mitsuba's whole plugin surface in Pydantic
would be a second renderer API to maintain and would fight us the moment Phase 2
needs a custom sensor. Wrapping *nothing* would leave the manifest unable to
describe what was rendered. This wraps the boundary and no more.

A spec is content-hashable, so a manifest can reproduce a render exactly. Note
that ``objects`` may hold native Mitsuba values (fixtures build real
``ScalarTransform4f`` transforms), which are not JSON types; :func:`canonicalise`
reduces them to their content before hashing or writing a manifest.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from celcam.units import LAMBDA_MAX_NM, LAMBDA_MIN_NM

Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]


def canonicalise(value: Any) -> Any:
    """Recursively convert a spec value into a JSON-safe, content-bearing form.

    Needed because :attr:`SceneSpec.objects` holds *native Mitsuba plugin dicts*,
    and fixtures put real ``mi.ScalarTransform4f`` objects in them — which pydantic
    cannot serialise. Before this existed, :meth:`SceneSpec.content_hash` raised
    ``PydanticSerializationError`` for every fixture-built scene, so the property
    this class advertises held only for specs loaded from TOML.

    A transform is reduced to its 4x4 matrix rather than its ``repr``: the matrix
    is what actually determines the render, so two transforms built by different
    call chains to the same matrix hash equal, and any change to the geometry
    changes the hash.

    **The ``TypeError`` below is a feature, and the temptation is to "fix" it
    wrongly.** ``p1-03`` hit it with an in-memory ``mi.Bitmap`` (2026-08-12) and
    responded correctly: it wrote a real file and referenced it by path. Adding a
    ``repr`` fallback would have "fixed" the error while silently destroying hash
    stability, since a Mitsuba object's ``repr`` embeds an address — and a manifest
    could not reconstruct an in-memory bitmap's pixels from it anyway. If a native
    value has no reproducible content, the right answer is usually to make it
    reproducible (a path, a seed, a parameter) rather than to widen this function.
    """
    import numpy as np

    if isinstance(value, dict):
        return {k: canonicalise(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonicalise(v) for v in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    matrix = getattr(value, "matrix", None)
    if matrix is not None:
        return {"__transform4x4__": np.array(matrix).tolist()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    # Deliberately not repr(): an address-bearing repr would make the hash unstable
    # across runs and silently break the reproducibility check it feeds.
    raise TypeError(
        f"cannot canonicalise {type(value).__name__} for the manifest; add a case "
        "to celcam.scene.spec.canonicalise rather than letting the hash go missing"
    )


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BandSpec(_Base):
    """One spectral response band of the film.

    This is the mechanism Phase 4 uses for real emulsion spectral sensitivity
    curves: ``wavelengths``/``values`` is exactly the shape of published Kodak
    sensitivity data, resampled onto whatever grid the source provides.

    Note that Mitsuba's ``specfilm`` writes bands to EXR as anonymous ``ch0..chN``
    channels — band identity is *not* preserved by the renderer. ``celcam.imageio``
    restores the names on write, and the manifest records the full definitions.
    """

    name: str
    wavelengths: list[float] = Field(min_length=2)
    values: list[float] = Field(min_length=2)

    @model_validator(mode="after")
    def _check(self) -> BandSpec:
        if len(self.wavelengths) != len(self.values):
            raise ValueError(
                f"band {self.name!r}: {len(self.wavelengths)} wavelengths but "
                f"{len(self.values)} values"
            )
        if list(self.wavelengths) != sorted(self.wavelengths):
            raise ValueError(f"band {self.name!r}: wavelengths must be ascending")
        lo, hi = self.wavelengths[0], self.wavelengths[-1]
        if lo < LAMBDA_MIN_NM or hi > LAMBDA_MAX_NM:
            raise ValueError(
                f"band {self.name!r} spans {lo}-{hi} nm, outside the renderer's "
                f"{LAMBDA_MIN_NM}-{LAMBDA_MAX_NM} nm sampling range; energy outside "
                "that range is silently invisible, which would make this band lie."
            )
        return self

    @classmethod
    def triangular(cls, name: str, center_nm: float, half_width_nm: float) -> BandSpec:
        """A simple triangular band. Adequate for Phase 0/1 test targets only."""
        return cls(
            name=name,
            wavelengths=[center_nm - half_width_nm, center_nm, center_nm + half_width_nm],
            values=[0.0, 1.0, 0.0],
        )

    @classmethod
    def flat(cls, name: str, lo_nm: float, hi_nm: float) -> BandSpec:
        """A unit-height rectangular band — the analytic-fixture workhorse.

        Because Mitsuba's ``specfilm`` is unnormalised (see :attr:`area`), a flat
        band over a spectrally uniform scene reports exactly ``L * area``, which
        makes closed-form radiometric predictions trivial to state and check.
        """
        return cls(name=name, wavelengths=[lo_nm, hi_nm], values=[1.0, 1.0])

    @property
    def area(self) -> float:
        """``∫S(λ)dλ`` in nm, by trapezoid over the tabulated response.

        Load-bearing convention, established empirically in Phase 0 and recorded
        in ``docs/CONVENTIONS.md``: Mitsuba's ``specfilm`` does **not** normalise
        band responses. A band pixel holds ``∫L(λ)S(λ)dλ`` — an energy, in
        radiance·nm — not a weighted average radiance.

        That is the right convention for this project because it is the *spectral*
        half of the charter's exposure integral ``H_i`` — Phase 4 drops measured
        emulsion sensitivity curves straight into ``S(λ)``. It is **not** ``H_i``
        itself: that integrates film-plane *irradiance* over pupil solid angle and
        shutter time, and both of those integrals are absent here. See
        ``docs/CONVENTIONS.md``; pinning the absolute scale is a Phase 2
        prerequisite, since the lens supplies the pupil geometry.

        It also means a band value is *not* comparable to a scene radiance until
        divided by this area, and widening a band changes its value even under
        identical illumination.
        """
        import numpy as np

        return float(np.trapezoid(self.values, self.wavelengths))

    def mean_radiance(self, band_value: float) -> float:
        """Band value → mean spectral radiance.

        Exact when the scene's spectral radiance is constant across the band;
        otherwise this is the response-weighted mean, which is usually what you
        want but is worth stating out loud when a fixture depends on it.
        """
        return band_value / self.area


class FilmSpec(_Base):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    # No bands => an ordinary RGB hdrfilm. Bands => specfilm with those responses,
    # which is what "spectral internally" means in practice.
    bands: list[BandSpec] = Field(default_factory=list)
    # 'box' keeps a pixel's value an unweighted mean of its samples, which is what
    # analytic fixtures need to compare against a closed-form answer. Anything else
    # convolves the result and invalidates the comparison.
    rfilter: Literal["box", "tent", "gaussian"] = "box"

    @property
    def channel_names(self) -> list[str]:
        """Channel names in the order Mitsuba emits them: declaration order.

        Mitsuba's ``specfilm`` strips band names entirely, writing anonymous
        ``ch0..chN``, so this list is the *only* thing that reattaches identity to
        the data. Getting the order wrong would label the triangular band's data
        ``wide`` and corrupt every spectral comparison downstream while still
        looking plausible.

        Note the separate, easily-confused fact that bit this project once: the
        **EXR container** stores channels alphabetically, so an image read back
        from disk comes out permuted relative to a fresh render. That permutation
        keeps names attached to their own data, so it is harmless — provided
        comparisons align channels *by name* rather than by position, which
        :func:`celcam.metrics.compare_images` does. ``f21`` asserts both halves.
        """
        if not self.bands:
            return ["R", "G", "B"]
        return [b.name for b in self.bands]


class SensorSpec(_Base):
    type: Literal["perspective", "orthographic", "compound_lens"] = "perspective"
    fov: float = Field(default=45.0, gt=0, lt=180)
    origin: Vec3 = [0.0, 0.0, 4.0]
    target: Vec3 = [0.0, 0.0, 0.0]
    up: Vec3 = [0.0, 1.0, 0.0]
    lens_file: str | None = None
    glass_file: str | None = None
    # Required for compound_lens, with no default: derive it from a declared
    # FilmFormat (FilmFormat.sensor_diagonal_mm), never write a film size here.
    film_diagonal_mm: float | None = Field(default=None, gt=0.0)
    film_distance_mm: float | None = Field(default=None, gt=0.0)
    aperture_diameter_mm: float | None = Field(default=None, gt=0.0)
    aperture_blades: int = Field(default=0, ge=0)
    ghost_path: tuple[int, int] | None = None
    coated_surfaces: tuple[int, ...] = ()
    coating_film_index: float | None = Field(default=None, gt=1.0)
    coating_design_wavelength_nm: float = Field(default=550.0, gt=0.0)
    exposure_time: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _compound_lens_requires_file(self) -> SensorSpec:
        if self.type == "compound_lens" and not self.lens_file:
            raise ValueError("compound_lens sensor requires lens_file")
        if self.type == "compound_lens" and self.film_diagonal_mm is None:
            raise ValueError(
                "compound_lens sensor requires film_diagonal_mm from a declared FilmFormat"
            )
        if 0 < self.aperture_blades < 3:
            raise ValueError("aperture_blades must be zero (circular) or at least three")
        if self.ghost_path is not None and self.ghost_path[0] >= self.ghost_path[1]:
            raise ValueError("ghost_path must contain increasing surface indices")
        if self.coated_surfaces and self.coating_film_index is None:
            raise ValueError("coated_surfaces requires coating_film_index")
        return self


class SamplerSpec(_Base):
    type: Literal["independent", "stratified"] = "independent"
    sample_count: int = Field(default=16, gt=0)


class IntegratorSpec(_Base):
    type: Literal["path", "direct", "volpath"] = "path"
    max_depth: int = Field(default=8, ge=-1)
    # -1 means "no Russian roulette"; fixing it keeps low-spp renders unbiased in
    # the regime the analytic fixtures check.
    rr_depth: int = Field(default=1000, ge=1)
    # Area emitters used as lights can sit between the camera and the receiver.
    # Hiding their direct visibility keeps the camera on the receiver while
    # retaining their sampled transport contribution (Mitsuba's integrator
    # ``hide_emitters`` option).  It is explicit in the scene spec so the
    # manifest records this otherwise easy-to-miss render choice.
    hide_emitters: bool = False


class SceneSpec(_Base):
    """A complete, reproducible description of one render."""

    name: str
    description: str = ""
    film: FilmSpec
    sensor: SensorSpec = SensorSpec()
    sampler: SamplerSpec = SamplerSpec()
    integrator: IntegratorSpec = IntegratorSpec()
    seed: int = 0
    # Native Mitsuba plugin dicts, keyed by scene-graph id.
    objects: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_objects(self) -> SceneSpec:
        for key, obj in self.objects.items():
            if not isinstance(obj, dict) or "type" not in obj:
                raise ValueError(
                    f"object {key!r} must be a Mitsuba plugin dict with a 'type' key"
                )
        return self

    def manifest_dict(self) -> dict[str, Any]:
        """JSON-safe form of the spec, including native Mitsuba plugin values."""
        return canonicalise(self.model_dump(mode="python"))

    def content_hash(self) -> str:
        """Stable hash of the fully resolved spec, for the manifest.

        Two runs with the same spec hash and the same environment must produce
        bit-identical images; that is the property ``validate`` leans on.
        """
        payload = json.dumps(self.manifest_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @classmethod
    def from_toml(cls, path: str | Path) -> SceneSpec:
        with open(path, "rb") as fh:
            return cls.model_validate(tomllib.load(fh))
