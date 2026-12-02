"""Film-plane extents and sampling pitch, derived from a declared format.

``CompoundLensSensor`` takes a film *diagonal* and gets its width and height
from the rendered aspect ratio (``celcam.optics.sensor``). Everything downstream
that needs to know how big a pixel is in micrometres -- ``HalationSpec``'s
scatter and halation radii, ``GrainSpec``'s particle count per pixel -- has to
agree with that same derivation, or the film chain models a different format
from the one the camera shot.

It did not agree. Every benchmark hardcoded ``pixel_size_um=10.0``, which for
the p22 clip's 20 mm diagonal at 512x384 is 3.1x finer than the geometry gives,
making halation 3.1x too wide in film micrometres and grain 3.1x too strong.
See ``docs/CONVENTIONS.md``.

Since p23-04 these take a :class:`~celcam.optics.film_format.FilmFormat`, not a
number: no module outside ``film_format`` may state a film size.
"""

from __future__ import annotations

from celcam.optics.film_format import CropPolicy, FilmFormat


def film_extents_mm(
    film_format: FilmFormat, width: int, height: int, crop: CropPolicy = "exact"
) -> tuple[float, float]:
    """Film width and height in mm covered by a ``width x height`` render."""
    if not isinstance(film_format, FilmFormat):
        raise TypeError("film_extents_mm needs a declared FilmFormat, not a number")
    return film_format.extents_mm(width, height, crop)


def film_pixel_pitch_um(
    film_format: FilmFormat, width: int, height: int, crop: CropPolicy = "exact"
) -> float:
    """Micrometres of film per rendered pixel, for ``NegativePipeline``."""
    if not isinstance(film_format, FilmFormat):
        raise TypeError("film_pixel_pitch_um needs a declared FilmFormat, not a number")
    return film_format.pitch_um(width, height, crop)
