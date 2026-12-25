"""The blocked development path must give the same bits as the whole-frame stages."""

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.film import (
    GrainSpec,
    HalationSpec,
    NegativePipeline,
    PrintPipeline,
    develop_to_display,
    fit_k75p_neutral_proxy_500t_2383,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.film.negative import GrainMode
from celcam.optics.film_format import film_format


@pytest.mark.parametrize("width", [64, 97, 1024])
@pytest.mark.parametrize("print_mtf", ["none", "kodak_2383_datasheet"])
@pytest.mark.parametrize("grain_mode", [GrainMode.exact, GrainMode.off])
def test_blocks_match_whole_frame_bit_for_bit(width, print_mtf, grain_mode):
    configure()
    fmt = film_format("academy_35")
    height = fmt.height_px(width) if width < 1024 else 37
    stock, print_stock = load_vision3_500t(), load_kodak_2383()
    rng = np.random.default_rng(3)
    # Deep toe to far past the shoulder, plus exact zeros and one very hot pixel.
    exposure = 10.0 ** rng.uniform(-6.0, 3.0, (height, width, 3))
    exposure[0, :5] = 0.0
    exposure[height // 2, width // 2] = 1e6
    negative = NegativePipeline(
        stock,
        fmt,
        halation=HalationSpec(),
        grain=GrainSpec(structure="dye_cloud"),
        seed=11,
        crop="exact" if width < 1024 else "inscribe",
        grain_mode=grain_mode,
    )
    light = fit_k75p_neutral_proxy_500t_2383(stock, print_stock).light
    printer = PrintPipeline(print_stock, light, print_mtf=print_mtf)

    whole = printer.process(
        negative.process_exposure(exposure), pitch_um=negative.pitch_um(exposure)
    )
    expected = scan_spectral_density(
        whole.spectral_density,
        whole.wavelengths_nm,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
    ).linear_srgb
    timings: dict[str, float] = {}
    actual = develop_to_display(exposure, negative, printer, timings=timings)

    np.testing.assert_array_equal(actual, expected)
    assert set(timings) == {"negative_without_grain", "grain", "print", "scan"}
