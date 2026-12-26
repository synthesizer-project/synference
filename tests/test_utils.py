"""Tests for the utility functions."""

import numpy as np
import pytest

from synference.utils import transform_spectrum

GRIDS = {
    "linear": np.arange(0.6, 5.3, 5e-4),
    "constant_R": np.geomspace(0.6, 5.3, 13000),
}


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("line", [1.0, 2.0, 4.5])
def test_transform_spectrum_resolution(grid, line):
    """An unresolved line has FWHM = wavelength / R at every wavelength, on any grid."""
    wave, target_r = GRIDS[grid], 100.0
    flux = np.zeros_like(wave)
    flux[np.argmin(np.abs(wave - line))] = 1.0
    obs = np.arange(0.8, 5.1, 1e-3)

    _, out = transform_spectrum(
        theory_wave=wave,
        theory_flux=flux,
        z=0.0,
        observed_wave=obs,
        resolution_curve_wave=np.array([0.5, 5.5]),
        resolution_curve_r=np.array([target_r, target_r]),
    )

    mean = np.sum(obs * out) / np.sum(out)
    fwhm = 2.3548 * np.sqrt(np.sum((obs - mean) ** 2 * out) / np.sum(out))
    assert mean / fwhm == pytest.approx(target_r, rel=0.02)
