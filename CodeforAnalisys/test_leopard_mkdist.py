"""Tests of the LEOPARD distribution files (leopard/mkdist.py): 3-D normalization and the
second-moment convention theta^2 = (2 - 3/kappa) k_B T / m, the one the PSC loader uses."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "leopard"))
import mkdist  # noqa: E402


@pytest.mark.parametrize("kappa, vmax, npar, nperp", [
    (None, 20.0, 255, 128),
    (5.0, 20.0, 255, 128),
    (3.0, 30.0, 301, 151),
])
def test_normalization_and_betas(kappa, vmax, npar, nperp):
    _, _, _, (n, bpar, bperp) = mkdist.grid(5.0, 10.0, kappa, vmax, npar, nperp)
    assert n == pytest.approx(1.0, abs=2e-3)
    assert bpar == pytest.approx(5.0, rel=3e-3)
    assert bperp == pytest.approx(10.0, rel=5e-3)


def test_file_format(tmp_path):
    path = tmp_path / "d.dat"
    mkdist.write(str(path), 5.0, 10.0, 5.0, 10.0, 11, 6)
    rows = path.read_text().split("\n")
    assert len([r for r in rows if r]) == 11 * 6
    assert len(rows[0].split()) == 3
