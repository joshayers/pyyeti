import math
import warnings
import cupy as cp
import numpy as np
import numpy.typing as npt
import pytest
from numba_cuda_mlir.numba_cuda.core.errors import NumbaPerformanceWarning
from pyyeti import srs, srs_gpu
from pyyeti.tests.test_srs import get_params


@pytest.mark.parametrize(
    ("func", "q", "dT", "wn"),
    [
        ("absacce", 10.0, 0.01, np.array([0.0, 1.0, 1.1, 2.0], "f8")),
        ("relacce", 10.0, 0.01, np.array([0.0, 1.0, 1.1, 2.0], "f8")),
        ("reldisp", 10.0, 0.01, np.array([0.0, 1.0, 1.1, 2.0], "f8")),
        ("pvelo", 10.0, 0.01, np.array([0.0, 1.0, 1.1, 2.0], "f8")),
        ("pacce", 10.0, 0.01, np.array([0.0, 1.0, 1.1, 2.0], "f8")),
        ("relvelo", 10.0, 0.01, np.array([0.0, 1.0, 1.1, 2.0], "f8")),
    ],
)
def test_coeffs(func: str, q: float, dT: float, wn: npt.NDArray):
    """Test the filter coefficient functions."""
    ab_coeff_gpu = cp.empty((wn.shape[0], 5), "f8")
    wn_cp = cp.asarray(wn, dtype="f4")
    coeffunc_gpu, coeffunc_cpu = {
        "absacce": (srs_gpu.absacce, srs.absacce),
        "relacce": (srs_gpu.relacce, srs.relacce),
        "reldisp": (srs_gpu.reldisp, srs.reldisp),
        "pvelo": (srs_gpu.pvelo, srs.pvelo),
        "pacce": (srs_gpu.pacce, srs.pacce),
        "relvelo": (srs_gpu.relvelo, srs.relvelo),
    }[func]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
        coeffunc_gpu.forall(wn_cp.shape[0])(q, dT, wn_cp, ab_coeff_gpu)
    for i in range(wn.shape[0]):
        b, a = coeffunc_cpu(q, dT, wn[i])
        ab_coeff_gpu_i = cp.asnumpy(ab_coeff_gpu[i, :])
        assert math.isclose(a[0], 1.0)
        if func == "relvelo" and math.isclose(wn[i], 0.0):
            assert a.shape == (2,)
            assert b.shape == (2,)
            np.testing.assert_allclose(ab_coeff_gpu_i[0:2], [a[1], 0.0])
            np.testing.assert_allclose(ab_coeff_gpu_i[2:5], [b[0], b[1], 0.0])
        else:
            np.testing.assert_allclose(ab_coeff_gpu_i[0:2], a[1:])
            np.testing.assert_allclose(ab_coeff_gpu_i[2:5], b)


@pytest.mark.parametrize(
    ("peak", "stype", "time", "dtype"),
    [
        ("abs", "absacce", "primary", "f4"),
        ("abs", "absacce", "residual", "f4"),
        ("abs", "absacce", "total", "f4"),
        ("abs", "absacce", "primary", "f8"),
        ("abs", "absacce", "residual", "f8"),
        ("abs", "absacce", "total", "f8"),
        ("abs", "relacce", "primary", "f4"),
        ("abs", "relacce", "residual", "f4"),
        ("abs", "relacce", "total", "f4"),
        ("abs", "reldisp", "primary", "f4"),
        ("abs", "reldisp", "residual", "f4"),
        ("abs", "reldisp", "total", "f4"),
        ("abs", "pvelo", "primary", "f4"),
        ("abs", "pvelo", "residual", "f4"),
        ("abs", "pvelo", "total", "f4"),
        ("abs", "pacce", "primary", "f4"),
        ("abs", "pacce", "residual", "f4"),
        ("abs", "pacce", "total", "f4"),
        ("pos", "absacce", "primary", "f4"),
        ("pos", "absacce", "residual", "f4"),
        ("pos", "absacce", "total", "f4"),
        ("neg", "absacce", "primary", "f4"),
        ("neg", "absacce", "residual", "f4"),
        ("neg", "absacce", "total", "f4"),
        ("poss", "absacce", "primary", "f4"),
        ("poss", "absacce", "residual", "f4"),
        ("poss", "absacce", "total", "f4"),
        ("negs", "absacce", "primary", "f4"),
        ("negs", "absacce", "residual", "f4"),
        ("negs", "absacce", "total", "f4"),
        # ("rms", "absacce", "primary", "f4"),
        # ("rms", "absacce", "residual", "f4"),
        # ("rms", "absacce", "total", "f4"),
    ],
)
def test_ic_zero(peak: str, stype: str, time: str, dtype: str):
    """Test SRS with zero initial conditions."""
    atol, rtol = (1e-3, 1e-2) if dtype == "f4" else (1e-8, 1e-8)
    q, freq, nfreq, _, _, sr, _, _, _, _, zdd = get_params()
    freq = freq.astype(dtype)
    zdd = freq.astype(dtype)
    zdd = zdd[:, None]
    zdd_cp = cp.asarray(zdd)
    freq_cp = cp.asarray(freq)
    # no response
    gpu = srs_gpu.srs(
        zdd_cp,
        sr,
        freq_cp,
        q,
        ic="zero",
        stype=stype,
        peak=peak,
        time=time,
        getresp=False,
    )
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    gpu = cp.asnumpy(gpu)
    cpu = srs.srs(
        zdd,
        sr,
        freq,
        q,
        ic="zero",
        peak=peak,
        stype=stype,
        rolloff="none",
        time=time,
        getresp=False,
        parallel="no",
    )
    np.testing.assert_allclose(gpu, cpu, rtol=rtol)

    # with response
    gpu, resp_gpu = srs_gpu.srs(
        zdd_cp,
        sr,
        freq_cp,
        q,
        ic="zero",
        stype=stype,
        peak=peak,
        time=time,
        getresp=True,
    )
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert isinstance(resp_gpu, cp.ndarray)
    assert resp_gpu.dtype == cp.dtype(dtype)
    gpu = cp.asnumpy(gpu)
    resp_gpu = cp.asnumpy(resp_gpu)
    cpu, resp_cpu = srs.srs(
        zdd,
        sr,
        freq,
        q,
        ic="zero",
        peak=peak,
        stype=stype,
        rolloff="none",
        time=time,
        getresp=True,
        parallel="no",
    )
    np.testing.assert_allclose(gpu, cpu, rtol=rtol)
    n_primary = zdd.shape[0]
    for i in range(nfreq):
        n_residual = 0.0 if freq[i] == 0.0 else math.ceil(sr / freq[i])
        if time == "primary":
            end = n_primary
        elif time == "residual":
            end = n_residual
        elif time == "total":
            end = n_primary + n_residual
        np.testing.assert_allclose(
            resp_gpu[:end, :, i], resp_cpu["hist"][:end, :, i], rtol=rtol, atol=atol
        )
