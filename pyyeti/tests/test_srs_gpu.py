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
        ("relvelo", 10.0, 0.01, np.array([0.0, 1.0, 1.1, 2.0], "f8")),
        ("pvelo", 10.0, 0.01, np.array([0.0, 1.0, 1.1, 2.0], "f8")),
        ("pacce", 10.0, 0.01, np.array([0.0, 1.0, 1.1, 2.0], "f8")),
    ],
)
def test_coeffs(func: str, q: float, dT: float, wn: npt.NDArray):
    """Test the filter coefficient functions."""
    ab_coeff_gpu = cp.empty((wn.shape[0], 5), "f8")
    wn_cp = cp.asarray(wn, dtype="f4")
    coef_func_gpu, coef_func_cpu = {
        "absacce": (srs_gpu.absacce, srs.absacce),
        "relacce": (srs_gpu.relacce, srs.relacce),
        "reldisp": (srs_gpu.reldisp, srs.reldisp),
        "relvelo": (srs_gpu.relvelo, srs.relvelo),
        "pvelo": (srs_gpu.pvelo, srs.pvelo),
        "pacce": (srs_gpu.pacce, srs.pacce),
    }[func]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
        coef_func_gpu.forall(wn_cp.shape[0])(q, dT, wn_cp, ab_coeff_gpu)
    for i in range(wn.shape[0]):
        b, a = coef_func_cpu(q, dT, wn[i])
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
    ("ic", "stype", "peak", "time", "dtype"),
    [
        ("zero", "absacce", "abs", "primary", "f4"),
        ("zero", "absacce", "abs", "residual", "f4"),
        ("zero", "absacce", "abs", "total", "f4"),
        ("zero", "absacce", "abs", "primary", "f8"),
        ("zero", "absacce", "abs", "residual", "f8"),
        ("zero", "absacce", "abs", "total", "f8"),
        ("zero", "relacce", "abs", "primary", "f4"),
        ("zero", "relacce", "abs", "residual", "f4"),
        ("zero", "relacce", "abs", "total", "f4"),
        ("zero", "reldisp", "abs", "primary", "f4"),
        ("zero", "reldisp", "abs", "residual", "f4"),
        ("zero", "reldisp", "abs", "total", "f4"),
        ("zero", "relvelo", "abs", "primary", "f4"),
        ("zero", "relvelo", "abs", "residual", "f4"),
        ("zero", "relvelo", "abs", "total", "f4"),
        ("zero", "pvelo", "abs", "primary", "f4"),
        ("zero", "pvelo", "abs", "residual", "f4"),
        ("zero", "pvelo", "abs", "total", "f4"),
        ("zero", "pacce", "abs", "primary", "f4"),
        ("zero", "pacce", "abs", "residual", "f4"),
        ("zero", "pacce", "abs", "total", "f4"),
        ("zero", "absacce", "pos", "primary", "f4"),
        ("zero", "absacce", "pos", "residual", "f4"),
        ("zero", "absacce", "pos", "total", "f4"),
        ("zero", "absacce", "neg", "primary", "f4"),
        ("zero", "absacce", "neg", "residual", "f4"),
        ("zero", "absacce", "neg", "total", "f4"),
        ("zero", "absacce", "poss", "primary", "f4"),
        ("zero", "absacce", "poss", "residual", "f4"),
        ("zero", "absacce", "poss", "total", "f4"),
        ("zero", "absacce", "negs", "primary", "f4"),
        ("zero", "absacce", "negs", "residual", "f4"),
        ("zero", "absacce", "negs", "total", "f4"),
        ("shift", "absacce", "abs", "primary", "f4"),
        ("shift", "absacce", "abs", "residual", "f4"),
        ("shift", "absacce", "abs", "total", "f4"),
        ("shift", "absacce", "abs", "primary", "f8"),
        ("shift", "absacce", "abs", "residual", "f8"),
        ("shift", "absacce", "abs", "total", "f8"),
        ("shift", "relacce", "abs", "primary", "f4"),
        ("shift", "relacce", "abs", "residual", "f4"),
        ("shift", "relacce", "abs", "total", "f4"),
        ("shift", "reldisp", "abs", "primary", "f4"),
        ("shift", "reldisp", "abs", "residual", "f4"),
        ("shift", "reldisp", "abs", "total", "f4"),
        ("shift", "relvelo", "abs", "primary", "f4"),
        ("shift", "relvelo", "abs", "residual", "f4"),
        ("shift", "relvelo", "abs", "total", "f4"),
        ("shift", "pvelo", "abs", "primary", "f4"),
        ("shift", "pvelo", "abs", "residual", "f4"),
        ("shift", "pvelo", "abs", "total", "f4"),
        ("shift", "pacce", "abs", "primary", "f4"),
        ("shift", "pacce", "abs", "residual", "f4"),
        ("shift", "pacce", "abs", "total", "f4"),
        ("shift", "absacce", "pos", "primary", "f4"),
        ("shift", "absacce", "pos", "residual", "f4"),
        ("shift", "absacce", "pos", "total", "f4"),
        ("shift", "absacce", "neg", "primary", "f4"),
        ("shift", "absacce", "neg", "residual", "f4"),
        ("shift", "absacce", "neg", "total", "f4"),
        ("shift", "absacce", "poss", "primary", "f4"),
        ("shift", "absacce", "poss", "residual", "f4"),
        ("shift", "absacce", "poss", "total", "f4"),
        ("shift", "absacce", "negs", "primary", "f4"),
        ("shift", "absacce", "negs", "residual", "f4"),
        ("shift", "absacce", "negs", "total", "f4"),
        ("mshift", "absacce", "abs", "primary", "f4"),
        ("mshift", "absacce", "abs", "residual", "f4"),
        ("mshift", "absacce", "abs", "total", "f4"),
        ("mshift", "absacce", "abs", "primary", "f8"),
        ("mshift", "absacce", "abs", "residual", "f8"),
        ("mshift", "absacce", "abs", "total", "f8"),
        ("mshift", "relacce", "abs", "primary", "f4"),
        ("mshift", "relacce", "abs", "residual", "f4"),
        ("mshift", "relacce", "abs", "total", "f4"),
        ("mshift", "reldisp", "abs", "primary", "f4"),
        ("mshift", "reldisp", "abs", "residual", "f4"),
        ("mshift", "reldisp", "abs", "total", "f4"),
        ("mshift", "relvelo", "abs", "primary", "f4"),
        ("mshift", "relvelo", "abs", "residual", "f4"),
        ("mshift", "relvelo", "abs", "total", "f4"),
        ("mshift", "pvelo", "abs", "primary", "f4"),
        ("mshift", "pvelo", "abs", "residual", "f4"),
        ("mshift", "pvelo", "abs", "total", "f4"),
        ("mshift", "pacce", "abs", "primary", "f4"),
        ("mshift", "pacce", "abs", "residual", "f4"),
        ("mshift", "pacce", "abs", "total", "f4"),
        ("mshift", "absacce", "pos", "primary", "f4"),
        ("mshift", "absacce", "pos", "residual", "f4"),
        ("mshift", "absacce", "pos", "total", "f4"),
        ("mshift", "absacce", "neg", "primary", "f4"),
        ("mshift", "absacce", "neg", "residual", "f4"),
        ("mshift", "absacce", "neg", "total", "f4"),
        ("mshift", "absacce", "poss", "primary", "f4"),
        ("mshift", "absacce", "poss", "residual", "f4"),
        ("mshift", "absacce", "poss", "total", "f4"),
        ("mshift", "absacce", "negs", "primary", "f4"),
        ("mshift", "absacce", "negs", "residual", "f4"),
        ("mshift", "absacce", "negs", "total", "f4"),
        ("steady", "absacce", "abs", "primary", "f4"),
        ("steady", "absacce", "abs", "residual", "f4"),
        ("steady", "absacce", "abs", "total", "f4"),
        ("steady", "absacce", "abs", "primary", "f8"),
        ("steady", "absacce", "abs", "residual", "f8"),
        ("steady", "absacce", "abs", "total", "f8"),
        ("steady", "relacce", "abs", "primary", "f4"),
        ("steady", "relacce", "abs", "residual", "f4"),
        ("steady", "relacce", "abs", "total", "f4"),
        ("steady", "reldisp", "abs", "primary", "f4"),
        ("steady", "reldisp", "abs", "residual", "f4"),
        ("steady", "reldisp", "abs", "total", "f4"),
        ("steady", "relvelo", "abs", "primary", "f4"),
        ("steady", "relvelo", "abs", "residual", "f4"),
        ("steady", "relvelo", "abs", "total", "f4"),
        ("steady", "pvelo", "abs", "primary", "f4"),
        ("steady", "pvelo", "abs", "residual", "f4"),
        ("steady", "pvelo", "abs", "total", "f4"),
        ("steady", "pacce", "abs", "primary", "f4"),
        ("steady", "pacce", "abs", "residual", "f4"),
        ("steady", "pacce", "abs", "total", "f4"),
        ("steady", "absacce", "pos", "primary", "f4"),
        ("steady", "absacce", "pos", "residual", "f4"),
        ("steady", "absacce", "pos", "total", "f4"),
        ("steady", "absacce", "neg", "primary", "f4"),
        ("steady", "absacce", "neg", "residual", "f4"),
        ("steady", "absacce", "neg", "total", "f4"),
        ("steady", "absacce", "poss", "primary", "f4"),
        ("steady", "absacce", "poss", "residual", "f4"),
        ("steady", "absacce", "poss", "total", "f4"),
        ("steady", "absacce", "negs", "primary", "f4"),
        ("steady", "absacce", "negs", "residual", "f4"),
        ("steady", "absacce", "negs", "total", "f4"),
        ("steady", "relacce", "pos", "primary", "f4"),
        ("steady", "relacce", "pos", "residual", "f4"),
        ("steady", "relacce", "pos", "total", "f4"),
        ("steady", "relacce", "neg", "primary", "f4"),
        ("steady", "relacce", "neg", "residual", "f4"),
        ("steady", "relacce", "neg", "total", "f4"),
        ("steady", "relacce", "poss", "primary", "f4"),
        ("steady", "relacce", "poss", "residual", "f4"),
        ("steady", "relacce", "poss", "total", "f4"),
        ("steady", "relacce", "negs", "primary", "f4"),
        ("steady", "relacce", "negs", "residual", "f4"),
        ("steady", "relacce", "negs", "total", "f4"),
        ("steady", "reldisp", "pos", "primary", "f4"),
        ("steady", "reldisp", "pos", "residual", "f4"),
        ("steady", "reldisp", "pos", "total", "f4"),
        ("steady", "reldisp", "neg", "primary", "f4"),
        ("steady", "reldisp", "neg", "residual", "f4"),
        ("steady", "reldisp", "neg", "total", "f4"),
        ("steady", "reldisp", "poss", "primary", "f4"),
        ("steady", "reldisp", "poss", "residual", "f4"),
        ("steady", "reldisp", "poss", "total", "f4"),
        ("steady", "reldisp", "negs", "primary", "f4"),
        ("steady", "reldisp", "negs", "residual", "f4"),
        ("steady", "reldisp", "negs", "total", "f4"),
    ],
)
def test_srs_case1(ic: str, stype: str, peak: str, time: str, dtype: str):
    """Test SRS with inputs from get_params function."""
    atol, rtol = (1e-3, 1e-2) if dtype == "f4" else (1e-8, 1e-8)
    q, freq, nfreq, _, _, sr, _, _, _, _, zdd1 = get_params(seed=1234567)
    freq = freq.astype(dtype)
    zdd1 = zdd1.astype(dtype)[:, None]
    zdd2 = zdd1 - 2.1
    zdd = np.asfortranarray(np.hstack((zdd1, zdd2)), dtype=dtype)
    zdd_cp = cp.asarray(zdd, order="F")
    freq_cp = cp.asarray(freq)
    kwargs = {"ic": ic, "stype": stype, "peak": peak, "eqsine": False, "time": time}

    # no response
    args = (zdd_cp, sr, freq_cp, q)
    gpu = srs_gpu.srs(*args, **kwargs, getresp=False)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq, zdd.shape[1])
    assert gpu.flags["F_CONTIGUOUS"]
    gpu = cp.asnumpy(gpu)
    args = (zdd, sr, freq, q)
    cpu = srs.srs(*args, **kwargs, rolloff="none", parallel="no", getresp=False)
    np.testing.assert_allclose(gpu, cpu, rtol=rtol)

    # with response
    args = (zdd_cp, sr, freq_cp, q)
    gpu, resp_gpu = srs_gpu.srs(*args, **kwargs, getresp=True)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq, zdd.shape[1])
    assert isinstance(resp_gpu, cp.ndarray)
    assert resp_gpu.dtype == cp.dtype(dtype)
    assert resp_gpu.ndim == 3
    assert resp_gpu.shape[0] >= zdd.shape[0]
    assert resp_gpu.shape[1] == zdd.shape[1]
    assert resp_gpu.shape[2] == nfreq
    assert resp_gpu.strides[0] == np.dtype(dtype).itemsize
    gpu = cp.asnumpy(gpu)
    resp_gpu = cp.asnumpy(resp_gpu)
    args = (zdd, sr, freq, q)
    cpu, resp_cpu = srs.srs(
        *args, **kwargs, rolloff="none", parallel="no", getresp=True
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
        np.testing.assert_allclose(resp_gpu[end:, :, i], 0.0)


@pytest.mark.parametrize(
    ("ic", "stype", "time", "dtype"),
    [
        ("zero", "absacce", "primary", "f4"),
        ("zero", "absacce", "residual", "f4"),
        ("zero", "absacce", "total", "f4"),
        ("zero", "absacce", "primary", "f8"),
        ("zero", "absacce", "residual", "f8"),
        ("zero", "absacce", "total", "f8"),
        ("shift", "absacce", "primary", "f4"),
        ("shift", "absacce", "residual", "f4"),
        ("shift", "absacce", "total", "f4"),
        ("mshift", "absacce", "primary", "f4"),
        ("mshift", "absacce", "residual", "f4"),
        ("mshift", "absacce", "total", "f4"),
        ("steady", "absacce", "primary", "f4"),
        ("steady", "absacce", "residual", "f4"),
        ("steady", "absacce", "total", "f4"),
        ("steady", "relacce", "primary", "f4"),
        ("steady", "relacce", "residual", "f4"),
        ("steady", "relacce", "total", "f4"),
        ("steady", "reldisp", "primary", "f4"),
        ("steady", "reldisp", "residual", "f4"),
        ("steady", "reldisp", "total", "f4"),
    ],
)
def test_srs_rms_case1(ic: str, stype: str, time: str, dtype: str):
    """Test SRS with peak equal to RMS with inputs from get_params function."""
    peak = "rms"
    atol, rtol = (1e-3, 1e-2) if dtype == "f4" else (1e-8, 1e-8)
    q, freq, nfreq, _, _, sr, _, _, _, _, zdd = get_params()
    freq = freq.astype(dtype)
    zdd = freq.astype(dtype)
    zdd = zdd[:, None]
    zdd_cp = cp.asarray(zdd)
    freq_cp = cp.asarray(freq)
    kwargs = {"ic": ic, "stype": stype, "peak": peak, "eqsine": False, "time": time}

    # no response
    args = (zdd_cp, sr, freq_cp, q)
    gpu = srs_gpu.srs(*args, **kwargs, getresp=False)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq, zdd.shape[1])
    assert gpu.flags["F_CONTIGUOUS"]
    gpu = cp.asnumpy(gpu)
    for i in range(nfreq):
        args = (zdd, sr, freq[i : i + 1], q)
        cpu = srs.srs(*args, **kwargs, rolloff="none", parallel="no", getresp=False)
        assert cpu.shape == (1, 1)
        assert math.isclose(gpu[i, 0], cpu[0, 0], rel_tol=rtol)

    # with response
    args = (zdd_cp, sr, freq_cp, q)
    gpu, resp_gpu = srs_gpu.srs(*args, **kwargs, getresp=True)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq, zdd.shape[1])
    assert isinstance(resp_gpu, cp.ndarray)
    assert resp_gpu.dtype == cp.dtype(dtype)
    assert resp_gpu.ndim == 3
    assert resp_gpu.shape[0] >= zdd.shape[0]
    assert resp_gpu.shape[1] == zdd.shape[1]
    assert resp_gpu.shape[2] == nfreq
    assert resp_gpu.strides[0] == np.dtype(dtype).itemsize
    gpu = cp.asnumpy(gpu)
    resp_gpu = cp.asnumpy(resp_gpu)
    for i in range(nfreq):
        args = (zdd, sr, freq[i : i + 1], q)
        cpu, resp_cpu = srs.srs(
            *args, **kwargs, rolloff="none", parallel="no", getresp=True
        )
        assert cpu.shape == (1, 1)
        assert math.isclose(gpu[i, 0], cpu[0, 0], rel_tol=rtol)
        end = resp_cpu["hist"].shape[0]
        np.testing.assert_allclose(
            resp_gpu[:end, :, i], resp_cpu["hist"][:, :, 0], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(resp_gpu[end:, :, i], 0.0)


@pytest.mark.parametrize(
    ("dtype",),
    [
        ("f4",),
        ("f8",),
    ],
)
def test_srs_eqsine_case1(dtype: str):
    """Test SRS with eqsine set to True and with inputs from get_params function."""
    ic, stype, peak, time = "zero", "absacce", "abs", "primary"
    atol, rtol = (1e-3, 1e-2) if dtype == "f4" else (1e-8, 1e-8)
    q, freq, nfreq, _, _, sr, _, _, _, _, zdd = get_params()
    freq = freq.astype(dtype)
    zdd = freq.astype(dtype)
    zdd = zdd[:, None]
    zdd_cp = cp.asarray(zdd)
    freq_cp = cp.asarray(freq)
    kwargs = {"ic": ic, "stype": stype, "peak": peak, "eqsine": True, "time": time}

    # no response
    args = (zdd_cp, sr, freq_cp, q)
    gpu = srs_gpu.srs(*args, **kwargs, getresp=False)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq, zdd.shape[1])
    assert gpu.flags["F_CONTIGUOUS"]
    gpu = cp.asnumpy(gpu)
    args = (zdd, sr, freq, q)
    cpu = srs.srs(*args, **kwargs, rolloff="none", parallel="no", getresp=False)
    np.testing.assert_allclose(gpu, cpu, rtol=rtol)

    # with response
    args = (zdd_cp, sr, freq_cp, q)
    gpu, resp_gpu = srs_gpu.srs(*args, **kwargs, getresp=True)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq, zdd.shape[1])
    assert isinstance(resp_gpu, cp.ndarray)
    assert resp_gpu.dtype == cp.dtype(dtype)
    assert resp_gpu.ndim == 3
    assert resp_gpu.shape[0] >= zdd.shape[0]
    assert resp_gpu.shape[1] == zdd.shape[1]
    assert resp_gpu.shape[2] == nfreq
    assert resp_gpu.strides[0] == np.dtype(dtype).itemsize
    gpu = cp.asnumpy(gpu)
    resp_gpu = cp.asnumpy(resp_gpu)
    for i in range(nfreq):
        args = (zdd, sr, freq[i : i + 1], q)
        cpu, resp_cpu = srs.srs(
            *args, **kwargs, rolloff="none", parallel="no", getresp=True
        )
        assert cpu.shape == (1, 1)
        assert math.isclose(gpu[i, 0], cpu[0, 0], rel_tol=rtol)
        end = resp_cpu["hist"].shape[0]
        np.testing.assert_allclose(
            resp_gpu[:end, :, i], resp_cpu["hist"][:, :, 0], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(resp_gpu[end:, :, i], 0.0)


@pytest.mark.parametrize(
    ("ic", "stype", "peak", "time", "dtype"),
    [
        ("zero", "absacce", "abs", "primary", "f4"),
        ("zero", "relacce", "abs", "primary", "f4"),
        ("zero", "reldisp", "abs", "primary", "f4"),
        ("zero", "relvelo", "abs", "primary", "f4"),
        ("zero", "pacce", "abs", "primary", "f4"),
        ("zero", "pvelo", "abs", "primary", "f4"),
    ],
)
def test_srs_case2(ic: str, stype: str, peak: str, time: str, dtype: str):
    """Test SRS at a frequency of zero."""
    atol, rtol = (1e-3, 1e-2) if dtype == "f4" else (1e-8, 1e-8)
    q = 15.0
    freq = np.array([0.0, 10.0, 20.0], dtype)
    nfreq = freq.shape[0]
    t = np.linspace(0.0, 1.0, 101)
    sr = 1.0 / (t[1] - t[0])
    zdd = np.interp(t, np.array([0.0, 0.1, 0.2, 1.0]), np.array([0.0, 1.0, 1.0, 0.0]))
    zdd = zdd.astype(dtype)[:, None]
    zdd_cp = cp.asarray(zdd, order="F")
    freq_cp = cp.asarray(freq)
    kwargs = {"ic": ic, "stype": stype, "peak": peak, "eqsine": False, "time": time}

    # no response
    args = (zdd_cp, sr, freq_cp, q)
    gpu = srs_gpu.srs(*args, **kwargs, getresp=False)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq, zdd.shape[1])
    assert gpu.flags["F_CONTIGUOUS"]
    gpu = cp.asnumpy(gpu)
    args = (zdd, sr, freq, q)
    cpu = srs.srs(*args, **kwargs, rolloff="none", parallel="no", getresp=False)
    np.testing.assert_allclose(gpu, cpu, rtol=rtol)

    # with response
    args = (zdd_cp, sr, freq_cp, q)
    gpu, resp_gpu = srs_gpu.srs(*args, **kwargs, getresp=True)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq, zdd.shape[1])
    assert gpu.flags["F_CONTIGUOUS"]
    assert isinstance(resp_gpu, cp.ndarray)
    assert resp_gpu.dtype == cp.dtype(dtype)
    assert resp_gpu.ndim == 3
    assert resp_gpu.shape[0] >= zdd.shape[0]
    assert resp_gpu.shape[1] == zdd.shape[1]
    assert resp_gpu.shape[2] == nfreq
    assert resp_gpu.strides[0] == np.dtype(dtype).itemsize
    gpu = cp.asnumpy(gpu)
    resp_gpu = cp.asnumpy(resp_gpu)
    args = (zdd, sr, freq, q)
    cpu, resp_cpu = srs.srs(
        *args, **kwargs, rolloff="none", parallel="no", getresp=True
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
        np.testing.assert_allclose(resp_gpu[end:, :, i], 0.0)


@pytest.mark.parametrize(
    ("dtype",),
    [
        ("f4",),
        ("f8",),
    ],
)
def test_srs_case3(dtype: str):
    """Test SRS when input signal is 1d."""
    ic, stype, peak, time = "zero", "absacce", "abs", "primary"
    atol, rtol = (1e-3, 1e-2) if dtype == "f4" else (1e-8, 1e-8)
    q = 15.0
    freq = np.array([0.0, 10.0, 20.0], dtype)
    nfreq = freq.shape[0]
    t = np.linspace(0.0, 1.0, 101)
    sr = 1.0 / (t[1] - t[0])
    zdd = np.interp(t, np.array([0.0, 0.1, 0.2, 1.0]), np.array([0.0, 1.0, 1.0, 0.0]))
    zdd = zdd.astype(dtype)  # input signal is 1d
    zdd_cp = cp.asarray(zdd, order="F")
    freq_cp = cp.asarray(freq)
    kwargs = {"ic": ic, "stype": stype, "peak": peak, "eqsine": False, "time": time}

    # no response
    args = (zdd_cp, sr, freq_cp, q)
    gpu = srs_gpu.srs(*args, **kwargs, getresp=False)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq,)  # output is 1d
    assert gpu.flags["F_CONTIGUOUS"]
    gpu = cp.asnumpy(gpu)
    args = (zdd, sr, freq, q)
    cpu = srs.srs(*args, **kwargs, rolloff="none", parallel="no", getresp=False)
    np.testing.assert_allclose(gpu, cpu, rtol=rtol)

    # with response
    args = (zdd_cp, sr, freq_cp, q)
    gpu, resp_gpu = srs_gpu.srs(*args, **kwargs, getresp=True)
    assert isinstance(gpu, cp.ndarray)
    assert gpu.dtype == cp.dtype(dtype)
    assert gpu.shape == (nfreq,)  # output is 1d
    assert gpu.flags["F_CONTIGUOUS"]
    assert isinstance(resp_gpu, cp.ndarray)
    assert resp_gpu.dtype == cp.dtype(dtype)
    assert resp_gpu.ndim == 3
    assert resp_gpu.shape[0] >= zdd.shape[0]
    assert resp_gpu.shape[1] == 1  # one input signal
    assert resp_gpu.shape[2] == nfreq
    assert resp_gpu.strides[0] == np.dtype(dtype).itemsize
    gpu = cp.asnumpy(gpu)
    resp_gpu = cp.asnumpy(resp_gpu)
    args = (zdd, sr, freq, q)
    cpu, resp_cpu = srs.srs(
        *args, **kwargs, rolloff="none", parallel="no", getresp=True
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
        np.testing.assert_allclose(resp_gpu[end:, :, i], 0.0)
