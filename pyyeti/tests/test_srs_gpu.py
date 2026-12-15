import cupy as cp
import numpy as np
import pytest
from pyyeti import srs, srs_gpu
from pyyeti.tests.test_srs import get_params


@pytest.mark.parametrize(
    ("peak", "stype", "time", "dtype"),
    [
        ("abs", "absacce", "primary", "f4"),
        ("abs", "absacce", "residual", "f4"),
        ("abs", "absacce", "total", "f4"),
    ],
)
def test_ic_zero(peak: str, stype: str, time: str, dtype: str):
    """Test SRS with zero initial conditions."""
    q, freq, nfreq, j, k, sr, t, w, B, K, zdd = get_params()
    freq = freq.astype(dtype)
    zdd = freq.astype(dtype)
    zdd = zdd[:, None]
    # no response
    zdd_cp = cp.asarray(zdd)
    freq_cp = cp.asarray(freq)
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
    np.testing.assert_allclose(gpu, cpu, rtol=0.01)
