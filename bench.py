import math
import numpy as np
import numpy.typing as npt
import scipy.signal as signal

try:
    import cupy as cp
    from pyyeti import srs_gpu
    from pyyeti.ode import solvenewmark_gpu

    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

import time as time_module
from pyyeti import srs
from pyyeti.ode import solvenewmark

n_outputs = 3000
n_modes = 1000
start_time, end_time = 0.0, 5.0
n_steps = 5001
mc_cases = 5


def cpu() -> npt.NDArray:
    """CPU loop."""
    rng = np.random.default_rng(seed=12345)

    mass = np.diagflat(np.ones(n_modes, dtype="f4"))
    damping = rng.uniform(-0.1, 0.1, size=(n_modes, n_modes))
    damping = 0.5 * (damping + damping.T)
    stiffness = np.diagflat(np.linspace(1.0e1, 1.0e5, n_modes, dtype="f4"))

    time = np.linspace(start_time, end_time, n_steps)
    gen_f = rng.uniform(size=(n_modes, n_steps))
    otm = rng.uniform(size=(n_outputs, n_modes))

    start = time_module.perf_counter()
    solver = solvenewmark.SolveNewmark(mass, damping, stiffness, h=time[1] - time[0])
    print(f"Create SolveNewmark {time_module.perf_counter() - start:.3f}")
    max_min_overall = np.zeros((n_outputs, 2 * mc_cases), "f4")
    loop_start = time_module.perf_counter()
    for i in range(mc_cases):
        start = time_module.perf_counter()
        soln = solver.tsolve(gen_f)
        print(f"tsolve iteration {i} {time_module.perf_counter() - start:.3f}")
        start = time_module.perf_counter()
        output = otm @ soln.d
        print(f"OTM multiply iteration {i} {time_module.perf_counter() - start:.3f}")
        start = time_module.perf_counter()
        max_min_overall[:, 2 * i + 0] = output.max(axis=1)
        max_min_overall[:, 2 * i + 1] = output.min(axis=1)
        print(f"max min iteration {i} {time_module.perf_counter() - start:.3f}")
    print(f"MC loop {time_module.perf_counter() - loop_start}")
    return max_min_overall


def gpu() -> npt.NDArray:
    """GPU loop."""
    rng = np.random.default_rng(seed=12345)

    mass = np.diagflat(np.ones(n_modes, dtype="f4"))
    damping = rng.uniform(-0.1, 0.1, size=(n_modes, n_modes))
    damping = 0.5 * (damping + damping.T)
    stiffness = np.diagflat(np.linspace(1.0e1, 1.0e5, n_modes, dtype="f4"))

    time = np.linspace(start_time, end_time, n_steps)
    gen_f = rng.uniform(size=(n_modes, n_steps))
    otm = cp.asarray(rng.uniform(size=(n_outputs, n_modes)), dtype="f4")

    start = time_module.perf_counter()
    solver = solvenewmark_gpu.SolveNewmark(
        mass, damping, stiffness, h=time[1] - time[0]
    )
    print(f"Create SolveNewmark {time_module.perf_counter() - start:.3f}")
    max_min = cp.zeros((n_outputs, 2), "f4")
    max_min_overall = np.zeros((n_outputs, 2 * mc_cases), "f4")
    loop_start = time_module.perf_counter()
    for i in range(mc_cases):
        start = time_module.perf_counter()
        soln = solver.tsolve(gen_f)
        print(f"tsolve iteration {i} {time_module.perf_counter() - start:.3f}")
        start = time_module.perf_counter()
        output = otm @ soln.d
        print(f"OTM multiply iteration {i} {time_module.perf_counter() - start:.3f}")
        start = time_module.perf_counter()
        max_min[:, 0] = output.max(axis=1)
        max_min[:, 1] = output.min(axis=1)
        max_min_overall[:, 2 * i + 0 : 2 * i + 2] = cp.asnumpy(max_min)
        print(f"max min iteration {i} {time_module.perf_counter() - start:.3f}")
    print(f"MC loop {time_module.perf_counter() - loop_start}")
    return max_min_overall


def run_srs() -> None:
    Q = 10
    freq = np.arange(1.0, 15.0, 0.4).astype("f4")
    nfreq = len(freq)
    j = 2 * nfreq // 3
    sr = 200
    t = np.arange(0.0, 0.2, 1.0 / sr)
    rng = np.random.default_rng(seed=12345)
    zdd1: npt.NDArray = rng.randn(len(t)) + np.sin(2.0 * np.pi * freq[j] * t) + 1.15
    b, a = signal.butter(3, 30.0 / (sr / 2.0))
    zdd1 = signal.filtfilt(b, a, zdd1).astype("f4")
    zdd2: npt.NDArray = rng.randn(len(t)) + np.sin(1.5 * np.pi * freq[j] * t) - 1.15
    b, a = signal.butter(3, 30.0 / (sr / 2.0))
    zdd2 = signal.filtfilt(b, a, zdd2).astype("f4")
    zdd = np.vstack((zdd1, zdd2)).T

    peak = "abs"
    stype = "absacce"
    time = "total"

    ab_coeff_cpu = np.empty((nfreq, 5), "f4")
    coeffunc = {"absacce": srs.absacce}[stype]
    for i in range(nfreq):
        b, a = coeffunc(Q, 1.0 / sr, 2.0 * math.pi * freq[i])
        ab_coeff_cpu[i, 0:2] = a[1:]
        ab_coeff_cpu[i, 2:] = b

    ab_coeff_gpu = cp.empty((nfreq, 5), "f4")
    coeffunc = {"absacce": srs_gpu.absacce}[stype]
    coeffunc.forall(nfreq)(Q, 1.0 / sr, 2.0 * math.pi * freq, ab_coeff_gpu)

    start = time.perf_counter()
    cpu = srs.srs(
        zdd,
        sr,
        freq,
        Q,
        ic="zero",
        peak=peak,
        stype=stype,
        rolloff="none",
        time=time,
        getresp=False,
        parallel="no",
    )

    zdd_cp = cp.asarray(zdd)
    freq_cp = cp.asarray(freq)
    gpu = srs_gpu.srs(
        zdd_cp,
        sr,
        freq_cp,
        Q,
        ic="zero",
        stype=stype,
        peak=peak,
        time=time,
        getresp=False,
    )
    breakpoint()


if __name__ == "__main__":
    print()
    run_srs()
