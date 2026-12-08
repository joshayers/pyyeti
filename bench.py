import numpy as np

try:
    import cupy as cp
    from pyyeti.ode import solvenewmark_gpu

    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

from pyyeti.ode import solvenewmark
import time as time_module

n_outputs = 3000
n_modes = 1000
start_time, end_time = 0.0, 5.0
n_steps = 5001
mc_cases = 5


def cpu() -> None:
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


def gpu() -> None:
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


if __name__ == "__main__":
    print()
    max_min_cpu = cpu()
    print()
    if CUPY_AVAILABLE:
        max_min_gpu = gpu()
        print()
        np.testing.assert_allclose(max_min_cpu, max_min_gpu, atol=1e-7, rtol=1e-6)
