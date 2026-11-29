import numpy as np

from pyyeti.ode import solvenewmark
import time as time_module


def main() -> None:
    """Main."""
    rng = np.random.default_rng(seed=12345)
    n_outputs = 3000
    n_modes = 1000
    start, end = 0.0, 5.0
    n_steps = 5001
    mc_cases = 10

    mass = np.diagflat(np.ones(n_modes, dtype="f4"))
    damping = rng.uniform(-0.1, 0.1, size=(n_modes, n_modes))
    damping = 0.5 * (damping + damping.T)
    stiffness = np.diagflat(np.linspace(1.0e1, 1.0e5, n_modes, dtype="f4"))

    time = np.linspace(start, end, n_steps)
    gen_f = rng.uniform(size=(n_modes, n_steps))
    otm = rng.uniform(size=(n_outputs, n_modes))

    start = time_module.perf_counter()
    solver = solvenewmark.SolveNewmark(mass, damping, stiffness, h=time[1] - time[0])
    print(f"Create SolveNewmark {time_module.perf_counter() - start:.3f}")
    loop_start = time_module.perf_counter()
    for i in range(mc_cases):
        start = time_module.perf_counter()
        soln = solver.tsolve(gen_f)
        print(f"tsolve iteration {i} {time_module.perf_counter() - start:.3f}")
        start = time_module.perf_counter()
        output = otm @ soln.d
        print(f"OTM multiply iteration {i} {time_module.perf_counter() - start:.3f}")
    print(f"MC loop {time_module.perf_counter() - loop_start}")


if __name__ == "__main__":
    main()
