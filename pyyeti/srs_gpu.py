# -*- coding: utf-8 -*-
"""
Tools for calculating the shock response spectrum. Adapted and
enhanced from the Yeti version.
"""

import warnings
from functools import cache
from math import ceil, cos, exp, pi, sin, sqrt
from typing import Callable, Literal
import cupy as cp
import cupy.typing as cpt
import numpy as np
from numba_cuda_mlir import cuda
from numba_cuda_mlir.numba_cuda.core.errors import NumbaPerformanceWarning

# FIXME: We need the str/repr formatting used in Numpy < 1.14.
try:
    np.set_printoptions(legacy="1.13")
except TypeError:
    pass


@cuda.jit(fastmath=True)
def absacce(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get absolute acceleration
    digital filter coefficients. Returns (b, a) for use in
    :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    if tid < wn.shape[0]:
        zeta = 1.0 / 2.0 / Q
        sqz = sqrt(1 - zeta * zeta)
        wd = wn[tid] * sqz
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -2.0 * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0.0:
            ab_coeff[tid, 2] = 0.0
            ab_coeff[tid, 3] = 0.0
            ab_coeff[tid, 4] = 0.0
        else:
            S = E * sin(B)
            Sb = S / B
            ab_coeff[tid, 2] = 1.0 - Sb
            ab_coeff[tid, 3] = 2.0 * (Sb - C)
            ab_coeff[tid, 4] = E2 - Sb


@cuda.jit(fastmath=True)
def relacce(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get relative acceleration
    digital filter coefficients. Returns (b, a) for use in
    :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    if tid < wn.shape[0]:
        zeta = 1.0 / 2.0 / Q
        sqz = sqrt(1 - zeta * zeta)
        wd = wn[tid] * sqz
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -2.0 * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0.0:
            ab_coeff[tid, 2] = -1.0
            ab_coeff[tid, 3] = 2.0
            ab_coeff[tid, 4] = -1.0
        else:
            S = E * sin(B)
            Sb = S / B
            ab_coeff[tid, 2] = -1.0 * Sb
            ab_coeff[tid, 3] = 2.0 * Sb
            ab_coeff[tid, 4] = -1.0 * Sb


@cuda.jit(fastmath=True)
def reldisp(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get relative displacement
    digital filter coefficients. Returns (b, a) for use in
    :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    if tid < wn.shape[0]:
        zeta = 1.0 / 2.0 / Q
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        sqz = sqrt(1 - zeta * zeta)
        wd = wn[tid] * sqz
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -2.0 * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0:
            # See notes above for the derivation of these coefficients:
            F = dT * dT / 6.0
            ab_coeff[tid, 2] = -1.0 * F
            ab_coeff[tid, 3] = -4.0 * F
            ab_coeff[tid, 4] = -1.0 * F
        else:
            S = E * sin(B)
            f = dT * wn[tid] * wn[tid] * wn[tid]
            q = (2.0 * zeta * zeta - 1.0) / sqz
            two_q_s = 2.0 * q * S
            ab_coeff[tid, 2] = ((1.0 - C) / Q - q * S - wn[tid] * dT) / f
            ab_coeff[tid, 3] = (2.0 * C * wn[tid] * dT - (1.0 - E2) / Q + two_q_s) / f
            ab_coeff[tid, 4] = (-E2 * (wn[tid] * dT + 1.0 / Q) + C / Q - q * S) / f


@cuda.jit(fastmath=True)
def pvelo(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get pseudo-velocity
    (relative displacement * omega) digital filter coefficients.
    Returns (b, a) for use in :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    if tid < wn.shape[0]:
        zeta = 1.0 / 2.0 / Q
        sqz = sqrt(1 - zeta * zeta)
        wd = wn[tid] * sqz
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -2.0 * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0:
            ab_coeff[tid, 2] = 0.0
            ab_coeff[tid, 3] = 0.0
            ab_coeff[tid, 4] = 0.0
        else:
            S = E * sin(B)
            f = dT * wn[tid] * wn[tid]
            q = (2.0 * zeta * zeta - 1.0) / sqz
            two_q_s = 2.0 * q * S
            ab_coeff[tid, 2] = ((1.0 - C) / Q - q * S - wn[tid] * dT) / f
            ab_coeff[tid, 3] = (2.0 * C * wn[tid] * dT - (1.0 - E2) / Q + two_q_s) / f
            ab_coeff[tid, 4] = (-E2 * (wn[tid] * dT + 1.0 / Q) + C / Q - q * S) / f


@cuda.jit(fastmath=True)
def pacce(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get pseudo-acceleration
    (relative displacement * omega^2) digital filter coefficients.
    Returns (b, a) for use in :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    if tid < wn.shape[0]:
        zeta = 1.0 / 2.0 / Q
        sqz = sqrt(1 - zeta * zeta)
        wd = wn[tid] * sqz
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -2.0 * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0:
            ab_coeff[tid, 2] = 0.0
            ab_coeff[tid, 3] = 0.0
            ab_coeff[tid, 4] = 0.0
        else:
            S = E * sin(B)
            f = dT * wn[tid]
            q = (2.0 * zeta * zeta - 1) / sqz
            two_q_s = 2.0 * q * S
            ab_coeff[tid, 2] = ((1.0 - C) / Q - q * S - wn[tid] * dT) / f
            ab_coeff[tid, 3] = (2.0 * C * wn[tid] * dT - (1.0 - E2) / Q + two_q_s) / f
            ab_coeff[tid, 4] = (-E2 * (wn[tid] * dT + 1.0 / Q) + C / Q - q * S) / f


@cuda.jit(fastmath=True)
def relvelo(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get relative velocity
    digital filter coefficients. Returns (b, a) for use in
    :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    if tid < wn.shape[0]:
        if wn[tid] == 0.0:  # original implementation only has two coeffs ########
            ab_coeff[tid, 0] = -1.0
            ab_coeff[tid, 1] = -1.0
            ab_coeff[tid, 2] = -1.0 * dT / 2.0
            ab_coeff[tid, 3] = -1.0 * dT / 2.0
            ab_coeff[tid, 4] = -1.0 * dT / 2.0
        else:
            zeta = 1.0 / 2.0 / Q
            sqz = sqrt(1 - zeta * zeta)
            wd = wn[tid] * sqz
            E = exp(-zeta * wn[tid] * dT)
            E2 = E * E
            B = dT * wd
            C = E * cos(B)
            S = E * sin(B)
            Sz = S * zeta / sqz
            f = dT * wn[tid] * wn[tid]
            ab_coeff[tid, 0] = -2.0 * C
            ab_coeff[tid, 1] = E2
            ab_coeff[tid, 2] = (C + Sz - 1.0) / f
            ab_coeff[tid, 3] = (1.0 - E2 - 2.0 * Sz) / f
            ab_coeff[tid, 4] = (E2 + Sz - C) / f


@cuda.jit(device=True, fastmath=True)
def _index_getresp_true(index: int) -> int:
    return index


@cuda.jit(device=True, fastmath=True)
def _index_getresp_false(index: int) -> int:
    return index % 4


@cache
def _make_calc_srs(
    primary: bool,
    residual: bool,
    peak: Literal["abs", "pos", "neg", "poss", "negs", "rms"],
    getresp: bool,
) -> Callable[
    [
        cpt.ArrayLike,
        float,
        cpt.ArrayLike,
        cpt.ArrayLike,
        cpt.ArrayLike,
        cpt.ArrayLike,
    ],
    None,
]:
    """Create an SRS function with the specified envelope."""
    if peak in ("abs", "pos", "poss"):
        peak_initial = -np.inf
    elif peak in ("neg", "negs", "rms"):
        peak_initial = np.inf
    else:
        raise ValueError
    peak_func = {
        "abs": _absmeth,
        "pos": _possmeth,
        "neg": _negsmeth,
        "poss": _possmeth,
        "negs": _negsmeth,
        "rms": None,
    }[peak]
    post_func = _abspost if peak in ("pos", "neg") else _nullpost
    index_func = _index_getresp_true if getresp else _index_getresp_false

    @cuda.jit(device=True, fastmath=True)
    def _srs_step(
        ab_coeffs: cpt.ArrayLike,
        resp: cpt.ArrayLike,
        j: int,
        sig_jm0: float,
        sig_jm1: float,
        sig_jm2: float,
    ) -> float:
        """One SRS step."""
        jm0 = index_func(j - 0)
        jm1 = index_func(j - 1)
        jm2 = index_func(j - 2)
        a1, a2 = ab_coeffs[0], ab_coeffs[1]
        b0, b1, b2 = ab_coeffs[2], ab_coeffs[3], ab_coeffs[4]
        next = (
            -a1 * resp[jm1]
            - a2 * resp[jm2]
            + b0 * sig_jm0
            + b1 * sig_jm1
            + b2 * sig_jm2
        )
        resp[jm0] = next
        return next

    @cuda.jit(fastmath=True)
    def calc_srs(
        sig: cpt.ArrayLike,
        sr: float,
        freq: cpt.ArrayLike,
        ab_coeffs: cpt.ArrayLike,
        resp: cpt.ArrayLike,
        output: cpt.ArrayLike,
    ):
        """Apply the SRS."""
        i = cuda.grid(1)
        if i < freq.shape[0]:
            n_steps = sig.shape[0]
            resp_i = resp[i, :]
            resp_i[0:4] = 0.0
            ab_coeffs_i = ab_coeffs[i, :]
            peak_i = peak_initial

            # time step 0
            j = 0
            next = _srs_step(ab_coeffs_i, resp_i, j, sig[j], 0.0, 0.0)
            peak_i = peak_func(peak_i, next, primary)

            # time step 1
            j = 1
            next = _srs_step(ab_coeffs_i, resp_i, j, sig[j], sig[j - 1], 0.0)
            peak_i = peak_func(peak_i, next, primary)

            # time steps 2 through n_steps - 1
            for j in range(2, n_steps):
                next = _srs_step(ab_coeffs_i, resp_i, j, sig[j], sig[j - 1], sig[j - 2])
                peak_i = peak_func(peak_i, next, primary)

            freq_i = freq[i]
            if freq_i == 0.0 or not residual:
                n_residual = 0
            else:
                n_residual = ceil(sr / freq_i)

            # time step n_steps
            if n_residual > 0:
                j = n_steps
                next = _srs_step(ab_coeffs_i, resp_i, j, 0.0, sig[j - 1], sig[j - 2])
                peak_i = peak_func(peak_i, next, residual)

            # time step n_steps + 1
            if n_residual > 1:
                j = n_steps + 1
                next = _srs_step(ab_coeffs_i, resp_i, j, 0.0, 0.0, sig[j - 2])
                peak_i = peak_func(peak_i, next, residual)

            # time step n_steps + 2 through n_steps + n_residual - 1
            for j in range(n_steps + 2, n_steps + n_residual):
                next = _srs_step(ab_coeffs_i, resp_i, j, 0.0, 0.0, 0.0)
                peak_i = peak_func(peak_i, next, residual)

            output[i] = post_func(peak_i)

    return calc_srs


@cuda.jit(device=True, fastmath=True)
def _absmeth(peak_i: float, next: float, switch: bool) -> float:
    return max(peak_i, abs(next)) if switch else peak_i


@cuda.jit(device=True, fastmath=True)
def _possmeth(peak_i: float, next: float, switch: bool) -> float:
    return max(peak_i, next) if switch else peak_i


@cuda.jit(device=True, fastmath=True)
def _negsmeth(peak_i: float, next: float, switch: bool) -> float:
    return min(peak_i, next) if switch else peak_i


@cuda.jit(device=True, fastmath=True)
def _abspost(peak_i: float) -> float:
    return abs(peak_i)


@cuda.jit(device=True, fastmath=True)
def _nullpost(peak_i: float) -> float:
    return peak_i


def srs(
    sig: cpt.ArrayLike,
    sr: float,
    freq: cpt.ArrayLike,
    q: float,
    ic: Literal["zero"],
    stype: Literal["absacce", "relacce", "reldisp", "pvelo", "pacce"],
    peak: Literal["abs", "pos", "neg", "poss", "negs", "rms"],
    time: Literal["primary", "residual", "total"],
    getresp: bool,
) -> cpt.ArrayLike:
    n_signals = sig.shape[1]
    n_freq = freq.shape[0]
    primary = time in ("primary", "total")
    residual = time in ("residual", "total")
    calc_srs = _make_calc_srs(primary, residual, peak, getresp)
    coeffunc = {
        "absacce": absacce,
        "relacce": relacce,
        "reldisp": reldisp,
        "pvelo": pvelo,
        "pacce": pacce,
    }[stype]
    ab_coeffs = cp.empty((freq.shape[0], 5), sig.dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
        coeffunc.forall(n_freq)(q, 1.0 / sr, (2.0 * pi) * freq, ab_coeffs)
    if getresp:
        pv = (freq > 0.0).nonzero()[0]
        minf = freq[pv].min()
        residual_ncols = int(ceil(sr / minf)) if residual else 0
        resp_ncols = sig.shape[0] + residual_ncols
        resp_start = 0 if time in ('primary', 'total') else sig.shape[0]
        resp = cp.zeros((freq.shape[0], n_signals, resp_ncols), sig.dtype)
    else:
        resp_ncols = 4
        resp = cp.empty((freq.shape[0], 1, resp_ncols), sig.dtype)
    output = cp.empty((n_signals, freq.shape[0]), sig.dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
        for i in range(n_signals):
            resp_i = resp[:, i if getresp else 0, :]
            output_i = output[i, :]
            calc_srs.forall(n_freq)(sig[:, i], sr, freq, ab_coeffs, resp_i, output_i)
    return (output.T, resp[:, :, resp_start:].T) if getresp else output.T
