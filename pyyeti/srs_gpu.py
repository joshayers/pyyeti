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

RESP_BUFFER_SIZE = 4


@cuda.jit(fastmath=True)
def absacce(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get absolute acceleration
    digital filter coefficients. Returns (b, a) for use in
    :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    zero = ab_coeff.dtype.type(0.0)
    one = ab_coeff.dtype.type(1.0)
    two = ab_coeff.dtype.type(2.0)
    if tid < wn.shape[0]:
        zeta = one / two / Q
        sqz = sqrt(one - zeta * zeta)
        wd = wn[tid] * sqz
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -two * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0.0:
            ab_coeff[tid, 2] = zero
            ab_coeff[tid, 3] = zero
            ab_coeff[tid, 4] = zero
        else:
            S = E * sin(B)
            Sb = S / B
            ab_coeff[tid, 2] = one - Sb
            ab_coeff[tid, 3] = two * (Sb - C)
            ab_coeff[tid, 4] = E2 - Sb


@cuda.jit(fastmath=True)
def relacce(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get relative acceleration
    digital filter coefficients. Returns (b, a) for use in
    :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    one = ab_coeff.dtype.type(1.0)
    two = ab_coeff.dtype.type(2.0)
    if tid < wn.shape[0]:
        zeta = one / two / Q
        sqz = sqrt(one - zeta * zeta)
        wd = wn[tid] * sqz
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -two * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0.0:
            ab_coeff[tid, 2] = -one
            ab_coeff[tid, 3] = two
            ab_coeff[tid, 4] = -one
        else:
            S = E * sin(B)
            Sb = S / B
            ab_coeff[tid, 2] = -one * Sb
            ab_coeff[tid, 3] = two * Sb
            ab_coeff[tid, 4] = -one * Sb


@cuda.jit(fastmath=True)
def reldisp(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get relative displacement
    digital filter coefficients. Returns (b, a) for use in
    :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    one = ab_coeff.dtype.type(1.0)
    two = ab_coeff.dtype.type(2.0)
    if tid < wn.shape[0]:
        zeta = one / two / Q
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        sqz = sqrt(one - zeta * zeta)
        wd = wn[tid] * sqz
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -two * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0:
            # See notes above for the derivation of these coefficients:
            F = dT * dT / 6.0
            ab_coeff[tid, 2] = -one * F
            ab_coeff[tid, 3] = -4.0 * F
            ab_coeff[tid, 4] = -one * F
        else:
            S = E * sin(B)
            f = dT * wn[tid] * wn[tid] * wn[tid]
            q = (two * zeta * zeta - one) / sqz
            two_q_s = two * q * S
            ab_coeff[tid, 2] = ((one - C) / Q - q * S - wn[tid] * dT) / f
            ab_coeff[tid, 3] = (two * C * wn[tid] * dT - (one - E2) / Q + two_q_s) / f
            ab_coeff[tid, 4] = (-E2 * (wn[tid] * dT + one / Q) + C / Q - q * S) / f


@cuda.jit(fastmath=True)
def pvelo(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get pseudo-velocity
    (relative displacement * omega) digital filter coefficients.
    Returns (b, a) for use in :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    zero = ab_coeff.dtype.type(0.0)
    one = ab_coeff.dtype.type(1.0)
    two = ab_coeff.dtype.type(2.0)
    if tid < wn.shape[0]:
        zeta = one / two / Q
        sqz = sqrt(one - zeta * zeta)
        wd = wn[tid] * sqz
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -two * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0:
            ab_coeff[tid, 2] = zero
            ab_coeff[tid, 3] = zero
            ab_coeff[tid, 4] = zero
        else:
            S = E * sin(B)
            f = dT * wn[tid] * wn[tid]
            q = (two * zeta * zeta - one) / sqz
            two_q_s = two * q * S
            ab_coeff[tid, 2] = ((one - C) / Q - q * S - wn[tid] * dT) / f
            ab_coeff[tid, 3] = (two * C * wn[tid] * dT - (one - E2) / Q + two_q_s) / f
            ab_coeff[tid, 4] = (-E2 * (wn[tid] * dT + one / Q) + C / Q - q * S) / f


@cuda.jit(fastmath=True)
def pacce(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get pseudo-acceleration
    (relative displacement * omega^2) digital filter coefficients.
    Returns (b, a) for use in :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    zero = ab_coeff.dtype.type(0.0)
    one = ab_coeff.dtype.type(1.0)
    two = ab_coeff.dtype.type(2.0)
    if tid < wn.shape[0]:
        zeta = one / two / Q
        sqz = sqrt(one - zeta * zeta)
        wd = wn[tid] * sqz
        E = exp(-zeta * wn[tid] * dT)
        E2 = E * E
        B = dT * wd
        C = E * cos(B)
        ab_coeff[tid, 0] = -two * C
        ab_coeff[tid, 1] = E2
        if wn[tid] == 0:
            ab_coeff[tid, 2] = zero
            ab_coeff[tid, 3] = zero
            ab_coeff[tid, 4] = zero
        else:
            S = E * sin(B)
            f = dT * wn[tid]
            q = (two * zeta * zeta - 1) / sqz
            two_q_s = two * q * S
            ab_coeff[tid, 2] = ((one - C) / Q - q * S - wn[tid] * dT) / f
            ab_coeff[tid, 3] = (two * C * wn[tid] * dT - (one - E2) / Q + two_q_s) / f
            ab_coeff[tid, 4] = (-E2 * (wn[tid] * dT + one / Q) + C / Q - q * S) / f


@cuda.jit(fastmath=True)
def relvelo(Q: float, dT: float, wn: cpt.ArrayLike, ab_coeff: cpt.ArrayLike):
    """
    Utility routine used by :func:`srs` to get relative velocity
    digital filter coefficients. Returns (b, a) for use in
    :func:`scipy.signal.lfilter`.
    """
    tid = cuda.grid(1)
    zero = ab_coeff.dtype.type(0.0)
    one = ab_coeff.dtype.type(1.0)
    two = ab_coeff.dtype.type(2.0)
    if tid < wn.shape[0]:
        if wn[tid] == 0.0:  # original implementation only has two coeffs ########
            ab_coeff[tid, 0] = -one
            ab_coeff[tid, 1] = zero
            ab_coeff[tid, 2] = -dT / two
            ab_coeff[tid, 3] = -dT / two
            ab_coeff[tid, 4] = zero
        else:
            zeta = one / two / Q
            sqz = sqrt(one - zeta * zeta)
            wd = wn[tid] * sqz
            E = exp(-zeta * wn[tid] * dT)
            E2 = E * E
            B = dT * wd
            C = E * cos(B)
            S = E * sin(B)
            Sz = S * zeta / sqz
            f = dT * wn[tid] * wn[tid]
            ab_coeff[tid, 0] = -two * C
            ab_coeff[tid, 1] = E2
            ab_coeff[tid, 2] = (C + Sz - one) / f
            ab_coeff[tid, 3] = (one - E2 - two * Sz) / f
            ab_coeff[tid, 4] = (E2 + Sz - C) / f


@cuda.jit(device=True, fastmath=True)
def _index_getresp_true(index: int) -> int:
    return index


@cuda.jit(device=True, fastmath=True)
def _index_getresp_false(index: int) -> int:
    return index % RESP_BUFFER_SIZE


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
    peak_initial = {
        "abs": -np.inf,
        "pos": -np.inf,
        "neg": np.inf,
        "poss": -np.inf,
        "negs": np.inf,
        "rms": 0.0,
    }[peak]
    peak_func = {
        "abs": _absmeth,
        "pos": _possmeth,
        "neg": _negsmeth,
        "poss": _possmeth,
        "negs": _negsmeth,
        "rms": _meansquaremeth,
    }[peak]
    post_func = {
        "abs": _nullpost,
        "pos": _abspost,
        "neg": _abspost,
        "poss": _nullpost,
        "negs": _nullpost,
        "rms": _sqrtpost,
    }[peak]
    index_func = _index_getresp_true if getresp else _index_getresp_false

    @cuda.jit(device=True, fastmath=True)
    def srs_step(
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
        rsp_jm1, rsp_jm2 = resp[jm1], resp[jm2]
        a1, a2 = ab_coeffs[0], ab_coeffs[1]
        b0, b1, b2 = ab_coeffs[2], ab_coeffs[3], ab_coeffs[4]
        next = -a1 * rsp_jm1 - a2 * rsp_jm2 + b0 * sig_jm0 + b1 * sig_jm1 + b2 * sig_jm2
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
            resp_i[:RESP_BUFFER_SIZE] = 0.0
            ab_coeffs_i = ab_coeffs[i, :]
            peak_i = sig.dtype.type(peak_initial)
            cmpnstion = sig.dtype.type(0.0)
            zero = sig.dtype.type(0.0)
            count = 0

            # time step 0
            j = 0
            next = srs_step(ab_coeffs_i, resp_i, j, sig[j], zero, zero)
            peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, primary)
            count = count + 1 if primary else count

            # time step 1
            j = 1
            next = srs_step(ab_coeffs_i, resp_i, j, sig[j], sig[j - 1], zero)
            peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, primary)
            count = count + 1 if primary else count

            # time steps 2 through n_steps - 1
            for j in range(2, n_steps):
                next = srs_step(ab_coeffs_i, resp_i, j, sig[j], sig[j - 1], sig[j - 2])
                peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, primary)
                count = count + 1 if primary else count

            freq_i = freq[i]
            if freq_i == 0.0 or not residual:
                n_residual = 0
            else:
                n_residual = ceil(sr / freq_i)

            # time step n_steps
            if n_residual > 0:
                j = n_steps
                next = srs_step(ab_coeffs_i, resp_i, j, zero, sig[j - 1], sig[j - 2])
                peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, residual)
                count = count + 1 if residual else count

            # time step n_steps + 1
            if n_residual > 1:
                j = n_steps + 1
                next = srs_step(ab_coeffs_i, resp_i, j, zero, zero, sig[j - 2])
                peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, residual)
                count = count + 1 if residual else count

            # time step n_steps + 2 through n_steps + n_residual - 1
            for j in range(n_steps + 2, n_steps + n_residual):
                next = srs_step(ab_coeffs_i, resp_i, j, zero, zero, zero)
                peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, residual)
                count = count + 1 if residual else count

            output[i] = post_func(peak_i)

    return calc_srs


@cuda.jit(device=True, fastmath=True)
def _absmeth(
    peak_i: float, next: float, cmpnsation: float, j: int, switch: bool
) -> tuple[float, float]:
    return (max(peak_i, abs(next)) if switch else peak_i), cmpnsation


@cuda.jit(device=True, fastmath=True)
def _possmeth(
    peak_i: float, next: float, cmpnsation: float, j: int, switch: bool
) -> tuple[float, float]:
    return (max(peak_i, next) if switch else peak_i), cmpnsation


@cuda.jit(device=True, fastmath=True)
def _negsmeth(
    peak_i: float, next: float, cmpnsation: float, j: int, switch: bool
) -> tuple[float, float]:
    return (min(peak_i, next) if switch else peak_i), cmpnsation


@cuda.jit(device=True, fastmath=True)
def _meansquaremeth(
    peak_i: float, next: float, cmpnsation: float, j: int, switch: bool
) -> tuple[float, float]:
    if not switch:
        return peak_i, cmpnsation
    # running mean-square using Kahan summation
    count = j + 1
    next2 = next * next
    delta = (next2 - peak_i) / count
    y = delta - cmpnsation
    t = peak_i + y
    cmpnsation = (t - peak_i) - y
    peak_i = t
    return peak_i, cmpnsation


@cuda.jit(device=True, fastmath=True)
def _abspost(peak_i: float) -> float:
    return abs(peak_i)


@cuda.jit(device=True, fastmath=True)
def _sqrtpost(peak_i: float) -> float:
    return sqrt(peak_i)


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
    coeffunc = {
        "absacce": absacce,
        "relacce": relacce,
        "reldisp": reldisp,
        "pvelo": pvelo,
        "pacce": pacce,
    }[stype]
    sr = sig.dtype.type(sr)
    freq = freq.astype(sig.dtype)
    q = sig.dtype.type(q)
    zero = sig.dtype.type(0.0)
    one = sig.dtype.type(1.0)
    two_pi = sig.dtype.type(2.0 * pi)
    ab_coeffs = cp.empty((freq.shape[0], 5), sig.dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
        coeffunc.forall(n_freq)(q, one / sr, two_pi * freq, ab_coeffs)
    if getresp:
        pv = (freq > zero).nonzero()[0]
        minf = freq[pv].min()
        residual_ncols = int(ceil(sr / minf)) if residual else 0
        resp_ncols = sig.shape[0] + residual_ncols
        resp_start = 0 if time in ("primary", "total") else sig.shape[0]
        resp = cp.zeros((freq.shape[0], n_signals, resp_ncols), sig.dtype)
    else:
        resp_ncols = RESP_BUFFER_SIZE
        resp = cp.empty((freq.shape[0], 1, resp_ncols), sig.dtype)
    output = cp.empty((n_signals, freq.shape[0]), sig.dtype)
    calc_srs = _make_calc_srs(primary, residual, peak, getresp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
        for i in range(n_signals):
            resp_i = resp[:, i if getresp else 0, :]
            output_i = output[i, :]
            calc_srs.forall(n_freq)(sig[:, i], sr, freq, ab_coeffs, resp_i, output_i)
    return (output.T, resp[:, :, resp_start:].T) if getresp else output.T
