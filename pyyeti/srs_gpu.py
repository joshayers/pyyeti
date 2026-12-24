# -*- coding: utf-8 -*-
"""
Tools for calculating the shock response spectrum. Adapted and
enhanced from the Yeti version.
"""

import warnings
from functools import lru_cache
from math import ceil, cos, exp, pi, sin, sqrt
from typing import Callable, Literal
import cupy as cp
import cupy.typing as cpt
import numba
import numpy as np
import numpy.typing as npt
from numba_cuda_mlir import cuda
from numba_cuda_mlir.numba_cuda.core.errors import NumbaPerformanceWarning

# FIXME: We need the str/repr formatting used in Numpy < 1.14.
try:
    np.set_printoptions(legacy="1.13")
except TypeError:
    pass

# size of the circular buffer used for SRS response
# this should be a power of two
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


def _absacce_resp(icval: float, omega: float) -> float:
    """Response adjustment for absacce."""
    return icval


def _reldisp_resp(icval: float, omega: float) -> float:
    """Response adjustment for reldisp."""
    return -icval / (omega * omega)


def _pvelo_resp(icval: float, omega: float) -> float:
    """Response adjustment for pvelo."""
    return -icval / omega


def _pacce_resp(icval: float, omega: float) -> float:
    """Response adjustment for pacce."""
    return -icval


def _null_resp(icval: float, omega: float) -> float:
    """Response adjustment for relacce and relvelo (no adjustment needed)."""
    return 0.0


def _abs_peak(
    peak_i: float, next: float, cmpnsation: float, j: int, switch: bool
) -> tuple[float, float]:
    """Peak function for abs."""
    return (max(peak_i, abs(next)) if switch else peak_i), cmpnsation


def _poss_peak(
    peak_i: float, next: float, cmpnsation: float, j: int, switch: bool
) -> tuple[float, float]:
    """Peak function for poss and pos."""
    return (max(peak_i, next) if switch else peak_i), cmpnsation


def _negs_peak(
    peak_i: float, next: float, cmpnsation: float, j: int, switch: bool
) -> tuple[float, float]:
    """Peak function for negs and neg."""
    return (min(peak_i, next) if switch else peak_i), cmpnsation


def _meansquare_peak(
    peak_i: float, next: float, cmpnsation: float, j: int, switch: bool
) -> tuple[float, float]:
    """Peak function for rms."""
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


def _abs_post(peak_i: float) -> float:
    """Post function when peak is pos or neg."""
    return abs(peak_i)


def _sqrt_post(peak_i: float) -> float:
    """Post function when peak is rms."""
    return sqrt(peak_i)


def _null_post(peak_i: float) -> float:
    """Post function when peak is abs, poss, or negs."""
    return peak_i


@lru_cache(maxsize=64)
def _make_calc_srs(  # noqa: C901
    primary: bool,
    residual: bool,
    steady_ic: bool,
    resp_func: Literal["absacce", "reldisp", "pvelo", "pacce", "null"],
    peak: Literal["abs", "pos", "neg", "poss", "negs", "rms"],
    eqsine: bool,
    getresp: bool,
    proc_type: Literal["cpu", "gpu"],
) -> Callable[
    [
        npt.NDArray | cpt.ArrayLike,
        float,
        npt.NDArray | cpt.ArrayLike,
        npt.NDArray | cpt.ArrayLike,
        npt.NDArray | cpt.ArrayLike,
        npt.NDArray | cpt.ArrayLike,
        npt.NDArray | cpt.ArrayLike,
        npt.NDArray | cpt.ArrayLike,
    ],
    None,
]:
    """Create an SRS function with the specified envelope."""
    if proc_type == "cpu":
        device_func = numba.jit(fastmath=True)
        kernel_func = numba.jit(fastmath=True)
    else:  # proc_type == "gpu"
        device_func = cuda.jit(device=True, fastmath=True, inline=True)
        kernel_func = cuda.jit(fastmath=True)
    resp_func = device_func(
        {
            "reldisp": _reldisp_resp,
            "pvelo": _pvelo_resp,
            "absacce": _absacce_resp,
            "pacce": _pacce_resp,
            "null": _null_resp,
        }[resp_func]
    )
    peak_initial = {
        "abs": -np.inf,
        "pos": -np.inf,
        "neg": np.inf,
        "poss": -np.inf,
        "negs": np.inf,
        "rms": 0.0,
    }[peak]
    peak_func = device_func(
        {
            "abs": _abs_peak,
            "pos": _poss_peak,
            "neg": _negs_peak,
            "poss": _poss_peak,
            "negs": _negs_peak,
            "rms": _meansquare_peak,
        }[peak]
    )
    post_func = device_func(
        {
            "abs": _null_post,
            "pos": _abs_post,
            "neg": _abs_post,
            "poss": _null_post,
            "negs": _null_post,
            "rms": _sqrt_post,
        }[peak]
    )

    @device_func
    def srs_step(
        ab_coeffs: cpt.ArrayLike,
        buffer: cpt.ArrayLike,
        j: int,
        sig_jm0: float,
        sig_jm1: float,
        sig_jm2: float,
    ) -> float:
        """Calculate one time step of an SRS response."""
        jm0 = (j - 0) & (RESP_BUFFER_SIZE - 1)
        jm1 = (j - 1) & (RESP_BUFFER_SIZE - 1)
        jm2 = (j - 2) & (RESP_BUFFER_SIZE - 1)
        buf_jm1, buf_jm2 = buffer[jm1], buffer[jm2]
        a1, a2 = ab_coeffs[0], ab_coeffs[1]
        b0, b1, b2 = ab_coeffs[2], ab_coeffs[3], ab_coeffs[4]
        next = -a1 * buf_jm1 - a2 * buf_jm2 + b0 * sig_jm0 + b1 * sig_jm1 + b2 * sig_jm2
        buffer[jm0] = next
        return next

    @device_func
    def calc_srs_freq(
        sig, sr, freq, q, icvals, ab_coeffs, buffer, resp, output, i
    ) -> None:
        """Calculate an SRS for one signal and one frequency."""
        n_steps = sig.shape[0]
        ab_coeffs_i = ab_coeffs[i, :]
        buffer_i = buffer[i, :]
        buffer_i[:] = 0.0
        resp_i = resp[:, i]
        peak_i = sig.dtype.type(peak_initial)
        cmpnstion = sig.dtype.type(0.0)
        zero = sig.dtype.type(0.0)
        count = 0
        freq_i = freq[i]
        omega_i = 2.0 * pi * freq_i
        icval = icvals[0]
        resp_adj = sig.dtype.type(resp_func(icval, omega_i))

        # time step 0
        j = 0
        sig_jm0 = sig[j - 0] - icval
        sig_jm1 = zero
        sig_jm2 = zero
        j_adj = j + RESP_BUFFER_SIZE  # ensure (j-2) is positive in srs_step
        next = srs_step(ab_coeffs_i, buffer_i, j_adj, sig_jm0, sig_jm1, sig_jm2)
        next += resp_adj
        peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, primary)
        count = count + 1 if primary else count
        if getresp:
            resp_i[j] = next / q if eqsine else next

        # time step 1
        j = 1
        sig_jm0 = sig[j - 0] - icval
        sig_jm1 = sig[j - 1] - icval
        sig_jm2 = zero
        j_adj = j + RESP_BUFFER_SIZE  # ensure (j-2) is positive in srs_step
        next = srs_step(ab_coeffs_i, buffer_i, j_adj, sig_jm0, sig_jm1, sig_jm2)
        next += resp_adj
        peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, primary)
        count = count + 1 if primary else count
        if getresp:
            resp_i[j] = next / q if eqsine else next

        # time steps 2 through n_steps - 1
        for j in range(2, n_steps):
            sig_jm0 = sig[j - 0] - icval
            sig_jm1 = sig[j - 1] - icval
            sig_jm2 = sig[j - 2] - icval
            next = srs_step(ab_coeffs_i, buffer_i, j, sig_jm0, sig_jm1, sig_jm2)
            next += resp_adj
            peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, primary)
            count = count + 1 if primary else count
            if getresp:
                resp_i[j] = next / q if eqsine else next

        if freq_i == 0.0 or not residual:
            n_residual = 0
        else:
            n_residual = ceil(sr / freq_i)

        # assumed input value for residual response calculation
        sig_res = -icval if steady_ic else zero

        # time step n_steps
        if n_residual > 0:
            j = n_steps
            sig_jm0 = sig_res
            sig_jm1 = sig[j - 1] - icval
            sig_jm2 = sig[j - 2] - icval
            next = srs_step(ab_coeffs_i, buffer_i, j, sig_jm0, sig_jm1, sig_jm2)
            next += resp_adj
            peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, residual)
            count = count + 1 if residual else count
            if getresp:
                resp_i[j] = next / q if eqsine else next

        # time step n_steps + 1
        if n_residual > 1:
            j = n_steps + 1
            sig_jm0 = sig_res
            sig_jm1 = sig_res
            sig_jm2 = sig[j - 2] - icval
            next = srs_step(ab_coeffs_i, buffer_i, j, sig_jm0, sig_jm1, sig_jm2)
            next += resp_adj
            peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, residual)
            count = count + 1 if residual else count
            if getresp:
                resp_i[j] = next / q if eqsine else next

        # time step n_steps + 2 through n_steps + n_residual - 1
        for j in range(n_steps + 2, n_steps + n_residual):
            sig_jm0 = sig_res
            sig_jm1 = sig_res
            sig_jm2 = sig_res
            next = srs_step(ab_coeffs_i, buffer_i, j, sig_jm0, sig_jm1, sig_jm2)
            next += resp_adj
            peak_i, cmpnstion = peak_func(peak_i, next, cmpnstion, count, residual)
            count = count + 1 if residual else count
            if getresp:
                resp_i[j] = next / q if eqsine else next

        output[i] = post_func(peak_i) / q if eqsine else post_func(peak_i)

    if proc_type == "cpu":

        @kernel_func
        def calc_srs(
            sig: npt.NDArray,
            sr: float,
            freq: npt.NDArray,
            q: float,
            icvals: npt.NDArray,
            ab_coeffs: npt.NDArray,
            buffer: npt.NDArray,
            resp: npt.NDArray,
            output: npt.NDArray,
        ) -> None:
            """Calculate an SRS for one signal and multiple frequencies."""
            for i in range(freq.shape[0]):
                calc_srs_freq(
                    sig, sr, freq, q, icvals, ab_coeffs, buffer, resp, output, i
                )

    else:  # proc_type == "gpu"

        @kernel_func
        def calc_srs(
            sig: cpt.ArrayLike,
            sr: float,
            freq: cpt.ArrayLike,
            q: float,
            icvals: cpt.ArrayLike,
            ab_coeffs: cpt.ArrayLike,
            buffer: cpt.ArrayLike,
            resp: cpt.ArrayLike,
            output: cpt.ArrayLike,
        ) -> None:
            """Calculate an SRS for one signal and multiple frequencies."""
            i = cuda.grid(1)
            if i < freq.shape[0]:
                calc_srs_freq(
                    sig, sr, freq, q, icvals, ab_coeffs, buffer, resp, output, i
                )

    return calc_srs


def srs(
    sig: cpt.ArrayLike,
    sr: float,
    freq: cpt.ArrayLike,
    q: float,
    ic: Literal["zero", "mshift", "shift", "steady"],
    stype: Literal["absacce", "relacce", "reldisp", "relvelo", "pvelo", "pacce"],
    peak: Literal["abs", "pos", "neg", "poss", "negs", "rms"],
    eqsine: bool = False,
    time: Literal["primary", "residual", "total"] = "primary",
    getresp: bool = False,
) -> cpt.ArrayLike:
    one_dim = False
    if sig.ndim == 1:
        sig = sig[:, None]
        one_dim = True
    n_signals = sig.shape[1]
    n_freq = freq.shape[0]
    if ic == "zero":
        icvals = cp.zeros(n_signals, sig.dtype)
    elif ic == "mshift":
        icvals = sig.mean(axis=0)
    elif ic in ("shift", "steady"):
        icvals = sig[0, :]
    if ic in ("zero", "shift", "mshift"):
        resp_func = "null"
    else:  # ic == 'steady'
        resp_func = {
            "absacce": "absacce",
            "relacce": "null",
            "reldisp": "reldisp",
            "relvelo": "null",
            "pvelo": "pvelo",
            "pacce": "pacce",
        }[stype]
    coef_func = {
        "absacce": absacce,
        "relacce": relacce,
        "reldisp": reldisp,
        "relvelo": relvelo,
        "pvelo": pvelo,
        "pacce": pacce,
    }[stype]
    primary = time in ("primary", "total")
    residual = time in ("residual", "total")
    steady_ic = ic == "steady"
    sr = sig.dtype.type(sr)
    freq = freq.astype(sig.dtype)
    q = sig.dtype.type(q)
    zero = sig.dtype.type(0.0)
    one = sig.dtype.type(1.0)
    two_pi = sig.dtype.type(2.0 * pi)
    ab_coeffs = cp.empty((freq.shape[0], 5), sig.dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
        coef_func.forall(n_freq)(q, one / sr, two_pi * freq, ab_coeffs)
    if getresp:
        pv = (freq > zero).nonzero()[0]
        minf = freq[pv].min()
        residual_ncols = int(ceil(sr / minf)) if residual else 0
        resp_ncols = sig.shape[0] + residual_ncols
        resp_start = 0 if time in ("primary", "total") else sig.shape[0]
    else:
        resp_ncols = 0
    resp = cp.zeros((resp_ncols, n_signals, freq.shape[0]), sig.dtype, order="F")
    output = cp.empty((freq.shape[0], n_signals), sig.dtype, order="F")
    calc_srs = _make_calc_srs(
        primary, residual, steady_ic, resp_func, peak, eqsine, getresp, "gpu"
    )
    buffer = cp.empty((n_freq, RESP_BUFFER_SIZE), sig.dtype, order="C")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
        for i in range(n_signals):
            # pass icval as a length-1 array instead of a scalar (which doesn't compile)
            calc_srs.forall(n_freq)(
                sig[:, i],
                sr,
                freq,
                q,
                icvals[i : i + 1],
                ab_coeffs,
                buffer,
                resp[:, i, :],
                output[:, i],
            )
    output = output[:, 0] if one_dim else output
    return (output, resp[resp_start:, :, :]) if getresp else output
