# -*- coding: utf-8 -*-
"""
Tools for calculating the shock response spectrum. Adapted and
enhanced from the Yeti version.
"""

from math import cos, exp, sin, sqrt
import cupy.typing as cpt
import numpy as np
from numba_cuda_mlir import cuda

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
        E = exp(-zeta * wn * dT)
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
def srs_step(
    ab_coeffs: cpt.ArrayLike,
    resp: cpt.ArrayLike,
    j: int,
    sig_jm0: float,
    sig_jm1: float,
    sig_jm2: float,
) -> float:
    """One SRS step."""
    jm0 = (j - 0) % 4
    jm1 = (j - 1) % 4
    jm2 = (j - 2) % 4
    a1, a2 = ab_coeffs[0], ab_coeffs[1]
    b0, b1, b2 = ab_coeffs[2], ab_coeffs[3], ab_coeffs[4]
    next = -a1 * resp[jm1] - a2 * resp[jm2] + b0 * sig_jm0 + b1 * sig_jm1 + b2 * sig_jm2
    resp[jm0] = next
    return next


@cuda.jit(fastmath=True)
def apply_srs_noresp(
    sig: cpt.ArrayLike,
    wn: cpt.ArrayLike,
    ab_coeffs: cpt.ArrayLike,
    primary: bool,
    residual: bool,
    resp: cpt.ArrayLike,
    output: cpt.ArrayLike,
):
    """Apply the SRS."""
    i = cuda.grid(1)
    if i < wn.shape[0]:
        n_steps = sig.shape[0]
        resp_i = resp[i, :]
        resp_i[:] = 0.0
        ab_coeffs_i = ab_coeffs[i, :]
        primary_switch = 1.0 if primary else 0.0
        max_i = -np.inf

        # time step 0
        j = 0
        next = srs_step(ab_coeffs_i, resp_i, j, sig[j], sig[j], sig[j])
        max_i = max(max_i, abs(next) * primary_switch)

        # time step 1
        j = 1
        next = srs_step(ab_coeffs_i, resp_i, j, sig[j], sig[j - 1], sig[j - 1])
        max_i = max(max_i, abs(next) * primary_switch)

        # time steps 2 through n_steps - 1
        for j in range(2, n_steps):
            next = srs_step(ab_coeffs_i, resp_i, j, sig[j], sig[j - 1], sig[j - 2])
            max_i = max(max_i, abs(next) * primary_switch)

        output[i] = max_i


@cuda.jit(device=True, fastmath=True)
def absmeth(max_i: float, next: float) -> float:
    return max(max_i, abs(next))


def _posmeth(resp):
    return abs(resp.max(axis=0))


def _possmeth(resp):
    return resp.max(axis=0)


def _negmeth(resp):
    return abs(resp.min(axis=0))


def _negsmeth(resp):
    return resp.min(axis=0)


def _rmsmeth(resp):
    return np.sqrt((resp**2).mean(axis=0))
