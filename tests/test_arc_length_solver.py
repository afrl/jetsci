"""Unit and buckling/snap-back physics tests for jetsci.jax_newton_raph.arc_length."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jetsci.jax_linear import solve_direct
from jetsci.jax_newton_raph import (
    ArcLengthConfig,
    ArcLengthPath,
    ArcLengthStepInfo,
    arc_length_solve,
    arc_length_step,
)


def _make_von_mises_truss():
    """2-DOF Von Mises shallow arch with exact snap-through and restiffening.

    Apex node initially at (0, h), two hinged supports at (-a, 0) and (+a, 0) with
    a soft horizontal spring k_x to keep x-DOF active and coupled. Vertical downward
    displacement w = -u_y exhibits a classic cubic-like snap-through load-deflection curve:
        lam_peak > 0 -> unstable softening branch (d(lam)/dw < 0, lam goes negative)
        -> second limit point (lam_min < 0) -> restiffening inverted arch (lam > 0).
    """
    a = 1.0
    h = 0.25
    L0 = float(np.hypot(a, h))
    anchors = jnp.array([[-a, 0.0], [a, 0.0]], dtype=jnp.float64)
    x_init = jnp.array([0.0, h], dtype=jnp.float64)
    f_ref = jnp.array([0.0, -1.0], dtype=jnp.float64)  # downward vertical load

    def energy_int(u: jax.Array, params: jax.Array) -> jax.Array:
        EA, k_lat = params[0], params[1]
        pos = x_init + u
        dx = pos[None, :] - anchors
        L_sq = jnp.sum(dx * dx, axis=-1)
        eps = 0.5 * (L_sq - L0 * L0) / (L0 * L0)
        e_bars = jnp.sum(0.5 * EA * L0 * eps * eps)
        e_lat = 0.5 * k_lat * u[0] * u[0]
        return e_bars + e_lat

    f_int_fn = jax.grad(energy_int, argnums=0)

    def residual_fn(u: jax.Array, lam: jax.Array, params: jax.Array) -> jax.Array:
        return f_int_fn(u, params) - lam * f_ref

    jac_u_fn = jax.jacfwd(residual_fn, argnums=0)

    def tangent_solve_fn(u, lam, params, rhs, *, transpose: bool = False):
        K = jac_u_fn(u, lam, params)
        return solve_direct(K.T if transpose else K, rhs, symmetric=True)

    return residual_fn, tangent_solve_fn, h


@pytest.mark.parametrize(
    "method,psi",
    [
        ("crisfield", 0.0),
        ("crisfield", 0.15),
        ("riks", 0.0),
        ("riks", 0.15),
    ],
)
def test_arc_length_von_mises_snap_through_crisfield_and_riks(method: str, psi: float):
    """Trace full Von Mises arch snap-through across BOTH limit points (positive -> negative -> positive lam)."""
    residual_fn, tangent_solve_fn, h = _make_von_mises_truss()
    params = jnp.array([100.0, 5.0], dtype=jnp.float64)
    u0 = jnp.zeros((2,), dtype=jnp.float64)

    cfg = ArcLengthConfig(
        method=method,
        psi=psi,
        max_iter=20,
        rtol=1e-11,
        atol=1e-11,
        ds_min=1e-4,
        ds_max=0.06,
        desired_iter=4,
    )
    path = arc_length_solve(
        residual_fn,
        tangent_solve_fn,
        u0,
        lam0=0.0,
        ds_init=0.04,
        n_steps=25,
        params=params,
        config=cfg,
        symmetric=True,
    )

    assert isinstance(path, ArcLengthPath)
    assert path.converged, f"Path failed ({method}, psi={psi}): {path.stopped_reason}"
    assert path.u_history.shape[0] == 26
    assert path.lam_history.shape == (26,)

    w_hist = -np.asarray(path.u_history[:, 1])  # downward apex deflection
    lam_hist = np.asarray(path.lam_history)

    # Confirm monotonic progression past inverted arch (w > 2*h = 0.5)
    assert w_hist[-1] > 2.2 * h
    assert np.all(np.diff(w_hist) > 0.0)

    # Confirm we traversed the snap-through fold (lam > 0 -> lam < 0 -> lam > 0)
    idx_valley = int(np.argmin(lam_hist))
    assert idx_valley >= 2
    idx_peak = int(np.argmax(lam_hist[:idx_valley]))
    assert lam_hist[idx_peak] > 0.4
    assert lam_hist[idx_valley] < -0.4
    assert idx_valley > idx_peak
    assert lam_hist[-1] > 0.4

    # Every converged point on the path satisfies R(u, lam) = 0 tightly
    res_norms = [
        float(jnp.linalg.norm(residual_fn(path.u_history[k], path.lam_history[k], params)))
        for k in range(path.u_history.shape[0])
    ]
    assert max(res_norms) < 1e-9


def test_arc_length_snap_back_softening_curve():
    """2-DOF softening element in series with compliant elastic spring exhibiting true snap-back
    (both load lam AND loaded-end displacement u2 reverse direction along the unstable branch!).
    """
    # Internal node u1 connected to ground via snap-through cubic spring: f1(u1) = u1 - 3 u1^2 + 2 u1^3
    # (peak at u1 ~ 0.21, softening for u1 in (0.21, 0.79) with min slope f1'(0.5) = -0.5).
    # Loaded end u2 connected to u1 via compliant spring k_s = 0.35 < |min slope| = 0.5,
    # which produces a genuine snap-back in (u2, lam): du2/du1 = 1 + f1'(u1)/k_s < 0!
    k_s = 0.35

    def residual_fn(u: jax.Array, lam: jax.Array, _p: Any) -> jax.Array:
        u1, u2 = u[0], u[1]
        f1 = u1 - 3.0 * u1 * u1 + 2.0 * (u1**3)
        f_spring = k_s * (u2 - u1)
        return jnp.array([f1 - f_spring, f_spring - lam], dtype=u.dtype)

    jac_u = jax.jacfwd(residual_fn, argnums=0)

    def tangent_solve_fn(u, lam, p, rhs, *, transpose: bool = False):
        K = jac_u(u, lam, p)
        return solve_direct(K.T if transpose else K, rhs, symmetric=True)

    cfg = ArcLengthConfig(
        method="crisfield",
        psi=0.0,
        max_iter=20,
        rtol=1e-11,
        atol=1e-11,
        ds_min=1e-4,
        ds_max=0.06,
    )
    path = arc_length_solve(
        residual_fn,
        tangent_solve_fn,
        jnp.zeros((2,), dtype=jnp.float64),
        lam0=0.0,
        ds_init=0.05,
        n_steps=45,
        config=cfg,
        symmetric=True,
    )
    assert path.converged
    u1_hist = np.asarray(path.u_history[:, 0])
    u2_hist = np.asarray(path.u_history[:, 1])
    lam_hist = np.asarray(path.lam_history)

    # Confirm genuine snap-back: u2 increases, then DECREASES (du2 < 0), then increases again!
    du2 = np.diff(u2_hist)
    assert np.any(du2 > 0.0) and np.any(du2 < -1e-3), "Expected genuine snap-back (negative du2)"
    # Confirm load lam also snaps down and recovers
    assert np.max(lam_hist) > 0.08 and np.min(lam_hist) < -0.08
    assert u1_hist[-1] > 1.0

    res_norms = [
        float(jnp.linalg.norm(residual_fn(path.u_history[k], path.lam_history[k], None)))
        for k in range(path.u_history.shape[0])
    ]
    assert max(res_norms) < 1e-9


def test_arc_length_step_exact_ift_jacfwd_and_grad_sym_and_nonsym():
    """Verify exact bordered IFT sensitivities through arc_length_step (both symmetric &
    non-symmetric tangents, single-step & 2-step chained differentiation) vs finite differences.
    """
    residual_fn, tangent_solve_fn, _ = _make_von_mises_truss()
    params = jnp.array([100.0, 5.0], dtype=jnp.float64)
    u0 = jnp.zeros((2,), dtype=jnp.float64)
    lam0 = jnp.asarray(0.0, dtype=jnp.float64)
    ds = jnp.asarray(0.08, dtype=jnp.float64)
    cfg = ArcLengthConfig(method="crisfield", psi=0.2, max_iter=20, rtol=1e-12, atol=1e-12)

    @jax.jit
    def two_step_chain(p, ds_val):
        u1, l1, info1 = arc_length_step(
            residual_fn, tangent_solve_fn, u0, lam0, ds_val, p, cfg, symmetric=True
        )
        u2, l2, info2 = arc_length_step(
            residual_fn,
            tangent_solve_fn,
            u1,
            l1,
            ds_val,
            p,
            cfg,
            du_prev=u1 - u0,
            dlam_prev=l1 - lam0,
            symmetric=True,
        )
        return jnp.concatenate([u2, jnp.array([l2])]), (info1, info2)

    y_ref, (i1, i2) = two_step_chain(params, ds)
    assert isinstance(i1, ArcLengthStepInfo)
    assert bool(i1.converged) and bool(i2.converged)

    # Central finite differences w.r.t. params and ds
    eps = 1e-6
    jac_p_fd = np.zeros((3, 2), dtype=np.float64)
    for j in range(2):
        ej = jnp.zeros(2, dtype=jnp.float64).at[j].set(eps)
        jac_p_fd[:, j] = np.asarray((two_step_chain(params + ej, ds)[0] - two_step_chain(params - ej, ds)[0]) / (2.0 * eps))
    dy_dds_fd = np.asarray((two_step_chain(params, ds + eps)[0] - two_step_chain(params, ds - eps)[0]) / (2.0 * eps))

    # Forward-mode AD (jacfwd)
    jac_p_fwd = np.asarray(jax.jacfwd(lambda p: two_step_chain(p, ds)[0])(params))
    dy_dds_fwd = np.asarray(jax.jacfwd(lambda d: two_step_chain(params, d)[0])(ds))
    np.testing.assert_allclose(jac_p_fwd, jac_p_fd, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(dy_dds_fwd, dy_dds_fd, rtol=1e-7, atol=1e-8)

    # Reverse-mode AD (jax.grad)
    w = jnp.array([0.7, -1.3, 2.1], dtype=jnp.float64)
    grad_p_rev, grad_ds_rev = jax.grad(lambda p, d: jnp.dot(w, two_step_chain(p, d)[0]), argnums=(0, 1))(params, ds)
    np.testing.assert_allclose(np.asarray(grad_p_rev), np.asarray(w) @ jac_p_fd, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(float(grad_ds_rev), float(np.asarray(w) @ dy_dds_fd), rtol=1e-7, atol=1e-8)

    # Non-symmetric residual (follower-load style asymmetric coupling, symmetric=False)
    def res_ns(u: jax.Array, lam: jax.Array, p: jax.Array) -> jax.Array:
        u1, u2 = u[0], u[1]
        return jnp.array(
            [
                p[0] * u1 + 0.4 * u2 + 0.8 * u1**3 - lam * (1.0 + 0.1 * u2),
                -0.3 * u1 + p[1] * u2 + 0.5 * u2**3 - lam * 0.5,
            ],
            dtype=u.dtype,
        )

    jac_ns = jax.jacfwd(res_ns, argnums=0)

    def tsolve_ns(u, lam, p, rhs, *, transpose: bool = False):
        K = jac_ns(u, lam, p)
        return solve_direct(K.T if transpose else K, rhs, symmetric=False)

    p_ns = jnp.array([3.5, 4.2], dtype=jnp.float64)

    @jax.jit
    def step_ns(p):
        u_s, l_s, _ = arc_length_step(
            res_ns, tsolve_ns, u0, lam0, jnp.asarray(0.2, dtype=jnp.float64), p, cfg, symmetric=False
        )
        return jnp.concatenate([u_s, jnp.array([l_s])])

    jac_ns_fd = np.zeros((3, 2), dtype=np.float64)
    for j in range(2):
        ej = jnp.zeros(2, dtype=jnp.float64).at[j].set(eps)
        jac_ns_fd[:, j] = np.asarray((step_ns(p_ns + ej) - step_ns(p_ns - ej)) / (2.0 * eps))

    np.testing.assert_allclose(np.asarray(jax.jacfwd(step_ns)(p_ns)), jac_ns_fd, rtol=1e-7, atol=1e-8)
    grad_ns = np.asarray(jax.grad(lambda p: jnp.dot(w, step_ns(p)))(p_ns))
    np.testing.assert_allclose(grad_ns, np.asarray(w) @ jac_ns_fd, rtol=1e-7, atol=1e-8)


def test_arc_length_validation_and_stopping_criteria():
    with pytest.raises(ValueError, match="method"):
        ArcLengthConfig(method="invalid")
    with pytest.raises(ValueError, match="psi"):
        ArcLengthConfig(psi=-0.1)
    with pytest.raises(ValueError, match="max_iter"):
        ArcLengthConfig(max_iter=0)
    with pytest.raises(ValueError, match="ds_min"):
        ArcLengthConfig(ds_min=0.0)
    with pytest.raises(ValueError, match="ds_max"):
        ArcLengthConfig(ds_min=0.5, ds_max=0.1)
    with pytest.raises(ValueError, match="cutback_factor"):
        ArcLengthConfig(cutback_factor=1.0)

    residual_fn, tangent_solve_fn, _ = _make_von_mises_truss()
    params = jnp.array([100.0, 5.0], dtype=jnp.float64)
    u0 = jnp.zeros((2,), dtype=jnp.float64)

    with pytest.raises(ValueError, match="ds > 0"):
        arc_length_step(residual_fn, tangent_solve_fn, u0, 0.0, 0.0, params)
    with pytest.raises(ValueError, match="1D vector"):
        arc_length_step(residual_fn, tangent_solve_fn, jnp.zeros((2, 2)), 0.0, 0.1, params)

    # lam_target early termination
    path_target = arc_length_solve(
        residual_fn,
        tangent_solve_fn,
        u0,
        lam0=0.0,
        ds_init=0.03,
        n_steps=40,
        params=params,
        lam_target=0.3,
        symmetric=True,
    )
    assert path_target.converged
    assert path_target.stopped_reason == "lam_target"
    assert float(path_target.lam_history[-1]) >= 0.3
