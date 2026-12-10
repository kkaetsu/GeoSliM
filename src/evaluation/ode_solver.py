"""Simple-manifold ODE solver utilities.

Chen & Lipman 2023 separate evaluation into two regimes:

- Hypersphere / high-dimensional flat torus / SPD:
  adaptive ODE solving (`dopri5`) for NLL evaluation.
- General mesh geometries:
  fixed-step Euler with projection after every step.

See:
- `docs/arxiv_downloaded_tex/chen,flow_matching_on_general_geometries/main.tex`
  lines 1194-1199
- Reference repo
  `docs/repository/Flow_Matching_on_General_Geometries/manifm/model_pl.py`
  lines 497-517

This module intentionally serves the first regime only. Mesh evaluation keeps
its dedicated Euler+projx implementation in `evaluation/nll.py`.
"""

import jax
import jax.numpy as jnp


_NO_ARGS = object()


def solve_ode(
    vecfield_fn,
    y0: jnp.ndarray,
    args=_NO_ARGS,
    t0: float = 0.0,
    t1: float = 1.0,
    dt0: float | None = None,
    solver_type: str = "dopri5",
    rtol: float = 1e-5,
    atol: float = 1e-5,
    min_step: float | None = 1e-5,
    max_steps: int = 100_000,
) -> jnp.ndarray:
    """Integrate an ODE state from `t0` to `t1`.

    The state can be either the spatial variable alone or an augmented state
    such as `[x, logdetjac]`. This matches the reference FMOGG likelihood path
    where the augmented state is solved jointly with the data state.

    Args:
        vecfield_fn: Vector field `(t, y) -> dy/dt` or
            `(t, y, args) -> dy/dt` when `args` is provided.
        y0: Initial state.
        args: Optional JAX pytree passed dynamically into the ODE term. Use this
            for model parameters so repeated likelihood evaluations do not bake
            large arrays into XLA constants.
        t0: Start time.
        t1: End time.
        dt0: Initial step-size hint. If omitted, infer the sign from `t1 - t0`.
        solver_type: `"dopri5"` or `"euler"`.
        rtol: Relative tolerance for adaptive solvers.
        atol: Absolute tolerance for adaptive solvers.
        min_step: Minimum adaptive step size for `dopri5`. The Chen official
            repo calls torchdiffeq with `options={"min_step": 1e-5}` for
            sampling and exact log-likelihood evaluation.
        max_steps: Maximum number of internal adaptive solver steps. Kept
            explicit so stiff manifold vector fields fail with a descriptive
            message instead of silently depending on a library default.

    Returns:
        Final state at `t1`.
    """
    if dt0 is None:
        direction = 1.0 if t1 >= t0 else -1.0
        dt0 = 0.01 * direction

    if solver_type == "dopri5":
        return _solve_dopri5(
            vecfield_fn,
            y0,
            args,
            t0,
            t1,
            dt0,
            rtol=rtol,
            atol=atol,
            min_step=min_step,
            max_steps=max_steps,
        )
    if solver_type == "euler":
        return _solve_euler(vecfield_fn, y0, args, t0, t1, dt0)
    raise ValueError(f"Unknown solver_type: {solver_type}")


def solve_ode_backward(
    vecfield_fn,
    x1: jnp.ndarray,
    args=_NO_ARGS,
    t0: float = 1.0,
    t1: float = 0.0,
    dt0: float = -0.01,
    solver_type: str = "dopri5",
    rtol: float = 1e-5,
    atol: float = 1e-5,
    min_step: float | None = 1e-5,
    max_steps: int = 100_000,
) -> jnp.ndarray:
    """Backward-compatibility wrapper for backward integration."""
    return solve_ode(
        vecfield_fn,
        x1,
        args=args,
        t0=t0,
        t1=t1,
        dt0=dt0,
        solver_type=solver_type,
        rtol=rtol,
        atol=atol,
        min_step=min_step,
        max_steps=max_steps,
    )


def _solve_dopri5(
    vecfield_fn,
    y0,
    ode_args,
    t0,
    t1,
    dt0,
    *,
    rtol: float,
    atol: float,
    min_step: float | None,
    max_steps: int,
):
    """diffrax Dopri5による高精度ODE積分.

    Chen & Lipman 2023 use adaptive `dopri5` for hypersphere and high-dimensional
    flat torus evaluation; the tolerances are manifold-dependent and therefore
    are passed in explicitly by the caller.
    """
    try:
        import diffrax

        def vector_field(t, y, diffrax_args):
            if ode_args is _NO_ARGS:
                return vecfield_fn(t, y)
            return vecfield_fn(t, y, diffrax_args)

        term = diffrax.ODETerm(vector_field)
        solver = diffrax.Dopri5()
        stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol, dtmin=min_step)

        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0=t0,
            t1=t1,
            dt0=dt0,
            y0=y0,
            args=None if ode_args is _NO_ARGS else ode_args,
            stepsize_controller=stepsize_controller,
            saveat=diffrax.SaveAt(t1=True),
            max_steps=max_steps,
        )
        return sol.ys[0]
    except ImportError as exc:
        # Fail fast: this simple-manifold path is specifically meant to match
        # the Chen-Lipman adaptive `dopri5` evaluation regime. Silently falling
        # back to Euler would change the algorithm while still looking "valid",
        # which is dangerous for experiment interpretation.
        raise ImportError(
            "diffrax is required for the simple-manifold dopri5 evaluation path. "
            "Install diffrax or explicitly request solver_type='euler' in a code "
            "path that is meant to use Euler."
        ) from exc


def _solve_euler(vecfield_fn, y0, ode_args, t0, t1, dt0):
    """Euler法によるODE積分（フォールバック）."""
    num_steps = max(1, int(abs((t1 - t0) / dt0)))
    ts = jnp.linspace(t0, t1, num_steps + 1)

    def step_fn(y, i):
        t = ts[i]
        dt = ts[i + 1] - ts[i]
        if ode_args is _NO_ARGS:
            dy = vecfield_fn(t, y)
        else:
            dy = vecfield_fn(t, y, ode_args)
        return y + dt * dy, None

    y1, _ = jax.lax.scan(step_fn, y0, jnp.arange(num_steps))
    return y1
