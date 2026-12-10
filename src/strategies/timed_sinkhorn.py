def make_timed_sinkhorn(manifold: str, iterations: int):
    import jax
    import jax.numpy as jnp
    from ott.geometry import geometry
    from ott.problems.linear import linear_problem
    from ott.solvers.linear import sinkhorn
    from strategies.ot_geodesic_sphere_sd import _build_geodesic_cost_matrix_sphere
    from strategies.ot_geodesic_torus import _build_geodesic_cost_matrix as torus_cost
    from strategies.shared_matching import greedy_argmax_matching

    solver = sinkhorn.Sinkhorn(
        min_iterations=0,
        max_iterations=int(iterations),
        inner_iterations=10,
        threshold=0.0,
        lse_mode=True,
    )

    @jax.jit
    def solve(source, target, eps):
        cost = (
            _build_geodesic_cost_matrix_sphere(source, target)
            if manifold == "sphere"
            else torus_cost(source, target)
        )
        geom = geometry.Geometry(
            cost_matrix=cost,
            epsilon=eps,
            relative_epsilon=None if manifold == "sphere" else "mean",
        )
        output = solver(linear_problem.LinearProblem(geom))
        matching = greedy_argmax_matching(output.matrix).astype(jnp.int32)
        return matching, output.matrix, output.n_iters, output.converged, geom.epsilon

    return solve
