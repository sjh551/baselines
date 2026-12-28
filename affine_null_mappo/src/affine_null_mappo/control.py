"""Fixed nominal affine basis, cover selection and optional coefficient QP."""
from itertools import combinations

import numpy as np
from robot_rl.controllers.formation import AffineFormation


def minimum_covers(formation):
    """Exact offline search for this seven-node graph only."""
    for size in range(3, formation.n_agents + 1):
        covers = [ids for ids in combinations(range(formation.n_agents), size)
                  if all(i in ids or j in ids for i, j in formation.edges)
                  and np.linalg.matrix_rank(np.c_[formation.nominal[list(ids)], np.ones(size)]) == 3]
        if covers:
            return covers
    raise ValueError("Nominal formation has no planar affine span.")


def ordered_formation(ids):
    f = AffineFormation()
    n = f.n_agents
    k = len(ids)
    if len(set(ids)) != k or not set(ids) <= set(range(n)) or k < 3:
        raise ValueError("Expected distinct zero-based leader IDs.")
    if not all(i in ids or j in ids for i, j in f.edges):
        raise ValueError("Uncovered follower edge.")
    order = list(ids) + [i for i in range(n) if i not in ids]
    f.n_leaders = k
    f.nominal = f.nominal[order]
    if np.linalg.matrix_rank(np.c_[f.nominal[:k], np.ones(k)]) != 3:
        raise ValueError("Leaders must span the plane.")
    f.edges = tuple((order.index(i), order.index(j)) for i, j in f.edges)
    f.omega = f.omega[np.ix_(order, order)]
    q = f.omega[k:, k:]
    if np.any(q != np.diag(np.diag(q))) or np.any(np.diag(q) <= 0):
        raise ValueError("Expected positive diagonal follower block.")
    f.follower_map = -f.omega[k:, :k] / np.diag(q)[:, None]
    return f, order


def basis(nominal):
    # Bound the magnitude of the linear part independently of template units.
    xy = nominal / np.linalg.norm(nominal, axis=1).max()
    return np.kron(np.c_[xy, np.ones(len(xy))], np.eye(2))


def common_limit(alpha, matrix, limits):
    speeds = np.linalg.norm((matrix @ alpha).reshape(-1, 2), axis=1)
    return alpha / max(1., np.max(speeds / limits))


def project(alpha, matrix, bias, limits, context, cbf):
    """Project all velocity constraints onto six coefficients and one CBF slack."""
    import osqp
    from scipy import sparse

    rows = context.rows @ matrix
    bounds = context.bounds - context.rows @ bias
    violation = np.max(rows @ alpha - bounds, initial=0.)
    speed = cbf._speed_rows
    cap = np.repeat(limits, cbf.speed_faces) * np.cos(np.pi / cbf.speed_faces) - speed @ bias
    speed_rows = speed @ matrix
    failed = False
    result = alpha
    if violation > 0 or np.any(speed_rows @ alpha > cap):
        constraints = np.vstack((np.c_[rows, -np.ones(len(rows))],
                                 np.c_[speed_rows, np.zeros(len(cap))],
                                 np.r_[np.zeros(6), -1.]))
        upper = np.r_[bounds, cap, 0.]
        solver = osqp.OSQP()
        solver.setup(P=sparse.diags([1.] * 6 + [cbf.slack_weight], format="csc"),
                     q=np.r_[-alpha, 0.], A=sparse.csc_matrix(constraints),
                     l=np.full_like(upper, -np.inf), u=upper,
                     eps_abs=1e-6, eps_rel=1e-6, verbose=False)
        solution = solver.solve()
        failed = solution.info.status != "solved" or not np.all(np.isfinite(solution.x))
        result = np.zeros(6) if failed else solution.x[:6]
    return result, dict(cbf_nominal_violation=float(violation),
                        cbf_correction=float(np.linalg.norm(result - alpha)),
                        cbf_slack=float(np.max(rows @ result - bounds, initial=0.)),
                        cbf_solver_failed=failed)
