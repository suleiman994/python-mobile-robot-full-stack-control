import itertools
import numpy as np


def solve_weighted_qp_active_set(z0, W, A, b, tol=1e-9):
    """
    Small convex QP solver by active-set enumeration.

    Problem:
        minimize 0.5 * (z - z0)^T W (z - z0)
        subject to A z <= b

    This is enough for this project because the decision variable is small:
        z = [ux, uy, delta]
    """

    m = A.shape[0]
    W_inv = np.linalg.inv(W)

    best_z = None
    best_cost = np.inf

    constraint_ids = list(range(m))

    for r in range(m + 1):
        for active_set in itertools.combinations(constraint_ids, r):

            if len(active_set) == 0:
                z = z0.copy()
            else:
                Aeq = A[list(active_set), :]
                beq = b[list(active_set)]

                M = Aeq @ W_inv @ Aeq.T
                rhs = Aeq @ z0 - beq

                try:
                    lam = np.linalg.pinv(M) @ rhs
                    z = z0 - W_inv @ Aeq.T @ lam
                except np.linalg.LinAlgError:
                    continue

            if np.all(A @ z <= b + tol):
                diff = z - z0
                cost = 0.5 * diff.T @ W @ diff

                if cost < best_cost:
                    best_cost = cost
                    best_z = z

    if best_z is None:
        raise RuntimeError("QP infeasible")

    return best_z
