import numpy as np
import cvxpy as cp


def generate_strategies(M, N):
    """
    Return all integer vectors [x1,...,xN] with nonnegative entries summing to M.
    This represents all pure strategies for N battlefields and M total troops.
    """
    strategies = []

    def rec(prefix, remaining, k):
        # populate strategies list in-place recursively
        # k = number of coordinates already chosen
        if k == N - 1:
            # last coordinate is forced
            strategies.append(np.array(prefix + [remaining], dtype=int))
            return
        for x in range(remaining + 1):
            rec(prefix + [x], remaining - x, k + 1)

    rec([], M, 0)
    return strategies


def battlefield_payoff(a_i, b_i, i, tau, rho):
    """
    Payoff to Player A on battlefield i (index i = 1,...,N).
    """
    Delta = a_i - b_i
    if Delta == 0:
        return 0.0

    if 0 < abs(Delta) < tau:
        return float(i if Delta > 0 else -i)

    big_value = max(i, rho)
    return float(big_value if Delta > 0 else -big_value)


def compute_payoff_matrix(strategies, tau, rho):
    """
    Compute the payoff matrix P for the given strategies and parameters tau and rho.
    P[r, c] = payoff to Player A when A plays strategies[r], B plays strategies[c].
    """
    K = len(strategies)
    N = len(strategies[0])  # infer N from strategy length
    P = np.zeros((K, K), dtype=float)

    for r, a in enumerate(strategies):
        for c, b in enumerate(strategies):
            payoff = 0.0
            for idx in range(N):  # idx = 0,...,N-1, battlefield i = idx+1
                payoff += battlefield_payoff(a[idx], b[idx], i=idx+1,
                                             tau=tau, rho=rho)
            P[r, c] = payoff

    return P


def solve_nash_via_lp(P, c=None, eps_obj=1e-6):
    """
    Solve zero-sum game with payoff matrix P for row player (player A) using linear programming:
    Returns (p_star, v_star).
    """
    K = P.shape[0]
    p = cp.Variable(K, nonneg=True)
    v = cp.Variable()

    constraints = [
        cp.sum(p) == 1,  # enfore the strategy is a probabiltiy vector
        P.T @ p >= v  # guaranteed payoff against any column player strategy
    ]

    if c is None:
        objective = cp.Maximize(v)
    else:

        # introduce perturbation to the objective
        # repeated solves can converge to different equilibrium points when the game more than one equilibria
        objective = cp.Maximize(v + eps_obj * (c @ p))

    # solve linear programming using cvxpy
    # input the objective and constraints
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS)  # solve the problem using SCS solver

    # check if the problem was solved optimally
    if prob.status not in ["optimal", "optimal_inaccurate"]:
        raise RuntimeError(f"LP did not solve properly, status: {prob.status}")

    return np.array(p.value).flatten(), float(v.value)


def enumerate_distinct_equilibria(P, num_runs=200, eps_obj=1e-6, prob_tol=1e-2):
    """
    Repeatedly solve perturbed LPs and keep only distinct equilibria.
    """
    K = P.shape[0]
    eqs = []   # list of dicts to store equilibria and respective probabilities weights

    for _ in range(num_runs):

        # random perturbation vector
        c = np.random.randn(K)
        p_star, v_star = solve_nash_via_lp(P, c=c, eps_obj=eps_obj)

        # clean up numerics for floating point errors
        p_star[p_star < 0] = 0.0
        s = p_star.sum()
        if s == 0:
            continue
        p_star /= s

        matched = False
        for eq in eqs:
            # check if this equilibrium is essentially the same
            if np.max(np.abs(p_star - eq["p"])) < prob_tol:
                eq["cnt"] += 1
                cnt = eq["cnt"]
                # running average to stabilize noisy solutions
                eq["p"] = (eq["p"] * (cnt - 1) + p_star) / cnt
                eq["v"] = (eq["v"] * (cnt - 1) + v_star) / cnt
                matched = True
                break

        if not matched:
            # new distinct equilibrium discovered
            eqs.append({"p": p_star, "v": v_star, "cnt": 1})

    return eqs


def print_equilibria(eq_list, strategies, min_prob=1e-2):
    print(f"Number of distinct equilibria: {len(eq_list)}")
    for k, eq in enumerate(eq_list, start=1):
        p_star = eq["p"]
        v_star = eq["v"]
        cnt = eq["cnt"]
        print(f"\nEquilibrium {k}: found {cnt} times")
        print(f"  Game value (row player): {v_star:.6f}")

        idx_sorted = np.argsort(-p_star)
        for idx in idx_sorted:
            if p_star[idx] < min_prob:
                continue
            print(
                f"strategy {strategies[idx].tolist()}, prob = {p_star[idx]:.4f}")


if __name__ == "__main__":
    M = 7
    N = 3
    tau = 2
    rho = 2

    strategies = generate_strategies(M, N)
    P = compute_payoff_matrix(strategies, tau=tau, rho=rho)

    eqs = enumerate_distinct_equilibria(P, num_runs=300, prob_tol=1e-2)
    print_equilibria(eqs, strategies)
