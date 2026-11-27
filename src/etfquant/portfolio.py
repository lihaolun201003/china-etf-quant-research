"""Numerical portfolio methods shared by model and diagnostics."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf


def moments(prices, lookback=126, shrink=True):
    returns = prices.tail(lookback + 1).pct_change(fill_method=None).iloc[1:]
    returns = returns.dropna(axis=1)
    returns = returns.loc[:, returns.std().gt(1e-8)]
    if returns.empty or len(returns) < 25:
        return pd.Series(dtype=float), pd.DataFrame()
    estimate = LedoitWolf().fit(returns).covariance_ if shrink else returns.cov().to_numpy()
    cov = pd.DataFrame(estimate * 252, index=returns.columns, columns=returns.columns)
    return returns.mean() * 252, cov


def optimize(mu, cov, mode="min_var", cap=1., risk_aversion=3., rf=0., target=None, seed=None):
    n = len(mu)
    if n == 0:
        return pd.Series(dtype=float)
    if mode not in {"min_var", "max_sharpe", "utility"} or not 0 < cap <= 1 or risk_aversion <= 0:
        raise ValueError("Invalid portfolio optimization parameters")
    exposure = min(1., n * cap)
    if n == 1 or np.isclose(n * cap, exposure):
        return pd.Series(exposure / n, index=mu.index)
    means, covariance = mu.to_numpy(), cov.to_numpy()
    initial = np.full(n, exposure / n) if seed is None else np.asarray(seed, dtype=float)
    ones = np.ones(n)
    budget = {"type": "eq", "fun": lambda w: ones @ w - exposure, "jac": lambda w: ones}
    variance = lambda w: w @ covariance @ w
    gradient = lambda w: 2 * (covariance @ w)
    settings = {"ftol": 1e-9, "maxiter": 300}
    constraints = [budget]
    bounds = [(0., cap)] * n

    if mode == "max_sharpe":
        excess = means - rf
        optimistic = extreme(excess, exposure, cap)
        if excess @ optimistic > 1e-10:
            # Convex formulation: rescale positive-excess weights to e'y = 1.
            e = excess / np.abs(excess).max()
            scaled = covariance / np.diag(covariance).mean()
            limit = (cap / exposure) * np.ones((n, n)) - np.eye(n)
            result = minimize(lambda y: y @ scaled @ y, optimistic / (e @ optimistic),
                              jac=lambda y: 2 * (scaled @ y), method="SLSQP",
                              bounds=[(0., None)] * n, constraints=[
                                  {"type": "eq", "fun": lambda y: e @ y - 1., "jac": lambda y: e},
                                  {"type": "ineq", "fun": lambda y: limit @ y, "jac": lambda y: limit},
                              ], options=settings)
            if not result.success or abs(e @ result.x - 1) > 1e-6:
                raise RuntimeError(f"Sharpe optimization failed: {result.message}")
            weights = exposure * result.x / result.x.sum()
            return pd.Series(np.clip(weights, 0, cap), index=mu.index)
        if cap >= exposure:
            # With all expected excess returns nonpositive an uncapped optimum is a single asset.
            best = int(np.argmax(excess / np.sqrt(np.diag(covariance))))
            return pd.Series(extreme(np.eye(n)[best], exposure, cap), index=mu.index)

        def objective(w):
            return -(excess @ w) / np.sqrt(max(variance(w), 1e-12))

        def jacobian(w):
            vol = np.sqrt(max(variance(w), 1e-12))
            return -excess / vol + (excess @ w) * (covariance @ w) / vol**3

        starts = [initial, optimistic] + [extreme(row, exposure, cap) for row in np.eye(n)]
    else:
        if mode == "utility":
            objective = lambda w: risk_aversion * variance(w) / 2 - means @ w
            jacobian = lambda w: risk_aversion * (covariance @ w) - means
        else:
            objective, jacobian = variance, gradient
        if target is not None:
            constraints.append({"type": "eq", "fun": lambda w: means @ w - target, "jac": lambda w: means})
        starts = [initial]
    results = [minimize(objective, x, jac=jacobian, method="SLSQP", bounds=bounds,
                        constraints=constraints, options=settings) for x in starts]
    valid = [result for result in results if result.success and
             all(abs(c["fun"](result.x)) < 1e-6 for c in constraints)]
    if not valid:
        raise RuntimeError(f"Portfolio optimization failed: {results[0].message}")
    return pd.Series(np.clip(min(valid, key=lambda result: result.fun).x, 0, cap), index=mu.index)


def extreme(scores, exposure, cap):
    weights = np.zeros(len(scores))
    for index in np.argsort(-scores, kind="stable"):
        if exposure <= 1e-12:
            break
        weights[index] = min(cap, exposure)
        exposure -= weights[index]
    return weights


def efficient_frontier(mu, cov, cap=1., points=20):
    if len(mu) < 2:
        return pd.DataFrame(columns=["volatility", "expected_return"])
    minimum = optimize(mu, cov, cap=cap)
    maximum = pd.Series(extreme(mu.to_numpy(), float(minimum.sum()), cap), index=mu.index)
    lo, hi = mu @ minimum, mu @ maximum
    if np.isclose(lo, hi):
        weights = [minimum]
    else:
        weights = [minimum, *[
            optimize(mu, cov, cap=cap, target=(1 - f) * lo + f * hi,
                     seed=(1 - f) * minimum + f * maximum)
            for f in np.linspace(0, 1, points)[1:-1]
        ], maximum]
    return pd.DataFrame([(np.sqrt(w @ cov @ w), mu @ w) for w in weights],
                        columns=["volatility", "expected_return"])


def risk_contributions(weights, cov):
    w = weights.reindex(cov.index, fill_value=0.)
    marginal = cov @ w
    total_variance = float(w @ marginal)
    return w * marginal / total_variance if total_variance > 0 else w * np.nan


def risk_parity(cov):
    if cov.empty:
        return pd.Series(dtype=float)
    matrix = cov.to_numpy() / np.median(np.diag(cov))
    n = len(matrix)
    x = 1 / np.sqrt(np.diag(matrix) * n)
    budget = 1 / n
    # Cyclic minimization of x'Σx/2 - sum(log(x))/n.
    for _ in range(1000):
        for i in range(n):
            diagonal = matrix[i, i]
            cross = matrix[i] @ x - diagonal * x[i]
            root = np.sqrt(cross**2 + 4 * diagonal * budget)
            x[i] = 2 * budget / (root + cross) if cross >= 0 else (root - cross) / (2 * diagonal)
        if np.max(np.abs(x * (matrix @ x) - budget)) < 1e-9:
            return pd.Series(x / x.sum(), index=cov.index)
    raise RuntimeError("Risk parity failed to converge")


def inverse_volatility(cov):
    inv = pd.Series(1 / np.sqrt(np.diag(cov)), index=cov.index)
    return inv / inv.sum()


def correlation(cov):
    sd = np.sqrt(np.diag(cov))
    return pd.DataFrame(np.clip(cov.to_numpy() / np.outer(sd, sd), -1, 1),
                        index=cov.index, columns=cov.columns)


def hrp(cov):
    if len(cov) < 2:
        return pd.Series(1., index=cov.index), None
    dist = np.sqrt((1 - correlation(cov).to_numpy()) / 2)
    np.fill_diagonal(dist, 0.)
    tree = linkage(squareform(dist, checks=False), method="single")
    order = cov.index[leaves_list(tree)]
    weights = pd.Series(1., index=order)
    clusters = [list(order)]
    while clusters:
        children = []
        for cluster in clusters:
            if len(cluster) == 1:
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            variances = []
            for group in (left, right):
                local = cov.loc[group, group]
                inv = pd.Series(1 / np.diag(local), index=group)
                inv /= inv.sum()
                variances.append(float(inv @ local @ inv))
            fraction = variances[1] / sum(variances)
            weights.loc[left] *= fraction
            weights.loc[right] *= 1 - fraction
            children.extend([left, right])
        clusters = children
    return weights, tree


def black_litterman(cov, prior_weights, views=None, confidence=.25, tau=.05, risk_aversion=3.):
    equilibrium = risk_aversion * (cov @ prior_weights.reindex(cov.index, fill_value=0.))
    if views is None or views.empty:
        return equilibrium, cov
    if not 0 < confidence < 1 or tau <= 0:
        raise ValueError("Black-Litterman requires 0 < confidence < 1 and tau > 0")
    pick = np.eye(len(cov))[cov.index.get_indexer(views.index)]
    prior_uncertainty = tau * cov.to_numpy()
    omega = np.diag(np.diag(pick @ prior_uncertainty @ pick.T) * (1 - confidence) / confidence)
    projected = prior_uncertainty @ pick.T
    gain = np.linalg.solve(pick @ projected + omega, projected.T).T
    posterior = equilibrium.to_numpy() + gain @ (views.to_numpy() - pick @ equilibrium.to_numpy())
    uncertainty = prior_uncertainty - gain @ projected.T
    return pd.Series(posterior, index=cov.index), cov + uncertainty
