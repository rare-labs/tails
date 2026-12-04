"""Point-process likelihood: fit_gev(data, threshold=u)."""

import numpy as np
import pytest
from scipy.optimize import minimize as sp_minimize

import tails
from tails import fit_gev, fit_pot

NPY = 365


def _daily(seed, n_years=30, batch=()):
    return np.random.default_rng(seed).gamma(0.6, 6.0, size=(*batch, n_years * NPY))


def _nll(theta, x, u, w, loc_cov=None):
    """Independent point-process NLL (Coles 2001, eq. 7.9) in plain numpy."""
    mu = np.broadcast_to(theta[0] + (0.0 if loc_cov is None else theta[3] * loc_cov), x.shape)
    u = np.broadcast_to(u, x.shape)
    s, xi = np.exp(theta[1]), theta[2]
    ok = np.isfinite(x)
    zu = 1 + xi * (u - mu) / s
    e = ok & (x > u)
    ze = 1 + xi * (x - mu) / s
    if np.any(zu[ok] <= 0) or np.any(ze[e] <= 0):
        return np.inf
    lam = zu[ok] ** (-1 / xi) if abs(xi) > 1e-12 else np.exp(-(u - mu)[ok] / s)
    tail = (1 + 1 / xi) * np.log(ze[e]).sum() if abs(xi) > 1e-12 else ((x - mu)[e] / s).sum()
    return w * lam.sum() + e.sum() * np.log(s) + tail


def test_matches_independent_likelihood_and_optimum():
    x = _daily(0)
    u = float(np.quantile(x, 0.98))
    f = fit_gev(x, threshold=u, npy=NPY)
    assert bool(f.converged) and f.r is None and int(f.n_exceed) == int((x > u).sum())
    theta = np.asarray(f.coef)
    np.testing.assert_allclose(-_nll(theta, x, u, 1 / NPY), f.loglik, rtol=1e-10)
    res = sp_minimize(_nll, theta + np.array([0.5, 0.05, 0.02]), args=(x, u, 1 / NPY), method="Nelder-Mead",
                      options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 20000})
    np.testing.assert_allclose(res.x, theta, atol=3e-4)
    assert f.loglik >= -res.fun - 1e-7


def test_same_tail_as_pot_and_same_annual_levels():
    """PP and POT share the GPD of the excesses: sigma_u = sigma + xi (u - mu)."""
    x = _daily(1)
    u = float(np.quantile(x, 0.97))
    f = fit_gev(x, threshold=u, npy=NPY)
    p = fit_pot(x, u, npy=NPY)
    mu, sc, xi = (float(f.params[k]) for k in ("loc", "scale", "shape"))
    np.testing.assert_allclose(xi, float(p.params["shape"]), atol=1e-6)
    np.testing.assert_allclose(sc + xi * (u - mu), float(p.params["scale"]), rtol=1e-6)
    np.testing.assert_allclose((1 + xi * (u - mu) / sc) ** (-1 / xi), float(p.rate), rtol=1e-6)
    T = [5, 50, 200]
    np.testing.assert_allclose(f.return_level(T).estimate, p.return_level(T, kind="block").estimate, rtol=1e-6)


def test_close_to_block_maxima_fit():
    x = _daily(2, n_years=80)
    f = fit_gev(x, threshold=float(np.quantile(x, 0.99)), npy=NPY)
    g = fit_gev(x.reshape(80, NPY).max(axis=1))
    np.testing.assert_allclose(f.return_level([50]).estimate, g.return_level([50]).estimate, rtol=0.08)


def test_batch_with_per_series_threshold_and_missing_values():
    X = _daily(3, batch=(2,))
    X[1, 100:400] = np.nan
    u = np.quantile(np.where(np.isfinite(X), X, -np.inf), 0.98, axis=-1)
    fb = fit_gev(X, threshold=u, npy=NPY)
    for b in range(2):
        f1 = fit_gev(X[b], threshold=u[b], npy=NPY)
        np.testing.assert_allclose(fb.coef[b], f1.coef, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(-_nll(np.asarray(f1.coef), X[b], u[b], 1 / NPY), f1.loglik, rtol=1e-10)
    assert fb.params["loc"].shape == (2,)


def test_time_varying_threshold_still_gives_return_levels():
    x = _daily(4)
    doy = np.arange(x.size) % NPY
    u = np.quantile(x, 0.98) * (1.0 + 0.2 * np.sin(2 * np.pi * doy / NPY))
    f = fit_gev(x, threshold=u, npy=NPY)
    np.testing.assert_allclose(-_nll(np.asarray(f.coef), x, u, 1 / NPY), f.loglik, rtol=1e-10)
    rl = f.return_level([100], ci="profile")
    assert np.isfinite(rl.estimate).all() and rl.lower < rl.estimate < rl.upper


def test_trend_in_location_matches_independent_likelihood():
    n_years = 30
    year = np.repeat(np.arange(n_years, dtype=float), NPY)
    x = _daily(5, n_years=n_years) + 0.05 * year
    u = float(np.quantile(x, 0.98))
    f = fit_gev(x, threshold=u, npy=NPY, loc=year)
    assert f.param_names == ["loc", "loc:x0", "log_scale", "shape"]
    c = np.asarray(f.coef)
    theta = np.array([c[0], c[2], c[3], c[1]])
    np.testing.assert_allclose(-_nll(theta, x, u, 1 / NPY, loc_cov=year), f.loglik, rtol=1e-9)
    res = sp_minimize(_nll, theta + np.array([0.3, 0.05, 0.02, 0.01]), args=(x, u, 1 / NPY, year),
                      method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 40000})
    assert f.loglik >= -res.fun - 1e-6
    rl = f.return_level([100], covariates={"loc": [0.0, 29.0]})
    assert rl.estimate.shape == (2, 1) and rl.estimate[1, 0] > rl.estimate[0, 0]


def test_fixed_shape_and_gmle():
    x = _daily(6)
    u = float(np.quantile(x, 0.98))
    g = fit_gev(x, threshold=u, npy=NPY, fixed_shape=0.0)
    assert float(g.params["shape"]) == 0.0 and g.n_params == 2
    np.testing.assert_allclose(-_nll(np.asarray(g.coef), x, u, 1 / NPY), g.loglik, rtol=1e-9)
    full = fit_gev(x, threshold=u, npy=NPY)
    assert full.loglik >= g.loglik - 1e-8
    neg = fit_gev(x, threshold=u, npy=NPY, fixed_shape=-0.1)
    assert bool(neg.converged)
    m = fit_gev(x, threshold=u, npy=NPY, method="gmle")
    assert bool(m.converged) and -0.5 < float(m.params["shape"]) < 0.5


def test_decluster_equals_fitting_cluster_maxima():
    x = _daily(7)
    u = float(np.quantile(x, 0.97))
    a = fit_gev(x, threshold=u, npy=NPY, decluster=2)
    kept = tails.decluster_runs(x, u, run_length=2)
    y = np.where(np.isfinite(kept), kept, np.minimum(x, u))
    b = fit_gev(y, threshold=u, npy=NPY)
    np.testing.assert_allclose(a.coef, b.coef, rtol=1e-8)
    assert int(a.n_exceed) == int(np.isfinite(kept).sum()) < int((x > u).sum())


def test_intervals_bracket_the_estimate():
    x = _daily(8)
    f = fit_gev(x, threshold=float(np.quantile(x, 0.98)), npy=NPY)
    for ci in ("delta", "profile"):
        rl = f.return_level([20, 100], ci=ci)
        assert np.all(rl.lower < rl.estimate) and np.all(rl.estimate < rl.upper)
    bt = f.return_level([100], ci="bootstrap", n_boot=60, seed=1)
    assert bt.lower[0] < bt.estimate[0] < bt.upper[0]
    ci = f.confint()
    assert (ci["lower"] < ci["estimate"]).all() and (ci["estimate"] < ci["upper"]).all()


def test_bad_arguments():
    x = _daily(9, n_years=5)
    with pytest.raises(ValueError, match="not both"):
        fit_gev(x[None], threshold=1.0, r=2)
    with pytest.raises(ValueError, match="decluster needs a threshold"):
        fit_gev(x, decluster=2)
    with pytest.raises(ValueError, match="lmom"):
        fit_gev(x, threshold=10.0, method="lmom")
    with pytest.raises(ValueError, match="npy"):
        fit_gev(x, threshold=10.0, npy=0)
    with pytest.raises(ValueError, match="above the threshold"):
        fit_gev(x, threshold=1e9)


def test_plot_diagnostics_point_process():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    x = _daily(10)
    f = fit_gev(x, threshold=float(np.quantile(x, 0.98)), npy=NPY)
    fig, axes = f.plot_diagnostics(ci="delta")
    assert axes.shape == (2, 2)
    trend = fit_gev(x, threshold=float(np.quantile(x, 0.98)), npy=NPY, loc=np.arange(x.size, dtype=float))
    with pytest.raises(ValueError, match="point-process"):
        trend.plot_diagnostics()


def _simulate_point_process(rng, *, mu, sigma, xi, lam, n_years, npy, beta=0.0):
    """Simulated Poisson exceedances of a known GEV, not a measured record.

    In year ``t`` the location is ``mu + beta * t``. The threshold is the
    level crossed ``lam`` times per block at ``t = 0``. Counts are Poisson
    and excesses are generalised Pareto, which is the point-process model.
    """
    if abs(xi) < 1e-12:
        u = mu - sigma * np.log(lam)
    else:
        u = mu + sigma / xi * (lam ** (-xi) - 1.0)
    x = np.empty(n_years * npy)
    for t in range(n_years):
        mu_t = mu + beta * t
        if abs(xi) < 1e-12:
            lam_t = np.exp(-(u - mu_t) / sigma)
            su = sigma
        else:
            lam_t = (1.0 + xi * (u - mu_t) / sigma) ** (-1.0 / xi)
            su = sigma + xi * (u - mu_t)
        n = int(rng.poisson(lam_t))
        slot = np.full(npy, u - 1.0)
        if n:
            k = min(n, npy)
            w = -np.log1p(-rng.random(n))
            exc = su * w if abs(xi) < 1e-12 else su * np.expm1(xi * w) / xi
            if n > npy:
                exc = np.sort(exc)[-k:]
            slot[rng.choice(npy, size=k, replace=False)] = u + exc[:k]
        x[t * npy : (t + 1) * npy] = slot
    return x, float(u)


def _scipy_pp_loglik(mu, sigma, xi, x, u, npy):
    """Coles (2001) eq. 7.9 through ``scipy.stats.genpareto``.

    The point-process log-likelihood equals ``-m λ + N log λ`` plus the GPD
    log-density of the excesses, with ``σ_u = σ + ξ (u - μ)`` and ``λ`` the
    mean number of exceedances per block.
    """
    from scipy import stats

    exceed = x > u
    excess = x[exceed] - u
    z = xi * (u - mu) / sigma
    if abs(xi) < 1e-8:
        lam = np.exp(-(u - mu) / sigma)
        scale_u = sigma
    else:
        lam = np.exp(-np.log1p(z) / xi)
        scale_u = sigma + xi * (u - mu)
    m = np.isfinite(x).sum() / npy
    gpd = stats.genpareto.logpdf(excess, c=xi, scale=scale_u).sum()
    return -m * lam + excess.size * np.log(lam) + gpd


@pytest.mark.parametrize("xi", [0.12, -0.15])
def test_simulated_point_process_matches_gpd_gev_and_scipy(xi):
    """PP, the GPD of the same exceedances, and annual maxima of simulated GEV data."""
    from tails.core.distributions import gev_ppf

    mu, sigma, lam = 20.0, 3.0, 10.0
    n_years = 60
    rng = np.random.default_rng(20 if xi > 0 else 21)
    x, u = _simulate_point_process(rng, mu=mu, sigma=sigma, xi=xi, lam=lam, n_years=n_years, npy=NPY)
    assert np.all((x.reshape(n_years, NPY) > u).any(axis=1))
    pp = fit_gev(x, threshold=u, npy=NPY)
    gpd = tails.fit_gpd(x, threshold=u)
    pot = fit_pot(x, u, npy=NPY)
    gev = fit_gev(x.reshape(n_years, NPY).max(axis=1))
    assert bool(pp.converged) and bool(gev.converged)
    pmu, psc, pxi = (float(pp.params[k]) for k in ("loc", "scale", "shape"))
    np.testing.assert_allclose(pxi, float(gpd.params["shape"]), atol=1e-6)
    np.testing.assert_allclose(psc + pxi * (u - pmu), float(gpd.params["scale"]), rtol=1e-6, atol=1e-6)
    m = np.isfinite(x).sum() / NPY
    lam_hat = (1.0 + pxi * (u - pmu) / psc) ** (-1.0 / pxi)
    np.testing.assert_allclose(lam_hat, int(pp.n_exceed) / m, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pxi, float(pot.params["shape"]), atol=1e-6)
    np.testing.assert_allclose(_scipy_pp_loglik(pmu, psc, pxi, x, u, NPY), pp.loglik, rtol=1e-8)
    # Fitted GEV parameters against the values the series was simulated from.
    assert abs(pmu - mu) < 5 * pp.se[0]
    assert abs(np.log(psc) - np.log(sigma)) < 5 * pp.se[1]
    assert abs(pxi - xi) < 5 * pp.se[2]
    rl_pp = pp.return_level([100], ci="delta")
    rl_gev = gev.return_level([100], ci="delta")
    rl_pot = pot.return_level([100], kind="block")
    np.testing.assert_allclose(rl_pp.estimate, rl_pot.estimate, rtol=1e-5, atol=1e-5)
    z = 1.959963984540054
    se_gev = float((rl_gev.upper[0] - rl_gev.lower[0]) / (2 * z))
    assert abs(float(rl_pp.estimate[0] - rl_gev.estimate[0])) < 4 * se_gev
    true = float(gev_ppf(1.0 - 0.01, mu, sigma, xi))
    se_pp = float((rl_pp.upper[0] - rl_pp.lower[0]) / (2 * z))
    assert abs(float(rl_pp.estimate[0]) - true) < 5 * se_pp
    assert float(rl_pp.lower[0]) < true < float(rl_pp.upper[0])


def test_simulated_location_trend_recovers_the_slope():
    rng = np.random.default_rng(22)
    mu, sigma, xi, beta = 15.0, 2.5, 0.08, 0.05
    n_years = 40
    x, u = _simulate_point_process(
        rng, mu=mu, sigma=sigma, xi=xi, lam=8.0, n_years=n_years, npy=NPY, beta=beta
    )
    year = np.repeat(np.arange(n_years, dtype=float), NPY)
    pp = fit_gev(x, threshold=u, npy=NPY, loc=year)
    assert bool(pp.converged)
    assert abs(float(pp.coef[0]) - mu) < 5 * pp.se[0]
    assert abs(float(pp.coef[1]) - beta) < 5 * pp.se[1]
    assert abs(float(pp.coef[2]) - np.log(sigma)) < 5 * pp.se[2]
    assert abs(float(pp.coef[3]) - xi) < 5 * pp.se[3]
    rl = pp.return_level([50], covariates={"loc": [0.0, float(n_years - 1)]}, ci="delta")
    assert rl.estimate.shape == (2, 1)
    assert float(rl.estimate[1, 0]) > float(rl.estimate[0, 0])
    assert np.all(rl.lower < rl.estimate) and np.all(rl.estimate < rl.upper)


def test_shared_seasonal_threshold_matches_each_series():
    X = _daily(23, n_years=8, batch=(2,))
    u = np.quantile(X, 0.97) * (1.0 + 0.15 * np.sin(2 * np.pi * np.arange(X.shape[-1]) / NPY))
    batch = fit_gev(X, threshold=u, npy=NPY)
    explicit = fit_gev(X, threshold=np.broadcast_to(u, X.shape), npy=NPY)
    np.testing.assert_allclose(batch.coef, explicit.coef, rtol=1e-6, atol=1e-8)
    for i in range(2):
        one = fit_gev(X[i], threshold=u, npy=NPY)
        np.testing.assert_allclose(batch.coef[i], one.coef, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(-_nll(np.asarray(one.coef), X[i], u, 1 / NPY), one.loglik, rtol=1e-9)
    with pytest.raises(ValueError, match="threshold"):
        fit_gev(X, threshold=np.zeros((3, 7)), npy=NPY)
