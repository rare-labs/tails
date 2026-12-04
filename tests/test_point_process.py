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
