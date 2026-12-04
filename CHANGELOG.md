# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- One engine for every model. There are two likelihood families: the GEV
  family (block maxima are the `r = 1` case of the r-largest likelihood) and
  the GPD family (POT is the GPD with an exceedance-rate component). Fitting,
  profile likelihoods, the bootstrap and return levels are written once
  (`tails.core.model`, `tails.core.uncertainty`), so every model gets
  covariates, fixed parameters and all three interval types. Public names
  are unchanged; the old profile and bootstrap functions are thin wrappers.
  Results match the previous code to about 1e-8.
- `fixed_shape` now works with location and scale covariates and with
  `ci="bootstrap"` (the shape stays fixed in the refits).
- Profile intervals of a stationary GEV fitted with `method="gmle"` now keep
  the shape prior in the profiled objective, as the non-stationary GEV and POT
  profiles already did. Those intervals are narrower than before.
- Intercept-only parameters skip a matrix product in the likelihood and its
  derivatives, which makes stationary fits faster.

### Added

- `tails.fit_gev(data, threshold=u, npy=365.25)` fits the point-process
  likelihood: every value above `u`, with the GEV parameters of the block
  maximum. It is a third member of the GEV family, so return levels,
  `ci="delta"`, `"profile"` and `"bootstrap"`, `confint()`, covariates (one
  row per observation), `fixed_shape`, `method="gmle"`, batches and
  `decluster` all work. The threshold may be a scalar, one per series or one
  per observation. On Montréal-Trudeau daily rain (1942–2012, 386 storms
  above 25 mm), the 100-year day is 91.6 mm (95% profile CI 79.7–115.0).
- `fit_pot` takes covariates on `scale`, `shape` and `rate` (the exceedance
  probability, logit link), and POT return levels work for non-stationary
  fits with all three interval types. `return_level(..., kind="block")` gives
  the level that the block (annual or seasonal) maximum exceeds with
  probability 1/T.
- `fit.confint()` gives profile-likelihood (or Wald) intervals for every
  coefficient. `fit.params_at(rows)` gives the parameters at covariate rows.
  `return_level(covariates=...)` accepts a DataFrame with the fitted
  covariate columns.
- `GPDFit.return_level(T)` gives the level exceeded once every `T` exceedances.
- `tails.fit_gev(data, r=r)` fits the GEV of block maxima to the `r` largest values
  of each block (r-largest order statistics), batched over series, with NaN for
  blocks that hold fewer values. It
  takes covariates (one row per block), `fixed_shape`, and `ci="delta"`,
  `"profile"` or `"bootstrap"`. `tails.block_top_r` takes the `r` largest separate events of
  each year from a datetime series. On Montréal-Trudeau daily rain (1942–2012),
  `r=5` narrows the 100-year interval by about a fifth compared with annual maxima.
- `tails.plot_return_level_map(levels, lon, lat)` draws one return level from
  a batch fit at longitude and latitude. Stations are a scatter; a latitude
  by longitude grid is a mesh. Coordinates come from the arguments or from
  an xarray `lat`/`lon` (or `latitude`/`longitude`) coordinate. The colour
  is the return level in the units of the fit. `ReturnLevels.plot_map` is
  the same plot. Requires the `plots` extra.
- Worked `tails.how_rare` examples beside the Québec City rainfall storm,
  on public annual maxima with the source and the units in the how-to: the
  US Treasury 10-year yield (39 basis points on 4 April 1994), Henry Hub
  spot gas (23.86 USD per million Btu on 17 February 2021), US weekly
  initial unemployment claims (6.137 million in the week ending 4 April
  2020), and the USGS global earthquake catalog (Mw 9.5 in 1960).
- `tails.plot_threshold` draws the mean-excess ribbon, the GPD modified scale
  and shape, and the ForwardStop threshold. It takes one series and a unit
  string for the axis labels, and needs the `plots` extra
  (`pip install 'rare-tails[plots]'`), the same as `plot_diagnostics`.
- `plot_diagnostics` on a non-stationary GEV draws the observations, the fitted
  return level along the covariate, and a delta, profile, or bootstrap ribbon.
  The covariate is the one passed to `fit_gev` — a year, a temperature index,
  or any other series — and a pandas column name labels the axis. `period`
  defaults to 2, the median. Stationary GEV, GPD and POT diagnostics are unchanged.

### Fixed

- `eccc_daily` and `eccc_hourly` returned at most 20,000 rows: GeoMet reports a
  smaller `numberMatched` on later pages, and the downloader stopped there. A
  1942–2012 daily request for Montréal-Trudeau (7025250) ended in October 1996;
  it now returns all 25,933 days. The cache key changed, so truncated cached
  downloads are fetched again.

## [0.1.0] — 2026-11-18

First public release. The import is `import tails`; the distribution name on PyPI is `rare-tails`
because `tails` was already taken.

### Added

- Batched GEV, GPD and POT maximum likelihood with exact (closed-form) Hessians; non-stationary
  linear predictors on all parameters; GMLE; L-moments.
- Delta, profile-likelihood and parametric-bootstrap return-level intervals, all batched.
- Threshold diagnostics and ForwardStop selection with batched bootstrap Anderson–Darling p-values;
  runs declustering; Ferro–Segers extremal index; record statistics.
- `tails.records.record_breaks` and `foster_stuart` are the record-breaking
  toolkit. `record_breaks` lists upper or lower records (missing values
  skipped, ties not counted) and compares the count with the harmonic law,
  including both tails. `foster_stuart` is the Foster–Stuart D and S test:
  D for a drift toward higher or lower records, S for a change in spread.
  `record_indicators` and `record_test` are unchanged.
- `tails.idf`: a port of IDFCurves.jl (simple and general scaling, Gaussian and Student-t copulas,
  exponential and Matérn correlation, scaling test, Godambe sandwich intervals), validated against
  Julia, batched across stations, with missing-data handling and bootstrap intervals.
- xarray / Dask front-end, optional NumPyro posterior, and the ECCC IDF v3.40 Québec dataset plus
  a parser for any ECCC IDF file.
- Built-in diagnostic plots (`fit.plot_diagnostics()`, `ReturnLevels.plot()`, `IDFFit.plot()` with
  CI ribbons) behind the optional `plots` extra.
- `tails.how_rare(series, value_or_date)` — return period, confidence interval, and a
  plain-language sentence, with an optional chart.
- `tails.datasets.eccc_daily` / `eccc_hourly` — MSC GeoMet OGC API downloaders with on-disk caching.
- `tails.xarray.fit_idf` fits IDF curves on a DataArray of rainfall intensities,
  one batched fit per Dask chunk, the same way `fit_gev` reduces a time
  dimension. The duration axis is hours, a timedelta, or an ECCC tag
  (`5min` … `24h`); `depth=True` converts depths in mm to intensities.
  `tails.xarray.idf_quantile` evaluates the fitted curves at chosen durations
  and return periods. Parameters are the natural IDF parameters, with standard
  errors from the observed Hessian. A worked example on three bundled Québec
  stations is in the Québec City tutorial.
- Profile-likelihood and parametric-bootstrap intervals for stationary
  peaks-over-threshold return levels (`POTFit.return_level`, and
  `SeriesExtremes.summary` via `ci="profile"` or `ci="bootstrap"`). The
  profile is the joint likelihood of the excesses and the exceedance rate.
  A fixed GPD shape (exponential excesses) stays fixed in that profile.
- Profile-likelihood intervals for non-stationary GEV return levels, at the
  fitted covariate rows or at new rows passed as `covariates`. Bootstrap
  intervals for those models use the same parametric bootstrap as a
  stationary GEV.
- Québec City IDF tutorial: an Open in Colab badge. The notebook is
  `docs/notebooks/tutorial_quebec_idf.ipynb`.
- `import tails.xclim` registers an optional backend on xclim frequency
  analysis (`xclim.compute.stats` in xclim 1.0 and later, `xclim.indices.stats`
  in xclim 0.x). `frequency_analysis(..., backend="tails", ci="profile")` and
  `fit(..., backend="tails")` then use tails' batched GEV and GPD fits.
  The parameter array stays in scipy order (`c = -ξ` for genextreme,
  `c = ξ` for genpareto), so `parametric_quantile` still applies. A GEV
  interval (`ci="delta"`, `"profile"` or `"bootstrap"`) comes back as a
  Dataset of `return_level`, `lower` and `upper`. Stationary models; methods
  ML, PWM and GMLE. Method of moments, maximum spacing and a constrained
  Gumbel are not on this backend. A GPD level is a quantile of the fitted
  sample (optional scalar `threshold`), not a peaks-over-threshold annual level.
- `tails.fit_block_maxima` and `tails.fit_peaks` turn one datetime series into
  block maxima or declustered peaks, fit them, and return a return-level table
  from `summary()`. `model="aic"` compares the GEV with the Gumbel model
  (shape ξ fixed at 0), or the GPD with the exponential model, and keeps the
  smaller AIC. `fit_gev(..., fixed_shape=0)` and `fit_pot(..., fixed_shape=0)`
  are the underlying fits; profile intervals keep that shape fixed.
- Persistent JAX compilation cache, on by default, in `$TAILS_CACHE/jax` (default
  `~/.cache/tails/jax`). A new Python session reuses kernels compiled by the previous one, so a
  first GEV fit with a profile interval takes under 2 s instead of about 5 s.
  `TAILS_JAX_CACHE=0` turns it off; a cache directory already set for JAX is left alone.
  `tails._jax.compilation_cache_dir()` reports the directory in use.

[0.1.0]: https://github.com/rare-labs/tails/releases/tag/v0.1.0
