# MATH F432, Topic 2: forecasting Dubai monthly mean temperature (Open-Meteo, ERA5), Jan 2010 to Oct 2026.
# Usage: python3 topic2.py   (outputs written to out/topic2/)
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose

ROOT = Path(__file__).parent
OUT = ROOT / "out" / "topic2"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 432
H = 12  # forecast horizon and holdout length in months
ALPHA = 0.05

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})
C_DATA, C_FIT, C_ALT, C_BAND = "#1f4e79", "#c0392b", "#2e8b57", "#c0392b"

# data
raw = pd.read_csv(ROOT / "data" / "dubai_daily_temp_openmeteo.csv", skiprows=3)
raw.columns = ["date", "temp"]
raw["date"] = pd.to_datetime(raw["date"])
assert raw["temp"].notna().all(), "missing daily values"
monthly = raw.set_index("date")["temp"].resample("MS").mean().round(3)
y = monthly.rename("temp")
n = len(y)
print(f"Monthly series: {y.index[0]:%b %Y} - {y.index[-1]:%b %Y}, n = {n}")

df = pd.DataFrame({"temp": y})
df["t"] = np.arange(1, n + 1)
df["month"] = df.index.month
df["year"] = df.index.year

train, test = df.iloc[:-H].copy(), df.iloc[-H:].copy()

# descriptives
desc = y.describe()
annual = df[df.year < 2026].groupby("year")["temp"].mean()      # complete years only
monthly_clim = df.groupby("month")["temp"].agg(["mean", "std", "min", "max"])

# decomposition
dec = seasonal_decompose(y, model="additive", period=12)
seas_idx = dec.seasonal.groupby(dec.seasonal.index.month).first()
trend_start = dec.trend.dropna().iloc[0]
trend_end = dec.trend.dropna().iloc[-1]

# forecasting models, fitted on the training period
def acc(actual, pred):
    e = np.asarray(actual) - np.asarray(pred)
    return {"MAD": np.mean(np.abs(e)), "MSE": np.mean(e ** 2),
            "MAPE": np.mean(np.abs(e) / np.asarray(actual)) * 100}

results = {}

# (a) 3-month moving average: one-step forecast F_t = mean(Y_{t-1},Y_{t-2},Y_{t-3})
ma_k = 3
ma_fc_train = train["temp"].rolling(ma_k).mean().shift(1)
ma_hold = np.repeat(train["temp"].iloc[-ma_k:].mean(), H)      # flat multi-step forecast
results["3-month moving average"] = (acc(train["temp"][ma_k:], ma_fc_train[ma_k:]),
                                     acc(test["temp"], ma_hold))

# (b) Simple exponential smoothing, alpha chosen to minimise in-sample SSE
ses = SimpleExpSmoothing(train["temp"], initialization_method="known",
                         initial_level=train["temp"].iloc[0]).fit(optimized=True)
ses_alpha = ses.params["smoothing_level"]
ses_one = ses.fittedvalues                                      # one-step-ahead
results[f"Simple exponential smoothing (α = {ses_alpha:.2f})"] = (
    acc(train["temp"][1:], ses_one[1:]), acc(test["temp"], ses.forecast(H)))

# (c) Holt-Winters, additive trend and additive seasonality
hw = ExponentialSmoothing(train["temp"], trend="add", seasonal="add",
                          seasonal_periods=12, initialization_method="estimated").fit()
hw_par = {k: float(hw.params[k]) for k in ["smoothing_level", "smoothing_trend", "smoothing_seasonal"]}
results["Holt-Winters (additive)"] = (acc(train["temp"][12:], hw.fittedvalues[12:]),
                                      acc(test["temp"], hw.forecast(H)))

# (d) linear trend and 11 month dummies, January = base
FORMULA = "temp ~ t + C(month, Treatment(1))"
reg_tr = smf.ols(FORMULA, train).fit()
results["Trend + seasonal regression"] = (acc(train["temp"], reg_tr.fittedvalues),
                                          acc(test["temp"], reg_tr.predict(test)))

# (e) random forest on lag-1, lag-12 and month dummies, recursive 12-step forecast
feat = pd.DataFrame({"lag1": df["temp"].shift(1), "lag12": df["temp"].shift(12)}, index=df.index)
feat = feat.join(pd.get_dummies(df["month"], prefix="m", dtype=int))
FEATS = list(feat.columns)
rf_rows = feat.index[(feat.index <= train.index[-1]) & feat["lag12"].notna()]
rf = RandomForestRegressor(n_estimators=500, random_state=SEED, oob_score=True)
rf.fit(feat.loc[rf_rows, FEATS], df.loc[rf_rows, "temp"])
hist = list(train["temp"])
rf_hold = []
for ts in test.index:
    x = feat.loc[[ts], FEATS].copy()
    x["lag1"], x["lag12"] = hist[-1], hist[-12]
    yhat = float(rf.predict(x)[0])
    rf_hold.append(yhat); hist.append(yhat)
results["Random forest (lag-1, lag-12, month)"] = (acc(df.loc[rf_rows, "temp"], rf.oob_prediction_),
                                                   acc(test["temp"], rf_hold))

score = pd.DataFrame(
    {name: {**{f"Train {k}": v for k, v in tr.items()}, **{f"Holdout {k}": v for k, v in ho.items()}}
     for name, (tr, ho) in results.items()}).T
best = score["Holdout MAPE"].idxmin()
print(score.round(3)); print("Best on holdout:", best)

# trend regression on the full series
reg = smf.ols(FORMULA, df).fit()
b1, se1 = reg.params["t"], reg.bse["t"]
t_stat = b1 / se1
dfe = int(reg.df_resid)
t_crit = stats.t.ppf(1 - ALPHA / 2, dfe)
p_val = 2 * stats.t.sf(abs(t_stat), dfe)
dw = durbin_watson(reg.resid)
reg_hac = smf.ols(FORMULA, df).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
F_crit = stats.f.ppf(1 - ALPHA, reg.df_model, dfe)
Xd = reg.model.exog
vif2 = [variance_inflation_factor(Xd, i) for i in range(1, Xd.shape[1])]

# 12-month forecast, both seasonal models refitted on all data
fut_idx = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS")
fut = pd.DataFrame({"t": np.arange(n + 1, n + H + 1), "month": fut_idx.month}, index=fut_idx)

reg_fc = reg.get_prediction(fut).summary_frame(alpha=ALPHA)
fc_reg = pd.DataFrame({"forecast": reg_fc["mean"].values, "lo95": reg_fc["obs_ci_lower"].values,
                       "hi95": reg_fc["obs_ci_upper"].values}, index=fut_idx)

hw_full = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=12,
                               initialization_method="estimated").fit()
sims = hw_full.simulate(H, repetitions=5000, error="add", random_state=SEED)
fc_hw = pd.DataFrame({"forecast": hw_full.forecast(H).values,
                      "lo95": sims.quantile(0.025, axis=1).values, "hi95": sims.quantile(0.975, axis=1).values},
                     index=fut_idx)
assert fc_reg.notna().all().all() and fc_hw.notna().all().all()

assert best.startswith(("Holt", "Trend")), best
fc = fc_hw if best.startswith("Holt") else fc_reg
fc_other = fc_reg if best.startswith("Holt") else fc_hw
peak = fc["forecast"].idxmax()

# figures
def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig)

# Fig: time series
fig, ax = plt.subplots(figsize=(7.2, 2.3))
ax.plot(y.index, y, color=C_DATA, lw=1, label="Monthly mean")
ax.plot(dec.trend.index, dec.trend, color=C_FIT, lw=1.8, label="12-month centred MA (trend)")
ax.set_ylabel("Temperature (°C)"); ax.legend(loc="lower right", frameon=False)
save(fig, "fig_ts.png")

# Fig: decomposition
fig, axs = plt.subplots(4, 1, figsize=(7.2, 4.3), sharex=True)
for ax, comp, lab in zip(axs, [dec.observed, dec.trend, dec.seasonal, dec.resid],
                         ["Observed", "Trend", "Seasonal", "Irregular"]):
    if lab == "Irregular":
        ax.scatter(comp.index, comp, s=5, color=C_DATA); ax.axhline(0, color="grey", lw=0.8)
    else:
        ax.plot(comp.index, comp, color=C_DATA if lab != "Trend" else C_FIT, lw=1)
    ax.set_ylabel(f"{lab} (°C)")
save(fig, "fig_decomp.png")

# Fig: smoothing methods, last years of training and the holdout
win = df.index >= "2022-11-01"
fig, ax = plt.subplots(figsize=(7.2, 2.6))
ax.plot(df.index[win], df["temp"][win], "o-", ms=2.5, color=C_DATA, lw=1, label="Actual")
wtr = train.index >= "2022-11-01"
ax.plot(train.index[wtr], ma_fc_train[wtr], color="#e67e22", lw=1.2, label="3-month MA")
ax.plot(test.index, ma_hold, color="#e67e22", lw=1.2, ls=":")
ax.plot(train.index[wtr], ses_one[wtr], color="#8e44ad", lw=1.2, label=f"SES (α={ses_alpha:.2f})")
ax.plot(test.index, ses.forecast(H), color="#8e44ad", lw=1.2, ls=":")
ax.plot(train.index[wtr], hw.fittedvalues[wtr], color=C_ALT, lw=1.4, label="Holt-Winters")
ax.plot(test.index, hw.forecast(H), color=C_ALT, lw=1.6, ls=":")
ax.axvspan(test.index[0], test.index[-1] + pd.offsets.MonthEnd(0), color="grey", alpha=0.12,
           label="Holdout (dotted = 12-step forecast)")
ax.set_ylabel("Temperature (°C)")
ax.legend(ncol=5, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig_smoothing.png")

# Fig: regression fit and holdout
fig, ax = plt.subplots(figsize=(7.2, 2.3))
ax.plot(df.index, df["temp"], color=C_DATA, lw=1, label="Actual")
ax.plot(train.index, reg_tr.fittedvalues, color=C_FIT, lw=1, alpha=0.8, label="Trend+seasonal fit (train)")
ax.plot(test.index, reg_tr.predict(test), color=C_FIT, lw=1.6, ls="--", label="Holdout forecast")
ax.axvspan(test.index[0], test.index[-1] + pd.offsets.MonthEnd(0), color="grey", alpha=0.12)
ax.set_ylabel("Temperature (°C)"); ax.legend(ncol=3, fontsize=7, frameon=False, loc="lower left")
save(fig, "fig_regfit.png")

# Fig: forecast
fig, ax = plt.subplots(figsize=(7.2, 2.6))
hist = y[y.index >= "2022-01-01"]
ax.plot(hist.index, hist, "o-", ms=2.5, color=C_DATA, lw=1, label="Actual")
fx = [y.index[-1]] + list(fc.index)
ax.plot(fx, [y.iloc[-1]] + list(fc["forecast"]), "o-", ms=3, color=C_FIT, lw=1.6, label=f"{best.split(' (')[0]} forecast")
ax.fill_between(fx, [y.iloc[-1]] + list(fc["lo95"]), [y.iloc[-1]] + list(fc["hi95"]),
                color=C_BAND, alpha=0.18, label="95% prediction band")
ax.annotate(f"Peak {fc.loc[peak,'forecast']:.1f}°C\n({peak:%b %Y})", xy=(peak, fc.loc[peak, "forecast"]),
            xytext=(-70, 8), textcoords="offset points", fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_ylabel("Temperature (°C)"); ax.legend(fontsize=7, frameon=False, loc="lower left")
save(fig, "fig_forecast.png")

# Fig: annual means
fig, ax = plt.subplots(figsize=(7.2, 2.0))
ax.plot(annual.index, annual.values, "o-", color=C_DATA, ms=4)
z = np.polyfit(annual.index, annual.values, 1)
ax.plot(annual.index, np.polyval(z, annual.index), color=C_FIT, ls="--", lw=1.2,
        label=f"OLS line: {z[0]*10:+.2f} °C per decade")
ax.set_ylabel("Annual mean (°C)"); ax.legend(frameon=False, fontsize=8)
ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
save(fig, "fig_annual.png")

# save tables and key numbers
score.to_csv(OUT / "scoreboard.csv")
monthly_clim.join(seas_idx.rename("seasonal_index")).to_csv(OUT / "monthly_climatology.csv")
fc.join(fc_other.add_suffix("_alt")).to_csv(OUT / "forecast.csv")
y.to_csv(OUT / "monthly_series.csv")
coef = pd.DataFrame({"coef": reg.params, "se": reg.bse, "t": reg.tvalues, "p": reg.pvalues})
coef.to_csv(OUT / "regression_coefs.csv")

key = {
    "n": n, "start": f"{y.index[0]:%b %Y}", "end": f"{y.index[-1]:%b %Y}",
    "train_n": len(train), "train_end": f"{train.index[-1]:%b %Y}",
    "trend_min": float(dec.trend.min()), "trend_max": float(dec.trend.max()),
    "annual_max_year": int(annual.idxmax()), "annual_max": float(annual.max()),
    "annual_min_year": int(annual.idxmin()), "annual_min": float(annual.min()), "test_start": f"{test.index[0]:%b %Y}", "test_end": f"{test.index[-1]:%b %Y}",
    "desc": desc.to_dict(),
    "annual_first": float(annual.iloc[0]), "annual_last": float(annual.iloc[-1]),
    "annual_first_year": int(annual.index[0]), "annual_last_year": int(annual.index[-1]),
    "annual_slope_decade": float(z[0] * 10),
    "trend_start": float(trend_start), "trend_end": float(trend_end),
    "seasonal_range": float(seas_idx.max() - seas_idx.min()),
    "seas_max_month": int(seas_idx.idxmax()), "seas_min_month": int(seas_idx.idxmin()),
    "resid_sd": float(np.nanstd(dec.resid)),
    "ses_alpha": float(ses_alpha), "rf_train_n": int(len(rf_rows)), "rf_oob_r2": float(rf.oob_score_), "hw_params": hw_par,
    "best": best,
    "reg": {"b0": float(reg.params["Intercept"]), "b1": float(b1), "se1": float(se1), "t": float(t_stat),
            "p": float(p_val), "df": dfe, "t_crit": float(t_crit), "R2": float(reg.rsquared),
            "adjR2": float(reg.rsquared_adj), "F": float(reg.fvalue), "F_p": float(reg.f_pvalue),
            "F_crit": float(F_crit), "df_model": int(reg.df_model), "s": float(np.sqrt(reg.mse_resid)),
            "SSR": float(reg.ess), "SSE": float(reg.ssr), "SST": float(reg.centered_tss),
            "per_decade": float(b1 * 120), "per_decade_lo": float((b1 - t_crit * se1) * 120),
            "per_decade_hi": float((b1 + t_crit * se1) * 120),
            "dw": float(dw), "hac_t": float(reg_hac.tvalues["t"]), "hac_p": float(reg_hac.pvalues["t"]),
            "hac_se": float(reg_hac.bse["t"]), "max_vif": float(max(vif2)), "vif_t": float(vif2[-1]),
            "cond_no": float(reg.condition_number)},
    "peak_month": f"{peak:%B %Y}", "peak_value": float(fc.loc[peak, "forecast"]),
    "peak_lo": float(fc.loc[peak, "lo95"]), "peak_hi": float(fc.loc[peak, "hi95"]),
    "trough_month": f"{fc['forecast'].idxmin():%B %Y}", "trough_value": float(fc["forecast"].min()),
    "fc_mean": float(fc["forecast"].mean()),
    "hottest_obs": f"{y.idxmax():%B %Y}", "hottest_obs_val": float(y.max()),
}
(OUT / "key.json").write_text(json.dumps(key, indent=2, default=float))
(OUT / "reg_summary.txt").write_text(reg.summary().as_text())
(OUT / "hw_summary.txt").write_text(hw.summary().as_text())
print(json.dumps({k: key[k] for k in ["best", "reg", "peak_month", "peak_value", "peak_lo", "peak_hi"]}, indent=1))
