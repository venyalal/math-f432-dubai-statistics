# MATH F432, Topic 1: multiple regression of Dubai residential sale prices (DLD, 2025).
# Usage: python3 topic1.py   (outputs written to out/topic1/)
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

ROOT = Path(__file__).parent
OUT = ROOT / "out" / "topic1"
OUT.mkdir(parents=True, exist_ok=True)
SEED, N_SAMPLE, ALPHA, N_SIM = 432, 1500, 0.05, 1000
Z = stats.norm.ppf(1 - ALPHA / 2)

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})
C_DATA, C_FIT, C_ALT = "#1f4e79", "#c0392b", "#e67e22"

# load and clean
raw = pd.read_parquet(ROOT / "data" / "dld_raw" / "dld_sales_transactions.parquet")
raw["instance_date"] = pd.to_datetime(raw["instance_date"], errors="coerce")
steps = [("All DLD sale records (2004 to 2026 snapshot)", len(raw))]

d = raw[raw["instance_date"].dt.year == 2025]
steps.append(("Registered in calendar year 2025", len(d)))
d = d[d["quality_flags"] == 0]
steps.append(("Passing all quality checks (price, area, date, price per sq ft)", len(d)))
d = d[(d["usage_label"] == "Residential") & d["property_type_label"].isin(["Unit", "Villa"])]
steps.append(("Residential flats and villas only", len(d)))
d = d[d["procedure_name_en"].isin(["Sell", "Sell - Pre registration"])]
steps.append(("Standard sale procedures (Sell, Sell - Pre-registration)", len(d)))
d = d[d["rooms_bucket"].notna()]
steps.append(("Bedroom count recorded", len(d)))
d = d[d["area_sqm"].between(20, 1500) & d["price_aed"].between(200_000, 50_000_000)]
steps.append(("Size 20 to 1,500 m² and price AED 0.2 to 50 million", len(d)))
d = d.drop_duplicates("transaction_id")
steps.append(("After removing duplicate transaction numbers (population N)", len(d)))

s = d.sample(N_SAMPLE, random_state=SEED).copy()
steps.append((f"Simple random sample without replacement (seed {SEED})", len(s)))

AREAS = {"Business Bay": "BusinessBay", "Marsa Dubai": "Marina", "Al Barsha South Fourth": "JVC"}
s = pd.DataFrame({
    "Price": s["price_aed"] / 1e6,
    "Size": s["area_sqm"],
    "Bedrooms": s["rooms_bucket"].astype(int),
    "Villa": (s["property_type_label"] == "Villa").astype(int),
    "OffPlan": (s["reg_type_label"] == "Off-Plan").astype(int),
    "Parking": s["has_parking"].astype(bool).astype(int),
    **{v: (s["area_name_en"] == k).astype(int) for k, v in AREAS.items()},
    "area_name": s["area_name_en"], "date": s["instance_date"].dt.date,
    "transaction_id": s["transaction_id"],
}).reset_index(drop=True)
s.to_csv(ROOT / "data" / "topic1_sample.csv", index=False)
n = len(s)

XVARS = ["Size", "Bedrooms", "Villa", "OffPlan", "Parking", "BusinessBay", "Marina", "JVC"]
NUM = ["Price"] + XVARS

# descriptives and correlation
desc = s[NUM].describe().T[["mean", "std", "min", "50%", "max"]]
desc.columns = ["Mean", "Std dev", "Min", "Median", "Max"]
corr = s[NUM].corr()

# simple regression
srm = smf.ols("Price ~ Size", s).fit()

# multiple regression
FORM = "Price ~ " + " + ".join(XVARS)
m = smf.ols(FORM, s).fit()
p = int(m.df_model); dfe = int(m.df_resid)
SSR, SSE, SST = m.ess, m.ssr, m.centered_tss
MSR, MSE = SSR / p, SSE / dfe
F = MSR / MSE
F_crit = stats.f.ppf(1 - ALPHA, p, dfe)
t_crit = stats.t.ppf(1 - ALPHA / 2, dfe)
anova = pd.DataFrame({
    "df": [p, dfe, n - 1], "SS": [SSR, SSE, SST], "MS": [MSR, MSE, np.nan],
    "F": [F, np.nan, np.nan], "p-value": [m.f_pvalue, np.nan, np.nan]},
    index=["Regression", "Error", "Total"])
ci = m.conf_int(ALPHA)
coef = pd.DataFrame({"b": m.params, "s_b": m.bse, "t": m.tvalues, "p": m.pvalues,
                     "lo95": ci[0], "hi95": ci[1]})
coef["Decision"] = np.where(coef["t"].abs() > t_crit, "Reject H0", "Do not reject H0")

# partial F-test for the three area dummies
m_noarea = smf.ols("Price ~ Size + Bedrooms + Villa + OffPlan + Parking", s).fit()
q = 3
F_area = ((m_noarea.ssr - SSE) / q) / MSE
F_area_crit = stats.f.ppf(1 - ALPHA, q, dfe)
p_area = stats.f.sf(F_area, q, dfe)

# diagnostics
X = sm.add_constant(s[XVARS])
vif = pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])], index=XVARS)
infl = m.get_influence()
cooks = infl.cooks_distance[0]
std_res = infl.resid_studentized_internal
lev = infl.hat_matrix_diag
cut = 4 / n
n_infl = int((cooks > cut).sum())
top_infl = s.assign(CooksD=cooks, StdResid=std_res, Leverage=lev, Fitted=m.fittedvalues) \
            .sort_values("CooksD", ascending=False).head(5)
m_trim = smf.ols(FORM, s[cooks <= cut]).fit()
bp_lm, bp_p, _, _ = het_breuschpagan(m.resid, X)
jb, jb_p, skew, kurt = jarque_bera(m.resid)
dw = durbin_watson(m.resid)
m_hc3 = smf.ols(FORM, s).fit(cov_type="HC3")
m_log = smf.ols("np.log(Price) ~ np.log(Size) + " + " + ".join(XVARS[1:]), s).fit()

# prediction for one property profile
new = pd.DataFrame([{"Size": 110, "Bedrooms": 2, "Villa": 0, "OffPlan": 1, "Parking": 1,
                     "BusinessBay": 1, "Marina": 0, "JVC": 0}])
pr = m.get_prediction(new).summary_frame(alpha=ALPHA).iloc[0]

# estimation of the population mean price: sample mean vs regression estimator (auxiliary x = Size)
pop_y = (d["price_aed"] / 1e6).to_numpy()
pop_x = d["area_sqm"].to_numpy()
N = len(pop_y)
Y_bar, X_bar = pop_y.mean(), pop_x.mean()
fpc = 1 - n / N


def estimators(y, x):
    ybar, xbar = y.mean(), x.mean()
    sy2, sx2 = y.var(ddof=1), x.var(ddof=1)
    sxy = np.cov(x, y, ddof=1)[0, 1]
    b = sxy / sx2
    r2 = sxy ** 2 / (sx2 * sy2)
    se_mean = np.sqrt(fpc * sy2 / len(y))
    y_lr = ybar + b * (X_bar - xbar)
    se_lr = np.sqrt(fpc / len(y) * sy2 * (1 - r2))
    return ybar, se_mean, y_lr, se_lr, b, r2, xbar, sy2


ybar, se_mean, y_lr, se_lr, b_lr, r2_lr, xbar, sy2 = estimators(s["Price"].to_numpy(), s["Size"].to_numpy())
est = pd.DataFrame({
    "Estimate": [ybar, y_lr],
    "Std error": [se_mean, se_lr],
    "95% CI low": [ybar - Z * se_mean, y_lr - Z * se_lr],
    "95% CI high": [ybar + Z * se_mean, y_lr + Z * se_lr],
    "Error (estimate - true)": [ybar - Y_bar, y_lr - Y_bar]},
    index=["Sample mean", "Regression estimator"])

rng = np.random.default_rng(SEED)
sim = np.empty((N_SIM, 4))
for i in range(N_SIM):
    idx = rng.choice(N, n, replace=False)
    a, sa, c, sc, *_ = estimators(pop_y[idx], pop_x[idx])
    sim[i] = a, sa, c, sc
sim = pd.DataFrame(sim, columns=["mean", "se_mean", "lr", "se_lr"])
sim_tab = pd.DataFrame({
    "Average estimate": [sim["mean"].mean(), sim["lr"].mean()],
    "Bias": [sim["mean"].mean() - Y_bar, sim["lr"].mean() - Y_bar],
    "Empirical MSE": [((sim["mean"] - Y_bar) ** 2).mean(), ((sim["lr"] - Y_bar) ** 2).mean()],
    "95% CI coverage (%)": [100 * (abs(sim["mean"] - Y_bar) <= Z * sim["se_mean"]).mean(),
                            100 * (abs(sim["lr"] - Y_bar) <= Z * sim["se_lr"]).mean()]},
    index=["Sample mean", "Regression estimator"])

# figures
def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig)


fig, ax = plt.subplots(figsize=(7.2, 3.5))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(NUM))); ax.set_xticklabels(NUM, rotation=30, ha="right")
ax.set_yticks(range(len(NUM))); ax.set_yticklabels(NUM); ax.grid(False)
for i in range(len(NUM)):
    for j in range(len(NUM)):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(v) > 0.6 else "black")
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
save(fig, "fig_corr.png")

fig, ax = plt.subplots(figsize=(7.2, 2.4))
for v, col, lab in [(0, C_DATA, "Flat"), (1, C_ALT, "Villa")]:
    sub = s[s["Villa"] == v]
    ax.scatter(sub["Size"], sub["Price"], s=6, alpha=0.5, color=col, label=lab)
xs = np.linspace(s["Size"].min(), s["Size"].max(), 100)
ax.plot(xs, srm.params["Intercept"] + srm.params["Size"] * xs, color=C_FIT, lw=1.6,
        label=f"ŷ = {srm.params['Intercept']:.3f} + {srm.params['Size']:.4f} Size  (r² = {srm.rsquared:.3f})")
ax.set_xlabel("Size (m²)"); ax.set_ylabel("Price (AED million)"); ax.legend(frameon=False, fontsize=7)
save(fig, "fig_scatter.png")

fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.0))
axs[0, 0].scatter(m.fittedvalues, std_res, s=5, alpha=0.5, color=C_DATA)
axs[0, 0].axhline(0, color=C_FIT, lw=1)
for k in (-2, 2):
    axs[0, 0].axhline(k, color="grey", ls="--", lw=0.7)
axs[0, 0].set(xlabel="Fitted price ŷ (AED million)", ylabel="Standardised residual", title="(a) Residuals against fitted values")
axs[0, 1].scatter(s["Size"], std_res, s=5, alpha=0.5, color=C_DATA)
axs[0, 1].axhline(0, color=C_FIT, lw=1)
axs[0, 1].set(xlabel="Size (m²)", ylabel="Standardised residual", title="(b) Residuals against Size")
(osm, osr), (sl, ic, _) = stats.probplot(std_res, dist="norm")
axs[1, 0].scatter(osm, osr, s=5, color=C_DATA); axs[1, 0].plot(osm, sl * osm + ic, color=C_FIT, lw=1)
axs[1, 0].set(xlabel="Theoretical normal quantile", ylabel="Standardised residual", title="(c) Normal probability plot")
axs[1, 1].hist(std_res, bins=50, color=C_DATA, alpha=0.8)
axs[1, 1].set(xlabel="Standardised residual", ylabel="Frequency", title="(d) Histogram of residuals")
save(fig, "fig_resid.png")

fig, ax = plt.subplots(figsize=(7.2, 2.2))
ax.vlines(np.arange(n), 0, cooks, color=C_DATA, lw=0.7)
ax.axhline(cut, color=C_FIT, ls="--", lw=1, label=f"4/n = {cut:.4f}")
ax.set(xlabel="Observation index", ylabel="Cook's D"); ax.legend(frameon=False)
save(fig, "fig_cooks.png")

fig, ax = plt.subplots(figsize=(7.2, 2.1))
bins = np.linspace(min(sim["mean"].min(), sim["lr"].min()), max(sim["mean"].max(), sim["lr"].max()), 45)
ax.hist(sim["mean"], bins=bins, alpha=0.55, color=C_ALT, label="Sample mean ȳ")
ax.hist(sim["lr"], bins=bins, alpha=0.55, color=C_DATA, label="Regression estimator ȳ_lr")
ax.axvline(Y_bar, color=C_FIT, lw=1.5, label=f"True population mean = {Y_bar:.4f}")
ax.set(xlabel="Estimate of mean price (AED million)", ylabel="Frequency")
ax.legend(frameon=False, fontsize=7)
save(fig, "fig_sim.png")

# save tables and key numbers
pd.DataFrame(steps, columns=["Step", "Rows remaining"]).to_csv(OUT / "cleaning.csv", index=False)
desc.to_csv(OUT / "descriptives.csv"); corr.to_csv(OUT / "correlation.csv")
coef.to_csv(OUT / "coefficients.csv"); anova.to_csv(OUT / "anova.csv")
vif.rename("VIF").to_csv(OUT / "vif.csv")
top_infl.to_csv(OUT / "top_influential.csv", index=False)
compare = pd.DataFrame({"Full model": m.params, "Without D>4/n": m_trim.params,
                        "HC3 robust s_b": m_hc3.bse, "HC3 p": m_hc3.pvalues})
compare.to_csv(OUT / "robustness.csv")
est.to_csv(OUT / "mean_estimation.csv"); sim_tab.to_csv(OUT / "mean_simulation.csv")

key = {
    "n": n, "frame_n": int(N),
    "cat_counts": {"Villa": int(s["Villa"].sum()), "OffPlan": int(s["OffPlan"].sum()),
                   "Parking": int(s["Parking"].sum()), "BusinessBay": int(s["BusinessBay"].sum()),
                   "Marina": int(s["Marina"].sum()), "JVC": int(s["JVC"].sum()),
                   "Other": int(n - s[["BusinessBay", "Marina", "JVC"]].sum().sum()),
                   "n_areas": int(s["area_name"].nunique())},
    "simple": {"b0": srm.params["Intercept"], "se0": srm.bse["Intercept"], "t0": srm.tvalues["Intercept"],
               "p0": srm.pvalues["Intercept"], "b1": srm.params["Size"], "se1": srm.bse["Size"],
               "t": srm.tvalues["Size"], "p": srm.pvalues["Size"], "R2": srm.rsquared,
               "F": srm.fvalue, "s": float(np.sqrt(srm.mse_resid)), "SSR": srm.ess, "SST": srm.centered_tss},
    "multi": {"R2": m.rsquared, "adjR2": m.rsquared_adj, "s": float(np.sqrt(MSE)), "p": p, "dfe": dfe,
              "SSR": SSR, "SSE": SSE, "SST": SST, "MSR": MSR, "MSE": MSE, "F": F, "F_p": m.f_pvalue,
              "F_crit": F_crit, "t_crit": t_crit, "R2_hand": SSR / SST, "F_hand": MSR / MSE,
              "adjR2_hand": 1 - (1 - SSR / SST) * (n - 1) / dfe},
    "area_test": {"F": F_area, "F_crit": F_area_crit, "p": p_area, "SSE_reduced": m_noarea.ssr, "q": q},
    "diag": {"bp_lm": bp_lm, "bp_p": bp_p, "jb": jb, "jb_p": jb_p, "skew": skew, "kurt": kurt, "dw": dw,
             "n_infl": n_infl, "cut": cut, "max_cooks": float(cooks.max()), "n_cooks_gt1": int((cooks > 1).sum()),
             "trim_R2": m_trim.rsquared, "trim_n": int(m_trim.nobs), "max_vif": float(vif.max()),
             "log_R2": m_log.rsquared, "log_b_size": m_log.params["np.log(Size)"],
             "n_std_gt3": int((np.abs(std_res) > 3).sum())},
    "pred": {"x": new.iloc[0].to_dict(), "yhat": pr["mean"], "ci": [pr["mean_ci_lower"], pr["mean_ci_upper"]],
             "pi": [pr["obs_ci_lower"], pr["obs_ci_upper"]], "se_fit": pr["mean_se"]},
    "popmean": {"N": int(N), "Y_bar": Y_bar, "X_bar": X_bar, "x_bar": xbar, "fpc": fpc, "z": Z,
                "ybar": ybar, "se_mean": se_mean, "y_lr": y_lr, "se_lr": se_lr, "b": b_lr, "r2": r2_lr,
                "r": float(np.sqrt(r2_lr)), "sy2": sy2, "RE": se_mean ** 2 / se_lr ** 2,
                "n_sim": N_SIM, "sim_RE": float(sim_tab.loc["Sample mean", "Empirical MSE"]
                                                / sim_tab.loc["Regression estimator", "Empirical MSE"])},
}
(OUT / "key.json").write_text(json.dumps(key, indent=2, default=float))
(OUT / "ols_summary.txt").write_text(m.summary().as_text())

pd.set_option("display.width", 200)
print(pd.DataFrame(steps, columns=["Step", "Rows"]))
print(coef.round(4)); print(anova)
print(est.round(5)); print(sim_tab.round(6))
print(json.dumps(key["popmean"], indent=1, default=float))
