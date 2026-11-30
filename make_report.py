# Builds the assignment PDF from the outputs of topic1.py and topic2.py.
# All numbers in the text are read from out/*/key.json and out/*/*.csv.
# Usage: python3 make_report.py "<code link>"
import json
import subprocess
import sys
from pathlib import Path

import html as htmlmod

import pandas as pd
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).parent
O1, O2 = ROOT / "out" / "topic1", ROOT / "out" / "topic2"
CODE_LINK = sys.argv[1] if len(sys.argv) > 1 else "&lt;link&gt;"
if CODE_LINK.startswith("http"):
    CODE_LINK = f"<a href='{CODE_LINK}'>{CODE_LINK}</a>"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PDF = ROOT / "MATH_F432_Assignment_2024A7PS0318U.pdf"

k1 = json.loads((O1 / "key.json").read_text())
k2 = json.loads((O2 / "key.json").read_text())
M, S, D, P, A, PM = k1["multi"], k1["simple"], k1["diag"], k1["pred"], k1["area_test"], k1["popmean"]
R = k2["reg"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
H0, H1 = "H<sub>0</sub>", "H<sub>1</sub>"

# table and figure numbers, in order of appearance
TAB_ORDER = ["clean", "vars", "desc", "simple", "coef", "anova", "vif", "top", "sens", "pred", "est", "sim",
             "clim", "rc", "sb", "fc"]
FIG_ORDER = ["corr", "scatter", "resid", "cooks", "sim", "ts", "decomp", "annual", "smooth", "regfit", "forecast"]
T = {k: i + 1 for i, k in enumerate(TAB_ORDER)}
F = {k: i + 1 for i, k in enumerate(FIG_ORDER)}


def f(x, d=3):
    return f"{x:,.{d}f}"


def pv(p):
    return "&lt; 0.0001" if p < 1e-4 else f"{p:.4f}"


def aed(x_millions):
    return f"AED {abs(x_millions) * 1e6:,.0f}"


def table(key, df, caption, fmt=None, index=True, note=None):
    fmt = fmt or {}
    h = ["<div class='tbl'><table>", f"<caption>Table {T[key]}. {caption}</caption>", "<thead><tr>"]
    if index:
        h.append(f"<th class='l'>{df.index.name or ''}</th>")
    text_cols = {c for c in df.columns if df[c].map(lambda v: isinstance(v, str)).all()}
    h += [f"<th class='l'>{c}</th>" if c in text_cols else f"<th>{c}</th>" for c in df.columns]
    h.append("</tr></thead><tbody>")
    for idx, row in df.iterrows():
        h.append("<tr>")
        if index:
            h.append(f"<td class='l'>{idx}</td>")
        for c in df.columns:
            v = row[c]
            if isinstance(v, str):
                h.append(f"<td class='l'>{v}</td>")
            elif pd.isna(v):
                h.append("<td></td>")
            else:
                h.append(f"<td>{fmt.get(c, lambda x: f(x, 3))(v)}</td>")
        h.append("</tr>")
    h.append("</tbody></table>")
    if note:
        h.append(f"<p class='note'>{note}</p>")
    h.append("</div>")
    return "\n".join(h)


def fig(key, path, caption):
    return (f"<figure><img src='{path.as_uri()}'>"
            f"<figcaption>Figure {F[key]}. {caption}</figcaption></figure>")


num = lambda d: (lambda x: f(x, d))

# ---------------- Topic 1 tables
clean = pd.read_csv(O1 / "cleaning.csv").set_index("Step")
clean.index.name = "Cleaning step"
t_clean = table("clean", clean, "Data cleaning and sampling", {"Rows remaining": lambda x: f"{int(x):,}"})

vars_df = pd.DataFrame([
    ["Price", "Registered sale price", "AED million", "Dependent variable"],
    ["Size", "Registered procedure area", "m²", "Quantitative"],
    ["Bedrooms", "0 = studio, 1 to 5 (5 = five or more)", "count", "Quantitative"],
    ["Villa", "1 if villa, 0 if flat", "dummy", "Property type"],
    ["OffPlan", "1 if off-plan (pre-registration) sale, 0 if ready", "dummy", "Market segment"],
    ["Parking", "1 if a parking bay is registered with the unit", "dummy", "Amenity"],
    ["BusinessBay", "1 if area is Business Bay", "dummy", "Location"],
    ["Marina", "1 if area is Marsa Dubai (Dubai Marina)", "dummy", "Location"],
    ["JVC", "1 if area is Al Barsha South Fourth (Jumeirah Village Circle)", "dummy", "Location"],
], columns=["Variable", "Definition", "Unit", "Role"]).set_index("Variable")
t_vars = table("vars", vars_df, "Variables used in the regression (base location: all other areas in the sample)")

desc = pd.read_csv(O1 / "descriptives.csv", index_col=0)
desc.index.name = "Variable"
t_desc = table("desc", desc, f"Descriptive statistics (n = {k1['n']:,}); for a dummy variable the mean is the sample proportion")

simple_df = pd.DataFrame({"Coefficient": [S["b0"], S["b1"]], "Std error": [S["se0"], S["se1"]],
                          "t": [S["t0"], S["t"]], "p-value": [S["p0"], S["p"]]}, index=["Intercept", "Size"])
simple_df.index.name = "Term"
t_simple = table("simple", simple_df, "Simple linear regression of Price on Size",
                 {"Coefficient": num(4), "Std error": num(5), "t": num(3), "p-value": pv},
                 note=f"r² = {f(S['R2'], 4)}, s = {f(S['s'], 4)}, F = {f(S['F'], 2)}, n = {k1['n']:,}.")

coef = pd.read_csv(O1 / "coefficients.csv", index_col=0)
coef["Decision"] = coef["Decision"].str.replace("H0", "H<sub>0</sub>")
coef = coef.rename(columns={"b": "b<sub>i</sub>", "s_b": "s<sub>b<sub>i</sub></sub>", "p": "p-value",
                            "lo95": "95% CI lower", "hi95": "95% CI upper"})
coef.index.name = "Term"
t_coef = table("coef", coef, f"Multiple regression coefficients and individual t-tests ({H0}: β<sub>i</sub> = 0)",
               {"b<sub>i</sub>": num(4), "s<sub>b<sub>i</sub></sub>": num(4), "t": num(3), "p-value": pv,
                "95% CI lower": num(4), "95% CI upper": num(4)},
               note=f"Critical value t<sub>0.025, {M['dfe']}</sub> = {f(M['t_crit'], 4)}. "
                    f"R² = {f(M['R2'], 4)}, adjusted R² = {f(M['adjR2'], 4)}, s = {f(M['s'], 4)}.")

anova = pd.read_csv(O1 / "anova.csv", index_col=0)
anova.index.name = "Source"
t_anova = table("anova", anova, "Analysis of variance for the multiple regression",
                {"df": lambda x: f"{int(x):,}", "SS": num(3), "MS": num(4), "F": num(2), "p-value": pv},
                note=f"Critical value F<sub>0.05; {M['p']}, {M['dfe']}</sub> = {f(M['F_crit'], 4)}.")

vif = pd.read_csv(O1 / "vif.csv", index_col=0)
vif.index.name = "Predictor"
vif["Assessment"] = ["Moderate (above 2.5)" if v > 2.5 else "Low" for v in vif["VIF"]]
t_vif = table("vif", vif, "Variance inflation factors", {"VIF": num(2)})

top = pd.read_csv(O1 / "top_influential.csv")
top = top[["Price", "Size", "Bedrooms", "Villa", "OffPlan", "area_name", "Fitted", "StdResid", "Leverage", "CooksD"]]
top = top.rename(columns={"area_name": "Area", "StdResid": "Std. residual", "Leverage": "Hat value",
                          "CooksD": "Cook's D", "Fitted": "ŷ"})
top.index = range(1, len(top) + 1)
top.index.name = "Rank"
t_top = table("top", top, "The five most influential observations",
              {"Price": num(2), "Size": num(1), "Bedrooms": lambda x: f"{int(x)}", "Villa": lambda x: f"{int(x)}",
               "OffPlan": lambda x: f"{int(x)}", "ŷ": num(2), "Std. residual": num(2), "Hat value": num(3),
               "Cook's D": num(3)})

sens = pd.read_csv(O1 / "robustness.csv", index_col=0)
sens_raw = sens.copy()
sens = sens.rename(columns={"Full model": "b, full sample (n = 1,500)",
                            "Without D>4/n": f"b, excluding D &gt; 4/n (n = {D['trim_n']:,})",
                            "HC3 robust s_b": "HC3 s<sub>b</sub>", "HC3 p": "HC3 p-value"})
sens.index.name = "Term"
t_sens = table("sens", sens, "Sensitivity analysis: refit without influential observations, and "
                             "heteroscedasticity-consistent (HC3) standard errors",
               {c: (pv if "p-value" in c else num(4)) for c in sens.columns})

pred_df = pd.DataFrame({"Point estimate ŷ": [P["yhat"]], "95% CI lower": [P["ci"][0]], "95% CI upper": [P["ci"][1]],
                        "95% PI lower": [P["pi"][0]], "95% PI upper": [P["pi"][1]]}, index=["Price (AED million)"])
pred_df.index.name = ""
s_pred = (P["se_fit"] ** 2 + M["s"] ** 2) ** 0.5
t_pred = table("pred", pred_df, "Prediction for a 110 m², two-bedroom, off-plan flat with parking in Business Bay",
               {c: num(3) for c in pred_df.columns},
               note=f"Standard error of the mean response s<sub>ŷ</sub> = {f(P['se_fit'], 4)}; standard error of "
                    f"an individual prediction = (s<sub>ŷ</sub>² + s²)<sup>1/2</sup> = {f(s_pred, 4)}.")

est = pd.read_csv(O1 / "mean_estimation.csv", index_col=0)
est.columns = ["Estimate", "Std error", "95% CI lower", "95% CI upper", "Error (estimate minus Ȳ)"]
est.index.name = "Estimator"
t_est = table("est", est, f"Estimates of the population mean price from the realised sample (AED million)",
              {c: num(4) for c in est.columns},
              note=f"True population mean Ȳ = {f(PM['Y_bar'], 4)}; N = {PM['N']:,}; n = {k1['n']:,}; "
                   f"finite population correction 1 − n/N = {f(PM['fpc'], 4)}; X̄ = {f(PM['X_bar'], 2)} m², "
                   f"x̄ = {f(PM['x_bar'], 2)} m²; b = {f(PM['b'], 5)}; r = {f(PM['r'], 4)}. "
                   f"Intervals use z = {f(PM['z'], 2)}.")

sim = pd.read_csv(O1 / "mean_simulation.csv", index_col=0)
sim.index.name = "Estimator"
t_sim = table("sim", sim, f"Repeated sampling: {PM['n_sim']:,} simple random samples of n = {k1['n']:,} from the population",
              {"Average estimate": num(4), "Bias": num(5), "Empirical MSE": num(6), "95% CI coverage (%)": num(1)},
              note=f"Empirical MSE = average of (estimate − Ȳ)² over the {PM['n_sim']:,} samples. "
                   f"Ratio of empirical MSEs (sample mean to regression estimator) = {f(PM['sim_RE'], 3)}.")

# ---------------- Topic 2 tables
clim = pd.read_csv(O2 / "monthly_climatology.csv", index_col=0)
clim.index = MONTHS
clim.index.name = "Month"
clim.columns = ["Mean (°C)", "Std dev", "Min", "Max", "Seasonal index"]
t_clim = table("clim", clim, f"Monthly means, {k2['start']} to {k2['end']}, with additive seasonal indices",
               {c: num(2) for c in clim.columns})

rc = pd.read_csv(O2 / "regression_coefs.csv", index_col=0)
rc.index = ["Intercept (January level)"] + [f"{m} dummy" for m in MONTHS[1:]] + ["t (trend, per month)"]
rc.columns = ["b", "s<sub>b</sub>", "t", "p-value"]
rc.index.name = "Term"
small = lambda x: f(x, 6) if abs(x) < 0.01 else f(x, 4)
t_rc = table("rc", rc, "Trend and seasonal regression on the full series (January is the base month)",
             {"b": small, "s<sub>b</sub>": small, "t": num(3), "p-value": pv},
             note=f"n = {k2['n']}, R² = {f(R['R2'], 4)}, adjusted R² = {f(R['adjR2'], 4)}, s = {f(R['s'], 4)} °C, "
                  f"F = {f(R['F'], 2)} (F<sub>0.05; {R['df_model']}, {R['df']}</sub> = {f(R['F_crit'], 3)}), "
                  f"Durbin-Watson statistic = {f(R['dw'], 3)}.")

sb = pd.read_csv(O2 / "scoreboard.csv", index_col=0)
sb.index.name = "Method"
RF = [i for i in sb.index if i.startswith("Random forest")][0]
low_all = all(sb[c].idxmin() == k2["best"] for c in sb.columns if c.startswith("Holdout"))
t_sb = table("sb", sb, f"Forecast accuracy. Training: one-step-ahead fit, {k2['start']} to {k2['train_end']} "
                       f"({k2['train_n']} months). Holdout: 12-step-ahead forecast, {k2['test_start']} to {k2['test_end']}",
             {c: num(3) for c in sb.columns},
             note="MAD in °C, MSE in °C², MAPE in %. The training columns for the random forest are out-of-bag "
                  f"errors for the {k2['rf_train_n']} months with a 12-month lag available, whereas the training "
                  "columns for the other methods are one-step-ahead fitted errors.")

fc = pd.read_csv(O2 / "forecast.csv", index_col=0, parse_dates=True)
fct = fc[["forecast", "lo95", "hi95", "forecast_alt", "lo95_alt", "hi95_alt"]].copy()
fct.index = fct.index.strftime("%B %Y")
fct.index.name = "Month"
fct.columns = ["Holt-Winters ŷ", "95% lower", "95% upper", "Regression ŷ", "95% lower ", "95% upper "]
t_fc = table("fc", fct, "Twelve-month forecasts with 95% prediction intervals (both seasonal models refitted on all 202 months)",
             {c: num(2) for c in fct.columns},
             note="Holt-Winters interval: 2.5th and 97.5th percentiles of 5,000 simulated future paths. "
                  "Regression interval: ŷ ± t<sub>0.025</sub> s<sub>pred</sub>.")

# ---------------- values used in the text
cc = k1["cat_counts"]
coefs = pd.read_csv(O1 / "coefficients.csv", index_col=0)
corr = pd.read_csv(O1 / "correlation.csv", index_col=0)
b = coefs["b"]
sig = [t for t in coefs.index[1:] if coefs.loc[t, "p"] < 0.05]
nsig = [t for t in coefs.index[1:] if coefs.loc[t, "p"] >= 0.05]
hw = k2["hw_params"]
fc_gap = (fc["forecast"] - fc["forecast_alt"]).mean()
half_width = ((fc["hi95"] - fc["lo95"]) / 2).mean()
second = fc["forecast"].sort_values(ascending=False).index[1]
est_raw = pd.read_csv(O1 / "mean_estimation.csv", index_col=0)
e_mean, e_lr = est_raw.loc["Sample mean"], est_raw.loc["Regression estimator"]
mean_covers = e_mean["95% CI low"] <= PM["Y_bar"] <= e_mean["95% CI high"]
lr_covers = e_lr["95% CI low"] <= PM["Y_bar"] <= e_lr["95% CI high"]
cov_mean = pd.read_csv(O1 / "mean_simulation.csv", index_col=0).loc["Sample mean", "95% CI coverage (%)"]
miss_sentence = ("" if mean_covers else
                 "The failure of the sample-mean interval to contain Ȳ is attributable to chance in this single sample, "
                 f"since across the {PM['n_sim']:,} repeated samples its 95% intervals covered Ȳ in {cov_mean:.1f}% of "
                 "cases, which is close to the nominal level of 95%. ")
top1 = top.iloc[0]
raw1 = htmlmod.escape((O1 / "ols_summary.txt").read_text())
raw2a = htmlmod.escape((O2 / "reg_summary.txt").read_text())
raw2b = htmlmod.escape((O2 / "hw_summary.txt").read_text())
COND_WARN = "The condition number is large"
cond1 = (" The large condition number reported by statsmodels reflects the scale of Size (measured in square "
         "metres) rather than severe collinearity, since all variance inflation factors are below 5."
         if COND_WARN in raw1 and D["max_vif"] < 5 else "")
cond2 = (f" The large condition number reported by statsmodels ({R['cond_no']:,.0f}) reflects the scale of the time "
         f"index t, which runs from 1 to {k2['n']}, rather than collinearity, since the variance inflation factor of t "
         f"is {R['vif_t']:.2f} and the largest variance inflation factor in the model is {R['max_vif']:.2f}."
         if COND_WARN in raw2a and R["max_vif"] < 5 else "")
BED_WORDS = {0: "studio", 1: "one-bedroom", 2: "two-bedroom", 3: "three-bedroom", 4: "four-bedroom", 5: "five-bedroom"}
top1_type = "villa" if top1["Villa"] == 1 else "flat"
top1_desc = f"{BED_WORDS[int(top1['Bedrooms'])]} {top1_type} in {top1['Area']}"


def join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


html = f"""<!doctype html><html><head><meta charset='utf-8'><title>MATH F432 Assignment</title>
<meta name='author' content='Venya Lal'>
<style>
@page {{ size: A4; margin: 14mm 15mm 14mm 15mm; }}
body {{ font-family: 'Times New Roman', Times, serif; font-size: 10.5pt; line-height: 1.36; color: #111; }}
h1 {{ font-size: 15pt; margin: 6px 0 2px 0; }}
h2 {{ break-after: avoid; font-size: 13pt; border-bottom: 1.5px solid #1f4e79; padding-bottom: 2px; margin: 16px 0 6px; color: #1f4e79; }}
h3 {{ font-size: 11.2pt; margin: 11px 0 4px; break-after: avoid; }}
h4 {{ font-size: 10.5pt; margin: 8px 0 3px; font-style: italic; break-after: avoid; }}
p {{ margin: 3px 0 6px; text-align: justify; }}
.id {{ font-size: 11.5pt; font-weight: bold; line-height: 1.5; }}
.sub {{ font-size: 10pt; color: #333; margin-bottom: 8px; }}
.tbl {{ margin: 6px 0 8px; break-inside: avoid; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.8pt; }}
caption {{ caption-side: top; text-align: left; font-weight: bold; font-size: 9.3pt; padding-bottom: 3px; }}
th {{ border-top: 1.4px solid #111; border-bottom: 0.8px solid #111; padding: 2px 5px; text-align: right; background: #eef3f8; }}
th.l, td.l {{ text-align: left; }}
td {{ padding: 1.5px 5px; text-align: right; border-bottom: 0.3px solid #ddd; }}
tbody tr:last-child td {{ border-bottom: 1.4px solid #111; }}
.note {{ font-size: 8.4pt; color: #333; margin: 2px 0 0; text-align: left; }}
figure {{ margin: 6px 0 8px; text-align: center; break-inside: avoid; }}
figure img {{ width: 100%; }}
figcaption {{ font-size: 9pt; font-weight: bold; margin-top: 2px; text-align: left; }}
.box {{ border-left: 3px solid #1f4e79; background: #f5f8fb; padding: 4px 9px; margin: 6px 0; break-inside: avoid; }}
.box p {{ margin: 2px 0; }}
.eq {{ text-align: left; margin: 3px 0 3px 1.5em; }}
.pb {{ break-before: page; }}
.ref p {{ padding-left: 2em; text-indent: -2em; text-align: left; }}
.rawblock {{ border: 0.8px solid #888; background: #fafafa; padding: 5px 8px; margin: 8px 0; break-inside: avoid; }}
.rawtitle {{ font-weight: bold; font-size: 9.3pt; margin-bottom: 3px; }}
.rawlabel {{ font-size: 8.6pt; font-style: italic; margin: 4px 0 1px; }}
pre {{ font-family: Menlo, Consolas, 'Courier New', monospace; font-size: 7.5pt; line-height: 1.12; margin: 0; break-inside: avoid; }}
.qline {{ font-weight: bold; margin: 2px 0 5px; text-align: left; }}
code {{ font-size: 9pt; }}
</style></head><body>

<div class='id'>NAME: Venya Lal<br>ID NO: 2024A7PS0318U</div>
<h1>MATH F432 Applied Statistical Methods: Assignment</h1>
<div class='sub'>BITS Pilani, Dubai Campus. Reference text: Anderson et al. (2014), <i>Statistics for Business and
Economics</i>, 13th edition, referred to below as TB1. A significance level of α = 0.05 is used throughout.</div>

<!-- TOPIC 1 -->
<h2>TOPIC 1: Multiple Regression. What drives Dubai property prices?</h2>

<h3>1.1 Question and dataset</h3>
<p class='qline'>Question: Which property characteristics explain the registered sale price of Dubai residential property in 2025?</p>
<p>The analysis examines which characteristics of a Dubai residential property explain its registered sale price.
The characteristics considered are floor area, number of bedrooms, property type, off-plan status, parking and
location. The association of each with price is estimated with the others held constant, and the sample is also used to estimate the
mean price of the whole 2025 market.</p>
<h4>Dataset</h4>
<p>The data are the sale transactions registered with the Dubai Land Department (DLD), originally published on the
Dubai Pulse open-data portal as <i>dld_transactions-open</i>. The portal has since migrated to data.dubai, where bulk
download requires registration. A public CC-BY-4.0 mirror of the same DLD records was therefore used:
<code>huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions</code>, which holds 1,382,848
sale records from 2004 to 2 November 2026. Transactions registered in 2025 were cleaned as shown in Table {T['clean']}.
The cleaned set of N = {k1['frame_n']:,} transactions is treated as the finite population, and a simple random sample of
n = {k1['n']:,} was drawn from it without replacement (seed 432). The sample covers {cc['n_areas']} DLD areas, with
{cc['BusinessBay']} transactions in Business Bay, {cc['Marina']} in Dubai Marina, {cc['JVC']} in Jumeirah Village Circle
(JVC) and {cc['Other']:,} elsewhere. It contains {cc['Villa']} villas and {cc['OffPlan']:,} off-plan sales.</p>
{t_clean}
{t_vars}

<h3>1.2 Software used</h3>
<p>The analysis was carried out in Python 3.13. Data were cleaned with pandas. Regression models, analysis of variance,
variance inflation factors, influence measures and prediction intervals were obtained with statsmodels 0.14, and
critical values with SciPy. The sampling estimators and the repeated-sampling study were programmed in NumPy, and
figures were drawn with matplotlib. The code is in <code>topic1.py</code>; the fixed seed reproduces the sample exactly.</p>

<h3>1.3 Output</h3>
{t_desc}
{fig('corr', O1 / 'fig_corr.png', 'Correlation matrix of price and the eight predictors')}
{fig('scatter', O1 / 'fig_scatter.png', 'Price against size, with the fitted simple regression line')}
{t_simple}
{t_coef}
{t_anova}
{t_vif}
{fig('resid', O1 / 'fig_resid.png', 'Residual analysis for the multiple regression model')}
{fig('cooks', O1 / 'fig_cooks.png', "Cook's distance for each observation; the dashed line marks 4/n")}
{t_top}
{t_sens}
{t_pred}

<h4>Estimating the population mean price</h4>
<p>The population mean price Ȳ is estimated by the sample mean ȳ and by the regression estimator that uses Size as the
auxiliary variable x. With X̄ the population mean size, x̄ the sample mean size and b = s<sub>xy</sub>/s<sub>x</sub>²,</p>
<p class='eq'>ȳ<sub>lr</sub> = ȳ + b(X̄ − x̄), &nbsp;&nbsp; SE(ȳ) = [(1 − n/N) s<sub>y</sub>²/n]<sup>1/2</sup>,
&nbsp;&nbsp; SE(ȳ<sub>lr</sub>) = [(1 − n/N) s<sub>y</sub>²(1 − r²)/n]<sup>1/2</sup>.</p>
{t_est}
{t_sim}
{fig('sim', O1 / 'fig_sim.png', f"Sampling distributions of the two estimators over {PM['n_sim']:,} simple random samples")}
<div class='rawblock'><div class='rawtitle'>Software output (Python, statsmodels)</div>
<div class='rawlabel'>OLS summary of the multiple regression (n = {k1['n']:,})</div>
<pre>{raw1}</pre></div>

<h3>1.4 Inference</h3>

<h4>(a) Simple and multiple regression</h4>
<p>Size alone explains r² = {f(S['R2'], 3)} of the variation in price (Figure {F['scatter']}, Table {T['simple']}).
Each additional square metre is associated with an increase of about {aed(S['b1'])} in the mean price. When bedrooms,
property type, off-plan status, parking and location are added, R² rises to {f(M['R2'], 3)} (adjusted R² =
{f(M['adjR2'], 3)}), and the standard error of the estimate falls from {f(S['s'], 3)} to {f(M['s'], 3)} AED million.
The additional predictors therefore explain a further {f((M['R2'] - S['R2']) * 100, 1)} percentage points of the
variation. Size is the strongest single predictor (r = {f(corr.loc['Price', 'Size'], 2)}). Bedrooms is also correlated
with price (r = {f(corr.loc['Price', 'Bedrooms'], 2)}), but most of this association is shared with Size, as the two
predictors have r = {f(corr.loc['Size', 'Bedrooms'], 2)} (Figure {F['corr']}).</p>

<h4>(b) Overall significance: F-test (Table {T['anova']})</h4>
<div class='box'>
<p>{H0}: β<sub>1</sub> = β<sub>2</sub> = … = β<sub>8</sub> = 0 &nbsp;&nbsp; {H1}: at least one β<sub>i</sub> is not equal to zero.</p>
<p>The test statistic is F = MSR/MSE = {f(M['MSR'], 4)}/{f(M['MSE'], 4)} = {f(M['F'], 2)}, with {M['p']} numerator
and {M['dfe']:,} denominator degrees of freedom.</p>
<p>Under the p-value approach, the p-value is {pv(M['F_p'])}. Since this is below α = 0.05, {H0} is rejected.</p>
<p>Under the critical-value approach, F<sub>0.05; {M['p']}, {M['dfe']}</sub> = {f(M['F_crit'], 4)}. Since
{f(M['F'], 2)} exceeds {f(M['F_crit'], 4)}, {H0} is rejected.</p>
<p>It is concluded that a significant relationship exists between price and the set of eight predictors.</p>
</div>

<h4>(c) Individual significance: t-tests (Table {T['coef']})</h4>
<p>For each predictor the hypotheses are {H0}: β<sub>i</sub> = 0 and {H1}: β<sub>i</sub> ≠ 0. The null hypothesis is
rejected if |t| exceeds t<sub>0.025, {M['dfe']}</sub> = {f(M['t_crit'], 3)}, or equivalently if the p-value is below 0.05.
It is rejected for {join(sig)}. It is not rejected for {join(nsig)}: for Parking, t = {f(coefs.loc['Parking', 't'], 3)}
is below {f(M['t_crit'], 3)} and p = {f(coefs.loc['Parking', 'p'], 4)}. Once the other variables are controlled for, a
registered parking bay therefore carries no significant price premium at the 5% level.</p>
<p>A partial F-test was used to assess the three location dummies jointly, with {H0}: β<sub>BusinessBay</sub> =
β<sub>Marina</sub> = β<sub>JVC</sub> = 0. The statistic is F = [(SSE<sub>reduced</sub> − SSE<sub>full</sub>)/3]/MSE<sub>full</sub>
= [({f(A['SSE_reduced'], 3)} − {f(M['SSE'], 3)})/3]/{f(M['MSE'], 4)} = {f(A['F'], 2)}. Since this exceeds
F<sub>0.05; 3, {M['dfe']}</sub> = {f(A['F_crit'], 3)} and the p-value is {pv(A['p'])}, {H0} is rejected. Location
adds significant explanatory power to the model.</p>

<h4>(d) Interpretation of the coefficients</h4>
<p>Each coefficient is the difference in expected price, in AED million, associated with a one-unit difference in the
predictor when all other predictors are held constant. An additional square metre is associated with a higher expected
price, by about {aed(b['Size'])}. At a fixed floor area, one more bedroom is associated with an expected price about
{aed(b['Bedrooms'])} lower, which suggests that the same space divided into more rooms is valued slightly less; part (f)
shows that this estimate is unstable. A villa is associated with a price about {aed(b['Villa'])} lower than a flat of
equal size. Most villas are located in suburban master communities, where the price per square metre is lower than in
high-rise districts. Off-plan purchases are associated with a price about {aed(b['OffPlan'])} higher than comparable
ready units. Relative to the base group of other areas, a Business Bay address is associated with a price about
{aed(b['BusinessBay'])} higher and a Dubai Marina address with a price about {aed(b['Marina'])} higher, whereas a
property in JVC is associated with a price about {aed(b['JVC'])} lower. Since the model contains location dummies with Size as a covariate, it is
equivalent to an ANCOVA model, in which area effects are compared after adjusting for size. The intercept
({f(b['Intercept'], 4)}) has no practical interpretation, because a property of zero floor area lies outside the range
of the data.</p>

<h4>(e) Verification of the summary measures from the ANOVA table</h4>
<p class='eq'>R² = SSR/SST = {f(M['SSR'], 3)}/{f(M['SST'], 3)} = {f(M['R2_hand'], 4)}, which agrees with the software value of {f(M['R2'], 4)}.</p>
<p class='eq'>MSR = SSR/p = {f(M['SSR'], 3)}/{M['p']} = {f(M['MSR'], 4)} and MSE = SSE/(n − p − 1) = {f(M['SSE'], 3)}/{M['dfe']:,} = {f(M['MSE'], 4)}.</p>
<p class='eq'>F = MSR/MSE = {f(M['MSR'], 4)}/{f(M['MSE'], 4)} = {f(M['F_hand'], 2)}, which agrees with the software value of {f(M['F'], 2)}.</p>
<p class='eq'>R²<sub>a</sub> = 1 − (1 − R²)(n − 1)/(n − p − 1) = 1 − ({f(1 - M['R2'], 4)})({k1['n'] - 1:,}/{M['dfe']:,}) = {f(M['adjR2_hand'], 4)}, which agrees with the software value of {f(M['adjR2'], 4)}.</p>
<p class='eq'>For the simple regression, r² = {f(S['SSR'], 3)}/{f(S['SST'], 3)} = {f(S['SSR'] / S['SST'], 4)}, which agrees with the software value of {f(S['R2'], 4)}.</p>

<h4>(f) Model diagnostics</h4>
<p>TB1 treats a sample correlation above 0.7 in absolute value between two independent variables as a sign of
potential multicollinearity. Two pairs exceed this value: Size and Bedrooms (r = {f(corr.loc['Size', 'Bedrooms'], 2)}),
since larger homes have more bedrooms, and Villa and Parking (r = {f(corr.loc['Villa', 'Parking'], 2)}), since villas
rarely register a separate parking bay. The variance inflation factors in Table {T['vif']} are all below 5 (maximum
{f(D['max_vif'], 2)}), so the multicollinearity is moderate rather than severe. It nevertheless inflates the standard
errors of these coefficients and explains the instability of the Bedrooms estimate.{cond1}</p>
<p>The residuals widen as ŷ increases (Figure {F['resid']}), and the Breusch-Pagan test confirms non-constant variance
(LM = {f(D['bp_lm'], 1)}, p {pv(D['bp_p'])}). The normal probability plot shows heavy tails, with skewness
{f(D['skew'], 2)} and kurtosis {f(D['kurt'], 1)}, and {D['n_std_gt3']} observations have a standardised residual
larger than 3 in absolute value. The Durbin-Watson statistic of {f(D['dw'], 3)} is close to 2, as expected for a
randomly drawn cross-section.</p>
<p>In Figure {F['cooks']}, {D['n_infl']} observations exceed Cook's D = 4/n, and one exceeds 1. This observation is a
{f(top1['Size'], 0)} m², {top1_desc} sold for AED {f(top1['Price'], 1)} million (D = {f(D['max_cooks'], 2)}, Table {T['top']}).
Table {T['sens']} shows that when the influential observations are excluded, Size, OffPlan and the three location
effects keep their signs and remain significant, and the same holds with HC3 standard errors. Bedrooms is the
exception. Its sign changes without the influential observations (b = {f(sens_raw.loc['Bedrooms', 'Without D>4/n'], 4)}),
and its HC3 p-value is {f(sens_raw.loc['Bedrooms', 'HC3 p'], 3)}, so the negative bedroom effect should not be relied
upon. Parking becomes significant with HC3 standard errors (p = {f(sens_raw.loc['Parking', 'HC3 p'], 3)}), which places
its effect on the borderline. A log-log specification, regressing ln(Price) on ln(Size) and the same dummies, reaches
R² = {f(D['log_R2'], 3)} and removes most of the non-constant variance. Because the data are observational, these
coefficients describe associations in the 2025 market and should not be interpreted as causal effects.</p>

<h4>(g) Prediction (Table {T['pred']})</h4>
<p>For a 110 m², two-bedroom, off-plan flat with parking in Business Bay, the point estimate is ŷ = AED {f(P['yhat'], 3)}
million. The 95% confidence interval for the mean price of all such flats is AED {f(P['ci'][0], 3)} million to
{f(P['ci'][1], 3)} million. The 95% prediction interval for a single such flat is AED {f(P['pi'][0], 3)} million to
{f(P['pi'][1], 3)} million. The prediction interval is considerably wider, because it also reflects the variation of
individual prices about the mean (s² = {f(M['MSE'], 4)}). Given the non-constant variance found in part (f), this
interval is likely to be too narrow for high-priced homes and too wide for studios.</p>

<h4>(h) Estimating the population mean price (Tables {T['est']} and {T['sim']}, Figure {F['sim']})</h4>
<p>For the realised sample, the sample mean is {f(PM['ybar'], 4)} with a standard error of {f(PM['se_mean'], 4)}, and
its 95% confidence interval ({f(e_mean['95% CI low'], 4)}, {f(e_mean['95% CI high'], 4)})
{'contains' if mean_covers else 'does not contain'} the true mean Ȳ = {f(PM['Y_bar'], 4)}. The regression estimator
gives {f(PM['y_lr'], 4)} with a standard error of {f(PM['se_lr'], 4)}, its interval
{'contains' if lr_covers else 'does not contain'} Ȳ, and its error of {f(e_lr['Error (estimate - true)'], 4)} is
{f(abs(e_lr['Error (estimate - true)'] / e_mean['Error (estimate - true)']), 2)} times the error of the sample mean
({f(e_mean['Error (estimate - true)'], 4)}). The regression estimator is closer because this sample contains
properties that are smaller than average (x̄ = {f(PM['x_bar'], 2)} m² against X̄ = {f(PM['X_bar'], 2)} m²), and the
adjustment b(X̄ − x̄) corrects the price estimate through the strong correlation between price and size
(r = {f(PM['r'], 3)}). The estimated relative efficiency Var(ȳ)/Var(ȳ<sub>lr</sub>) = 1/(1 − r²) = {f(PM['RE'], 2)}
agrees closely with the ratio of empirical MSEs of {f(PM['sim_RE'], 2)} over {PM['n_sim']:,} samples, in which both
estimators are nearly unbiased. {miss_sentence}Measurement error in the auxiliary variable, such as the registered area, would reduce
this gain in efficiency (Maneesha and Singh, 2002).</p>

<h4>(i) Business implication</h4>
<p>In the 2025 Dubai market, floor area is the strongest predictor of price, at about {aed(b['Size'])} per square
metre. Location and off-plan status are associated with differences in the price level of several hundred thousand
dirhams. A buyer comparing properties
would therefore obtain a fairer comparison from the price per square metre within the same area than from the number
of bedrooms.</p>

<!-- TOPIC 2 -->
<h2>TOPIC 2: Forecasting. Dubai monthly temperature trend and next-12-month forecast</h2>

<h3>2.1 Question and dataset</h3>
<p class='qline'>Question: What trend and seasonal pattern does Dubai's monthly mean temperature show from 2010 to 2026, and what are the forecasts for the next 12 months?</p>
<p>The analysis identifies the components present in Dubai's monthly mean temperature and tests whether a significant
linear trend has existed since 2010. The forecasting methods of TB1 are compared with a machine-learning alternative,
and the most accurate method is used to forecast the monthly mean temperature from {MONTHS[10]} 2026 to
{MONTHS[9]} 2027.</p>
<h4>Dataset</h4>
<p>Daily mean air temperature at 2 m for Dubai (25.20° N, 55.27° E) was obtained from the Open-Meteo Historical
Weather API (archive-api.open-meteo.com), which serves the ECMWF ERA5 reanalysis. The 6,148 daily values, with no
missing days, were averaged into {k2['n']} monthly means from {k2['start']} to {k2['end']}. The last 12 months
({k2['test_start']} to {k2['test_end']}) were withheld as a holdout sample to assess forecast accuracy. ERA5 values
are estimates for a grid cell of about 25 km, which includes coastal water, rather than readings from a single station.</p>

<h3>2.2 Software used</h3>
<p>The analysis was carried out in Python 3.13. Monthly aggregation used pandas. The decomposition, moving average,
exponential smoothing (simple and Holt-Winters), the trend and seasonal regression, the Durbin-Watson statistic and
autocorrelation-consistent (HAC) standard errors were obtained with statsmodels 0.14. The random forest was fitted with
scikit-learn 1.6, and figures were drawn with matplotlib. The code is in <code>topic2.py</code>.</p>

<h3>2.3 Output</h3>
{fig('ts', O2 / 'fig_ts.png', f'Dubai monthly mean temperature, {k2["start"]} to {k2["end"]}, with the 12-month centred moving average')}
{fig('decomp', O2 / 'fig_decomp.png', 'Classical additive decomposition, Y<sub>t</sub> = Trend + Seasonal + Irregular')}
{t_clim}
{fig('annual', O2 / 'fig_annual.png', f'Annual mean temperature, {k2["annual_first_year"]} to {k2["annual_last_year"]} (complete years only)')}
{fig('smooth', O2 / 'fig_smoothing.png', 'Moving average, simple exponential smoothing and Holt-Winters over the last three training years and the holdout')}
{fig('regfit', O2 / 'fig_regfit.png', 'Trend and seasonal regression: fit over the training period and forecast of the holdout')}
{t_rc}
{t_sb}
{fig('forecast', O2 / 'fig_forecast.png', 'Twelve-month forecast from the additive Holt-Winters model, with the 95% prediction interval')}
{t_fc}
<div class='rawblock'><div class='rawtitle'>Software output (Python, statsmodels)</div>
<div class='rawlabel'>OLS summary of the trend and seasonal regression (full series, n = {k2['n']})</div>
<pre>{raw2a}</pre></div>
<div class='rawblock'><div class='rawtitle'>Software output (Python, statsmodels), continued</div>
<div class='rawlabel'>Holt-Winters additive model fitted to the training period ({k2['start']} to {k2['train_end']}, n = {k2['train_n']})</div>
<pre>{raw2b}</pre></div>

<h3>2.4 Inference</h3>

<h4>(a) Components present</h4>
<p>The seasonal component is strong and dominant. The seasonal indices in Table {T['clim']} range from
{f(clim['Seasonal index'].min(), 2)} °C in {MONTHS[k2['seas_min_month'] - 1]} to +{f(clim['Seasonal index'].max(), 2)} °C
in {MONTHS[k2['seas_max_month'] - 1]}, a range of {f(k2['seasonal_range'], 1)} °C. The pattern repeats almost
identically each year (Figure {F['decomp']}), and all eleven month dummies in Table {T['rc']} are significant.</p>
<p>The trend component is essentially flat. The 12-month centred moving average remains between
{f(k2['trend_min'], 2)} °C and {f(k2['trend_max'], 2)} °C (Figures {F['ts']} and {F['decomp']}), beginning at
{f(k2['trend_start'], 2)} °C and ending at {f(k2['trend_end'], 2)} °C. The annual mean was {f(k2['annual_first'], 2)} °C in
{k2['annual_first_year']} and {f(k2['annual_last'], 2)} °C in {k2['annual_last_year']}.</p>
<p>The irregular component has a standard deviation of {f(k2['resid_sd'], 2)} °C. Year-to-year swings are visible in
the annual means (Figure {F['annual']}), but a series of 17 years is too short to identify a separate cyclical component.</p>

<h4>(b) Test for a linear trend (Table {T['rc']})</h4>
<div class='box'>
<p>Model: T<sub>t</sub> = b<sub>0</sub> + b<sub>1</sub>t + Σ b<sub>j</sub>Month<sub>j</sub>. &nbsp;&nbsp;
{H0}: β<sub>1</sub> = 0 (no linear trend) &nbsp;&nbsp; {H1}: β<sub>1</sub> ≠ 0.</p>
<p>The estimate is b<sub>1</sub> = {R['b1']:.6f} °C per month with s<sub>b<sub>1</sub></sub> = {R['se1']:.6f}, giving
t = {f(R['t'], 3)} with {R['df']} degrees of freedom.</p>
<p>Under the p-value approach, p = {f(R['p'], 3)}. Since this exceeds 0.05, {H0} is not rejected.</p>
<p>Under the critical-value approach, t<sub>0.025, {R['df']}</sub> = {f(R['t_crit'], 3)}. Since |t| = {f(abs(R['t']), 3)}
is below {f(R['t_crit'], 3)}, {H0} is not rejected.</p>
<p>There is no statistically significant linear trend in Dubai's monthly mean temperature from {k2['start']} to
{k2['end']}. The 95% confidence interval for the change per decade is {f(R['per_decade_lo'], 2)} °C to
+{f(R['per_decade_hi'], 2)} °C.</p>
</div>
<p>The Durbin-Watson statistic of {f(R['dw'], 3)} is well below 2, which indicates positive autocorrelation in the
residuals; a warm month tends to be followed by another warm month. Ordinary least-squares standard errors are then too
small. With HAC standard errors (12 lags), the trend statistic becomes t = {f(R['hac_t'], 3)} (p = {f(R['hac_p'], 3)}),
and the conclusion is unchanged. A flat 17-year window does not contradict long-term warming in the Gulf region. Over
such a short span, the year-to-year variation in annual means, from {f(k2['annual_min'], 2)} °C in
{k2['annual_min_year']} to {f(k2['annual_max'], 2)} °C in {k2['annual_max_year']}, is larger than any slow trend. The
model as a whole is highly significant (F = {f(R['F'], 1)}, compared with F<sub>0.05; {R['df_model']}, {R['df']}</sub> =
{f(R['F_crit'], 2)}), and R² = SSR/SST = {f(R['SSR'], 2)}/{f(R['SST'], 2)} = {f(R['SSR'] / R['SST'], 4)}, which agrees
with the software value of {f(R['R2'], 4)}. Nearly all of this explained variation is seasonal.{cond2}</p>

<h4>(c) Selection of the best model (Table {T['sb']})</h4>
<p>The 3-month moving average and simple exponential smoothing perform worst, with holdout MAPEs of
{f(sb.iloc[0]['Holdout MAPE'], 1)}% and {f(sb.iloc[1]['Holdout MAPE'], 1)}%. Neither method has a seasonal component,
so their forecasts lag behind every seasonal turning point (Figure {F['smooth']}). For simple exponential smoothing the
optimal smoothing constant is α = {f(k2['ses_alpha'], 2)}, which reduces the method to the naive forecast. The
Holt-Winters additive model is the most accurate method on the holdout, with MAD = {f(sb.loc[k2['best'], 'Holdout MAD'], 3)} °C,
MSE = {f(sb.loc[k2['best'], 'Holdout MSE'], 3)} °C² and MAPE = {f(sb.loc[k2['best'], 'Holdout MAPE'], 2)}%, against
a MAPE of {f(sb.loc['Trend + seasonal regression', 'Holdout MAPE'], 2)}% for the trend and seasonal regression.
{'It has the lowest value of every holdout measure. ' if low_all else ''}Its fitted smoothing constants are
α = {f(hw['smoothing_level'], 3)}, β = {f(hw['smoothing_trend'], 2)} and γ = {f(hw['smoothing_seasonal'], 2)}, so the
slope and seasonal pattern remain fixed and only the level adapts. The model is therefore structurally similar to the
regression, and the two forecasts in Table {T['fc']} share the same shape. The Holt-Winters forecasts are on average
{f(fc_gap, 2)} °C higher, because the level has adapted to the slightly above-average temperatures of the most recent years, a short-term fluctuation rather than a trend, and this adaptation produced its
advantage on the holdout.</p>
<p>The random forest, fitted on the lag-1 value, the lag-12 value and month indicators, attains a holdout MAPE of
{f(sb.loc[RF, 'Holdout MAPE'], 2)}% and does not outperform Holt-Winters. Of the {k2['train_n']} training months,
only {k2['rf_train_n']} can be used once the 12-month lag is formed. With so few observations and a seasonal pattern
that hardly changes from year to year, the forest has no structure to learn beyond what the parametric models capture
with far fewer parameters, while the recursive forecast feeds its own predictions back as lag-1 inputs and so
accumulates error over the horizon.</p>

<h4>(d) Forecast and peak</h4>
<p>The forecast peak occurs in {k2['peak_month']}, at {f(k2['peak_value'], 1)} °C, with a 95% prediction interval from
{f(k2['peak_lo'], 1)} °C to {f(k2['peak_hi'], 1)} °C. The forecast for {second:%B %Y} is close to the peak, at
{f(fc.loc[second, 'forecast'], 1)} °C. The lowest forecast is {f(k2['trough_value'], 1)} °C in {k2['trough_month']}.
The mean of the 12 forecasts is {f(k2['fc_mean'], 2)} °C, which is in line with the long-run mean of
{f(k2['desc']['mean'], 2)} °C, and the prediction intervals have an average half-width of {f(half_width, 2)} °C.</p>

<h4>(e) Practical implication</h4>
<p>Monthly mean temperatures near {f(k2['peak_value'], 0)} °C are expected in July and August 2027, about
{f(k2['peak_value'] - k2['trough_value'], 0)} °C above the January level. Planning for electricity demand for cooling
and for restrictions on outdoor work can rely on this stable seasonal cycle, since the 2010 to 2026 data show no
measurable warming beyond normal year-to-year variation.</p>

<h2>References</h2>
<div class='ref'>
<p>Anderson, D. R., Sweeney, D. J., Williams, T. A., Camm, J. D. and Cochran, J. J. (2014). <i>Statistics for Business
and Economics</i>, 13th ed. Cengage Learning.</p>
<p>Maneesha and Singh, R. K. (2002). Role of regression estimator involving measurement errors. <i>Brazilian Journal of
Probability and Statistics</i>, 16(1), 39-46.</p>
</div>

<p style='margin-top:14px'>Code available at: {CODE_LINK}</p>
</body></html>"""

html_path = ROOT / "report.html"
html_path.write_text(html, encoding="utf-8")
tmp = ROOT / "report_tmp.pdf"
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={tmp}", html_path.as_uri()], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# set document properties
writer = PdfWriter(clone_from=PdfReader(tmp))
writer.metadata = None
writer.add_metadata({"/Title": "MATH F432 Assignment", "/Author": "Venya Lal",
                     "/Subject": "MATH F432 Applied Statistical Methods", "/Creator": "Venya Lal",
                     "/Producer": "Venya Lal"})
with open(PDF, "wb") as fh:
    writer.write(fh)
tmp.unlink()
print("wrote", PDF, "pages:", len(PdfReader(PDF).pages))
