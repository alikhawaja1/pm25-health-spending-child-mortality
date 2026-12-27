"""Checks reported in Supplementary Tables S10 and S11.

Run after the analysis notebook, in the same session:   %run -i round2_checks.py
Uses the notebook objects an, df, s4_data, s4_fit, s4_cache, xgb, SEED, XW and XW_OPT.
Completeness data: Karlinsky A. Demogr Res 2024;50:1151-70.
"""
import numpy as np, pandas as pd, statsmodels.api as sm, doubleml as dml
from scipy import stats
from sklearn.model_selection import KFold

# ---- Table S10: countries with near-complete death registration ----------------------------------
URL = "https://raw.githubusercontent.com/akarlinsky/death_registration/main/death_reg_final.csv"
try:
    COMPLETENESS
except NameError:
    COMPLETENESS = pd.read_csv(URL, encoding="utf-8-sig")
comp = COMPLETENESS.groupby("country_name").death_comp.mean()
RENAME = {"Bosnia and Herzegovina": "Bosnia", "Russian Federation": "Russia", "Korea, Rep.": "South Korea",
          "Slovak Republic": "Slovakia", "Egypt, Arab Rep.": "Egypt", "Iran, Islamic Rep.": "Iran",
          "Kyrgyz Republic": "Kyrgyzstan", "Turkiye": "Turkey", "Venezuela, RB": "Venezuela", "Viet Nam": "Vietnam",
          "Bahamas, The": "Bahamas", "Gambia, The": "Gambia", "Yemen, Rep.": "Yemen", "Lao PDR": "Laos",
          "Brunei Darussalam": "Brunei", "St. Lucia": "Saint Lucia", "Puerto Rico (US)": "Puerto Rico",
          "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines", "Micronesia, Fed. Sts.": "Micronesia",
          "West Bank and Gaza": "Palestine", "Syrian Arab Republic": "Syria"}
names = an[["iso3", "country"]].drop_duplicates()
names = names.assign(completeness=names.country.replace(RENAME).map(comp))

s10 = []
for thr in (90, 95):
    keep = an.iso3.isin(names[names.completeness >= thr].iso3)
    for label, kw, terms in [("one-year lag", {}, ["pm", "g", "int_std"]),
                             ("three-year average", dict(k=3), ["pm", "g", "int_std"]),
                             ("double-demeaned", {}, ["pm", "g", "int_dd"])]:
        D, ids, xc = s4_data(keep=keep, **kw)
        f = s4_fit(f"vr{thr}_{label}", D, ids, terms, xc)
        s10.append([f">= {thr}%, {label}", f["countries"], f["N"], f["b"][0], f["b"][2], f["se"][2], f["p"][2]])
s10 = pd.DataFrame(s10, columns=["sample", "countries", "N", "theta", "gamma", "se", "p"])
print(s10.round(3).to_string(index=False))


# ---- Table S11: one- and two-year lags under alternative estimation choices -----------------------
def joint_row_folds(D, ids, xc, reps=10):
    """Joint residualisation, country-years assigned at random to folds, country-clustered SE."""
    X, grp = D[xc].values, pd.factorize(ids.iso3)[0]
    B, V = [], []
    for rep in range(reps):
        folds = list(KFold(5, shuffle=True, random_state=SEED + rep).split(X))

        def res(col):
            v, out = D[col].values, np.empty(len(D))
            for tr, te in folds:
                out[te] = v[te] - xgb().fit(X[tr], v[tr]).predict(X[te])
            return out

        R = sm.add_constant(np.column_stack([res(t) for t in ["pm", "g", "int_std"]]))
        fit = sm.OLS(res("y"), R).fit(cov_type="cluster", cov_kwds={"groups": grp})
        B.append(np.asarray(fit.params)[1:]); V.append(np.asarray(fit.cov_params())[1:, 1:])
    B = np.array(B); b = np.median(B, 0)
    cov = np.median(np.array(V) + np.einsum("ri,rj->rij", B - b, B - b), 0)
    se = np.sqrt(np.diag(cov))[2]
    return b[2], se, 2 * stats.norm.sf(abs(b[2] / se)), len(D)


s11 = []
for lag in (1, 2):
    D, ids, xc = s4_data(lag2=(lag == 2))
    s11.append(["joint, country-year folds", lag, *joint_row_folds(D, ids, xc)])
    terms = [f"ln_pm25_L{lag}", f"ghed_gdp_L{lag}", f"pm_x_ghed_L{lag}"]
    sub = an.dropna(subset=[t + "_w" for t in terms])
    d = sub[["ln_u5_mort_w"] + [t + "_w" for t in terms] + XW + XW_OPT].copy()
    d.columns = [c.replace("_w", "") for c in d.columns]
    np.random.seed(SEED)
    data = dml.DoubleMLData(d, y_col="ln_u5_mort", d_cols=terms, x_cols=[c.replace("_w", "") for c in XW + XW_OPT],
                            force_all_x_finite="allow-nan")          # other treatments enter the covariates
    m = dml.DoubleMLPLR(data, ml_l=xgb(), ml_m=xgb(), n_folds=5, n_rep=1)
    m.fit()
    s11.append(["separate, other terms as covariates", lag, m.coef[2], m.se[2], m.pval[2], len(d)])
s11 = pd.DataFrame(s11, columns=["estimation", "lag", "gamma", "se", "p", "N"])
print(s11.round(3).to_string(index=False))
