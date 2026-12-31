import warnings
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, bds
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.stats.diagnostic import het_arch, het_white

warnings.filterwarnings("ignore")

pre_df = pd.read_csv("g20_68_prestandardized_weekly.csv", index_col="Date")
std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date")

N_AE_SERIES = 36
ASSET_NAMES = ["FX", "RATE", "EQ", "CDS"]

# ==============================================================================
# 1. TABLE 3: PRE-STANDARDIZED DESCRIPTIVE STATISTICS
# ==============================================================================
desc_rows = []
for m, col in enumerate(pre_df.columns):
    s = pre_df[col].dropna().values
    desc_rows.append({
        "Block": "AE" if m < N_AE_SERIES else "EM",
        "Asset": ASSET_NAMES[m % 4],
        "Mean": np.mean(s),
        "Std_Dev": np.std(s, ddof=1),
        "Skewness": skew(s, bias=False),
        "Kurtosis": kurtosis(s, fisher=False, bias=False),
        "Min": np.min(s),
        "Max": np.max(s),
    })

desc_df = pd.DataFrame(desc_rows)
table3 = (
    desc_df.groupby(["Block", "Asset"], sort=False)
    .mean()
    .loc[[("AE", a) for a in ASSET_NAMES] + [("EM", a) for a in ASSET_NAMES]]
)
print("=== TABLE 3: DESCRIPTIVE STATISTICS ===")
print(table3.round(2).to_string())

# ==============================================================================
# 2. TABLE 4: PRELIMINARY DIAGNOSTICS (ADF, PP-proxy, KPSS, KSS, ARCH, WHITE, BDS)
# ==============================================================================
def kss_test(y, max_lags=8):
    y_dem = y - np.mean(y)
    dy = np.diff(y_dem)
    y_lag3 = y_dem[:-1] ** 3
    best_aic, best_t = np.inf, np.nan
    for p in range(0, max_lags + 1):
        Y = dy[p:]
        X_cols = [y_lag3[p:]] + [dy[p - lag : -lag] for lag in range(1, p + 1)]
        mod = sm.OLS(Y, np.column_stack(X_cols)).fit()
        if mod.aic < best_aic:
            best_aic, best_t = mod.aic, mod.tvalues[0]
    return best_t < -2.93

Y = std_df.values
T, M = Y.shape
U, _, _ = np.linalg.svd(Y, full_matrices=False)
f_G = U[:, 0] * np.sqrt(T)

def orth_pc1(sub_Y, fg):
    beta = (fg @ sub_Y) / (fg @ fg)
    u, _, _ = np.linalg.svd(sub_Y - np.outer(fg, beta), full_matrices=False)
    return u[:, 0] * np.sqrt(T)

f_AE = orth_pc1(Y[:, :N_AE_SERIES], f_G)
f_EM = orth_pc1(Y[:, N_AE_SERIES:], f_G)
X_fac = sm.add_constant(np.column_stack([f_G, f_AE, f_EM]))

diag_rows = []
for m in range(M):
    y = Y[:, m]
    block = "AE" if m < N_AE_SERIES else "EM"
    asset = ASSET_NAMES[m % 4]

    adf_p = adfuller(y, autolag="AIC")[1]
    pp_p = adfuller(y, maxlag=int(4 * (T / 100) ** (2 / 9)), autolag=None)[1]
    kpss_p = kpss(y, regression="c", nlags="auto")[1]
    kss_rej = kss_test(y)

    # AR(p) residuals
    best_aic, ar_res = np.inf, y - np.mean(y)
    for p in range(1, 5):
        fit = AutoReg(y, lags=p, old_names=False).fit()
        if fit.aic < best_aic:
            best_aic, ar_res = fit.aic, fit.resid

    arch4_p = het_arch(ar_res, nlags=4)[1]
    arch12_p = het_arch(ar_res, nlags=12)[1]

    e_fac = sm.OLS(y, X_fac).fit().resid
    white_p = het_white(e_fac, X_fac)[1]

    # EWMA volatility standardization for linear DFM-SV residual proxy
    var_t = np.zeros(T)
    var_t[0] = np.var(e_fac)
    for t in range(1, T):
        var_t[t] = 0.94 * var_t[t - 1] + 0.06 * (e_fac[t - 1] ** 2)
    sv_res = e_fac / np.sqrt(var_t)

    bds_ar_p = bds(ar_res, max_dim=5, epsilon=np.std(ar_res, ddof=1))[1]
    bds_sv_p = bds(sv_res, max_dim=5, epsilon=np.std(sv_res, ddof=1))[1]

    diag_rows.append({
        "Block": block, "Asset": asset,
        "ADF": adf_p < 0.05, "PP": pp_p < 0.05, "KPSS": kpss_p < 0.05, "KSS": kss_rej,
        "ARCH4": arch4_p < 0.05, "ARCH12": arch12_p < 0.05, "White": white_p < 0.05,
        "BDS_AR_m3": bds_ar_p[1] < 0.05, "BDS_AR_m5": bds_ar_p[3] < 0.05,
        "BDS_SV_m3": bds_sv_p[1] < 0.05, "BDS_SV_m5": bds_sv_p[3] < 0.05,
    })

diag_df = pd.DataFrame(diag_rows)
tcols = ["ADF", "PP", "KPSS", "KSS", "ARCH4", "ARCH12", "White", "BDS_AR_m3", "BDS_AR_m5", "BDS_SV_m3", "BDS_SV_m5"]
table4 = pd.DataFrame({
    "All (68)": diag_df[tcols].mean() * 100,
    "AE (36)": diag_df[diag_df["Block"] == "AE"][tcols].mean() * 100,
    "EM (32)": diag_df[diag_df["Block"] == "EM"][tcols].mean() * 100,
    **{a: diag_df[diag_df["Asset"] == a][tcols].mean() * 100 for a in ASSET_NAMES}
})
print("\n=== TABLE 4: PRELIMINARY DIAGNOSTICS (% REJECTION AT 5%) ===")
print(table4.round(1).to_string())

# ==============================================================================
# 3. TABLE 5: FACTOR NUMBER & BLOCK GROUPING VALIDATION
# ==============================================================================
evals = np.linalg.eigh((Y.T @ Y) / (M * T))[0][::-1]
V0 = np.sum(evals)
pen = (M + T) / (M * T)
print("\n=== TABLE 5A: FACTOR NUMBER CRITERIA ===")
for r in range(1, 7):
    Vr = np.sum(evals[r:])
    ic1 = np.log(Vr) + r * pen * np.log((M * T) / (M + T))
    ic2 = np.log(Vr) + r * pen * np.log(min(M, T))
    er = evals[r - 1] / evals[r]
    gr = np.log(1 + evals[r - 1] / np.sum(evals[r:])) / np.log(1 + evals[r] / np.sum(evals[r + 1:]))
    print(f"r={r}: Var={(1 - Vr/V0)*100:.1f}%, ICp1={ic1:.3f}, ICp2={ic2:.3f}, ER={er:.2f}, GR={gr:.2f}")

countries = [c.split("_")[0] for c in std_df.columns]
assets = [c.split("_")[1] for c in std_df.columns]
geo3 = {"USA":"Am","CAN":"Am","BRA":"Am","MEX":"Am","GBR":"EMEA","DEU":"EMEA","FRA":"EMEA","ITA":"EMEA","ZAF":"EMEA","TUR":"EMEA","SAU":"EMEA","JPN":"AP","AUS":"AP","KOR":"AP","CHN":"AP","IND":"AP","IDN":"AP"}
groups = {
    "IMF WEO AE vs EM": ["AE" if i < 36 else "EM" for i in range(M)],
    "Geo 3-Region": [geo3[c] for c in countries],
    "Geo 2-Region": ["AP" if geo3[c]=="AP" else "West" for c in countries],
    "Asset 4-Class": assets,
    "Asset 2-Class": ["EqFX" if a in ["EQ","FX"] else "RateCDS" for a in assets],
}
fG = U[:, [0]]
Yr_G = Y - fG @ (fG.T @ Y)
r2_G = (1 - np.sum(Yr_G**2) / np.sum(Y**2)) * 100
corr_G = np.corrcoef(Yr_G.T)

print("\n=== TABLE 5B: GROUPING COMPARISON ===")
for name, labs in groups.items():
    labs = np.array(labs)
    Yr = Yr_G.copy()
    for b in np.unique(labs):
        idx = np.where(labs == b)[0]
        fb = np.linalg.svd(Yr_G[:, idx], full_matrices=False)[0][:, [0]]
        Yr[:, idx] = Yr_G[:, idx] - fb @ (fb.T @ Yr_G[:, idx])
    w_c = [corr_G[i, j] for i in range(M) for j in range(i+1, M) if labs[i] == labs[j]]
    c_c = [corr_G[i, j] for i in range(M) for j in range(i+1, M) if labs[i] != labs[j]]
    r2_tot = (1 - np.sum(Yr**2) / np.sum(Y**2)) * 100
    bic = M * T * np.log(np.sum(Yr**2) / (M * T)) + (2 * M) * np.log(M * T)
    print(f"{name:22s} | r={1+len(np.unique(labs))} | R2={r2_tot:.1f}% | dR2={r2_tot-r2_G:.1f}% | In/Out={np.mean(w_c):.2f}/{np.mean(c_c):.2f} | BIC={bic:.0f}")
