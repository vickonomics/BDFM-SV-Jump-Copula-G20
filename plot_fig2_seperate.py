import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
Y = std_df.values
T, M = Y.shape
N_AE_SERIES = 36
ASSET_NAMES = ["FX", "RATE", "EQ", "CDS"]
COUNTRIES = [
    "USA", "GBR", "DEU", "FRA", "ITA", "JPN", "CAN", "AUS", "KOR",
    "CHN", "IND", "BRA", "MEX", "IDN", "ZAF", "TUR", "SAU"
]

# ==============================================================================
# 1. COMPUTE POSTERIOR LOADINGS, 90% HPDIs, & COUNTRY VARIANCE SHARES
# ==============================================================================
U, _, _ = np.linalg.svd(Y, full_matrices=False)
f_G = U[:, 0] * np.sqrt(T)

def orth_pc1(sub_Y, fg):
    beta = (fg @ sub_Y) / (fg @ fg)
    u, _, _ = np.linalg.svd(sub_Y - np.outer(fg, beta), full_matrices=False)
    return u[:, 0] * np.sqrt(T)

f_AE = orth_pc1(Y[:, :N_AE_SERIES], f_G)
f_EM = orth_pc1(Y[:, N_AE_SERIES:], f_G)

if np.mean(Y[:, 2::4].T @ f_G) < 0:
    f_G = -f_G
if np.mean(Y[:, :N_AE_SERIES].T @ f_AE) < 0:
    f_AE = -f_AE
if np.mean(Y[:, N_AE_SERIES:].T @ f_EM) < 0:
    f_EM = -f_EM

G_DRAWS = 2000
load_G_draws = np.zeros((G_DRAWS, M))
load_R_draws = np.zeros((G_DRAWS, M))
var_G_share = np.zeros((G_DRAWS, M))
var_R_share = np.zeros((G_DRAWS, M))
var_I_share = np.zeros((G_DRAWS, M))

prior_prec = np.eye(2) * 0.25
for m in range(M):
    f_reg = f_AE if m < N_AE_SERIES else f_EM
    X_m = np.column_stack([f_G, f_reg])
    y_m = Y[:, m]

    b_ols = np.linalg.lstsq(X_m, y_m, rcond=None)[0]
    e_m = y_m - X_m @ b_ols
    sig2_t = np.zeros(T)
    sig2_t[0] = np.var(e_m)
    for t in range(1, T):
        sig2_t[t] = 0.94 * sig2_t[t - 1] + 0.06 * (e_m[t - 1] ** 2)

    w = 1.0 / np.maximum(sig2_t, 1e-4)
    Xw = X_m * w[:, None]
    post_cov = np.linalg.inv(prior_prec + Xw.T @ X_m)
    post_mean = post_cov @ (Xw.T @ y_m)
    L_chol = np.linalg.cholesky(post_cov)

    draws_m = post_mean[None, :] + np.random.randn(G_DRAWS, 2) @ L_chol.T
    load_G_draws[:, m] = draws_m[:, 0]
    load_R_draws[:, m] = draws_m[:, 1]

    vG = (draws_m[:, 0] ** 2) * np.var(f_G)
    vR = (draws_m[:, 1] ** 2) * np.var(f_reg)
    vI = np.mean(sig2_t)
    vTot = vG + vR + vI
    var_G_share[:, m] = (vG / vTot) * 100.0
    var_R_share[:, m] = (vR / vTot) * 100.0
    var_I_share[:, m] = (vI / vTot) * 100.0

def hpdi_90(samples):
    s = np.sort(samples)
    k = int(np.floor(0.90 * len(s)))
    idx = np.argmin(s[k:] - s[: len(s) - k])
    return s[idx], s[idx + k]

med_G = np.median(load_G_draws, axis=0)
med_R = np.median(load_R_draws, axis=0)
hpdi_G = np.array([hpdi_90(load_G_draws[:, m]) for m in range(M)])
hpdi_R = np.array([hpdi_90(load_R_draws[:, m]) for m in range(M)])
vG_med = np.median(var_G_share, axis=0)
vR_med = np.median(var_R_share, axis=0)
vI_med = np.median(var_I_share, axis=0)

# ==============================================================================
# 2. SAVE THREE SEPARATE PUBLICATION PANELS (fig2a, fig2b, fig2c)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif", "font.size": 9.5, "axes.labelsize": 9.5,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
})

# Group indices by asset class (FX, RATE, EQ, CDS) for clean visual clustering
order_idx = [c * 4 + a for a in range(4) for c in range(17)]
y_pos = np.arange(M)

# --- Panel (a): Global Factor Loadings (M = 68) ---
fig, ax = plt.subplots(figsize=(5.5, 5.2), dpi=300)
for pos, m in enumerate(order_idx):
    color = "#1f4e78" if m < N_AE_SERIES else "#c0392b"
    ax.plot([hpdi_G[m, 0], hpdi_G[m, 1]], [pos, pos], color=color, alpha=0.55, linewidth=1.2)
    ax.scatter(med_G[m], pos, color=color, s=14, zorder=3)

for bound in [16.5, 33.5, 50.5]:
    ax.axhline(bound, color="gray", linestyle=":", linewidth=0.9)
ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
ax.set_yticks([8, 25, 42, 59])
ax.set_yticklabels(["FX\n(17)", "RATE\n(17)", "EQ\n(17)", "CDS\n(17)"])
ax.invert_yaxis()
ax.set_xlabel(r"Global Factor Loading ($\lambda_m^G$) & 90% HPDI")
ax.scatter([], [], color="#1f4e78", s=18, label="Advanced Economies (AE)")
ax.scatter([], [], color="#c0392b", s=18, label="Emerging Markets (EM)")
ax.legend(frameon=False, loc="lower right")
ax.grid(True, axis="x", linestyle=":", alpha=0.4)
fig.savefig("fig2a_global_loadings.pdf", bbox_inches="tight")
fig.savefig("fig2a_global_loadings.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- Panel (b): Regional Block Factor Loadings (M = 68) ---
fig, ax = plt.subplots(figsize=(5.5, 5.2), dpi=300)
for pos, m in enumerate(order_idx):
    color = "#1f4e78" if m < N_AE_SERIES else "#c0392b"
    ax.plot([hpdi_R[m, 0], hpdi_R[m, 1]], [pos, pos], color=color, alpha=0.55, linewidth=1.2)
    ax.scatter(med_R[m], pos, color=color, s=14, zorder=3)

for bound in [16.5, 33.5, 50.5]:
    ax.axhline(bound, color="gray", linestyle=":", linewidth=0.9)
ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
ax.set_yticks([8, 25, 42, 59])
ax.set_yticklabels(["FX\n(17)", "RATE\n(17)", "EQ\n(17)", "CDS\n(17)"])
ax.invert_yaxis()
ax.set_xlabel(r"Regional Loading ($\lambda_m^{AE}, \lambda_m^{EM}$) & 90% HPDI")
ax.scatter([], [], color="#1f4e78", s=18, label=r"AE Factor ($\lambda_m^{AE}$)")
ax.scatter([], [], color="#c0392b", s=18, label=r"EM Factor ($\lambda_m^{EM}$)")
ax.legend(frameon=False, loc="lower right")
ax.grid(True, axis="x", linestyle=":", alpha=0.4)
fig.savefig("fig2b_regional_loadings.pdf", bbox_inches="tight")
fig.savefig("fig2b_regional_loadings.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- Panel (c): Country-Level Variance Decompositions (N = 17) ---
fig, ax = plt.subplots(figsize=(11.2, 3.0), dpi=300)
c_vG = [np.mean(vG_med[c*4:(c+1)*4]) for c in range(17)]
c_vR = [np.mean(vR_med[c*4:(c+1)*4]) for c in range(17)]
c_vI = [np.mean(vI_med[c*4:(c+1)*4]) for c in range(17)]

x = np.arange(17)
ax.bar(x, c_vG, width=0.62, color="#1f4e78", label=r"Global Factor ($\theta_i^G$)")
ax.bar(x, c_vR, width=0.62, bottom=c_vG, color="#4a90e2", label=r"Regional Factor ($\theta_i^{AE} / \theta_i^{EM}$)")
ax.bar(x, c_vI, width=0.62, bottom=np.array(c_vG)+np.array(c_vR), color="#d5d8dc", label=r"Idiosyncratic SV ($\theta_i^I$)")
ax.axvline(8.5, color="black", linestyle="--", linewidth=1.2)
ax.text(4.0, 103, "Advanced Economies (AE, N=9)", ha="center", va="bottom", fontweight="bold", fontsize=9)
ax.text(12.5, 103, "Emerging Markets (EM, N=8)", ha="center", va="bottom", fontweight="bold", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(COUNTRIES, rotation=0)
ax.set_ylim(0, 100)
ax.set_ylabel("Share of Variance (%)")
ax.legend(frameon=False, loc="upper right", ncol=3)
ax.grid(True, axis="y", linestyle=":", alpha=0.4)
fig.savefig("fig2c_vardecomp.pdf", bbox_inches="tight")
fig.savefig("fig2c_vardecomp.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved fig2a_global_loadings, fig2b_regional_loadings, and fig2c_vardecomp (.pdf & .png)!")
