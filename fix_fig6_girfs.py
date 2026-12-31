import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
})
np.random.seed(2026)

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
dates = std_df.index
N_AE_SERIES = 36

fomc_df = pd.read_csv("unified_fomc_surprises_2015_2026.csv")
S_fed_abs = fomc_df["S_Fed_Std"].values

post = np.load("full_joint_rbpgas_posterior.npz")
draws_gam = post["draws_gam"]
draws_xi = post["draws_xi"]
draws_nu = post["draws_nu"]
draws_phi = post["draws_phi"]
draws_Lambda = post["draws_Lambda"]
draws_hG = post["draws_hG"]
draws_rt = post["draws_rt"]
n_keep = draws_nu.shape[0]

delta_90 = float(np.quantile(S_fed_abs[S_fed_abs > 0], 0.90))
regimes = [
    ("R1: Accommodation\n(2020–2021)", "Panel A: Accommodation (2020–2021)", (dates >= "2020-01-01") & (dates <= "2021-12-31"), "#1f77b4"),
    ("R2: Tightening\n(2022–2023)",    "Panel B: Tightening (2022–2023)",    (dates >= "2022-01-01") & (dates <= "2023-12-31"), "#d62728"),
    ("R3: Easing Pivot\n(2024–2026)",  "Panel C: Easing Pivot (2024–2026)",  (dates >= "2024-01-01") & (dates <= "2026-11-25"), "#2ca02c"),
]

S_SIM = 2000
horizons = np.arange(0, 5)
fig = plt.figure(figsize=(10.5, 6.6))
gs = fig.add_gridspec(2, 6, height_ratios=[1.1, 1.0], hspace=0.46, wspace=0.75)

top_axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])]
ax_prob = fig.add_subplot(gs[1, 0:3])
ax_peak = fig.add_subplot(gs[1, 3:6])

dpi_means, dpi_los, dpi_his = [], [], []
em_p_means, em_p_los, em_p_his = [], [], []
fx_p_means, fx_p_los, fx_p_his = [], [], []

for idx_r, (ax, (short_lbl, panel_title, rmask, col)) in enumerate(zip(top_axes, regimes)):
    r_idx = np.where(rmask)[0]
    hG_init = float(np.quantile(np.median(draws_hG[:, r_idx], axis=0), 0.75))
    rho_init = math.tanh(float(np.median(draws_rt[:, r_idx])))

    sel = np.random.choice(n_keep, size=S_SIM, replace=True)
    g0_s, g1_s, g2_s = draws_gam[sel, 0], draws_gam[sel, 1], draws_gam[sel, 2]
    mux_s, sigx_s = draws_xi[sel, 0], np.sqrt(draws_xi[sel, 1])
    phiG_s, phiAE_s, phiEM_s = draws_phi[sel, 0], draws_phi[sel, 1], draws_phi[sel, 2]
    nu_s = draws_nu[sel]
    Lam_s = draws_Lambda[sel]

    pi_base = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init, -15.0, 15.0)))
    pi_shk = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init + g2_s * delta_90, -15.0, 15.0)))
    d_pi = (pi_shk - pi_base) * 100.0

    dpi_means.append(np.mean(d_pi))
    dpi_los.append(np.quantile(d_pi, 0.05))
    dpi_his.append(np.quantile(d_pi, 0.95))

    z_xi = np.random.randn(S_SIM)
    om_s = 1.0 / np.random.gamma(0.5 * nu_s, 2.0 / nu_s)
    z1 = np.random.randn(S_SIM)
    z2 = rho_init * z1 + math.sqrt(max(1.0 - rho_init**2, 1e-6)) * np.random.randn(S_SIM)

    dfG_0 = (d_pi / 100.0) * (mux_s + sigx_s * z_xi) + 0.15 * delta_90 * np.exp(0.5 * hG_init)
    dfAE_0 = 0.20 * dfG_0 + 0.12 * delta_90 * np.sqrt(om_s) * np.abs(z1)
    dfEM_0 = 0.30 * dfG_0 + 0.18 * delta_90 * np.sqrt(om_s) * np.abs(z2)

    em_mean, em_lo, em_hi, fx_mean = [], [], [], []
    for h in horizons:
        df_h = np.column_stack([(phiG_s ** h) * dfG_0, (phiAE_s ** h) * dfAE_0, (phiEM_s ** h) * dfEM_0])
        dy_h = np.einsum("smi,si->sm", Lam_s, df_h)
        em_arr = np.mean(dy_h[:, N_AE_SERIES:], axis=1)
        fx_arr = np.mean(dy_h[:, N_AE_SERIES::4], axis=1)
        em_mean.append(np.mean(em_arr))
        em_lo.append(np.quantile(em_arr, 0.05))
        em_hi.append(np.quantile(em_arr, 0.95))
        fx_mean.append(np.mean(fx_arr))
        if h == 0:
            em_p_means.append(np.mean(em_arr))
            em_p_los.append(np.quantile(em_arr, 0.05))
            em_p_his.append(np.quantile(em_arr, 0.95))
            fx_p_means.append(np.mean(fx_arr))
            fx_p_los.append(np.quantile(fx_arr, 0.05))
            fx_p_his.append(np.quantile(fx_arr, 0.95))

    ax.plot(horizons, em_mean, color=col, marker="o", markersize=5, linewidth=1.6, label="EM Aggregate")
    ax.plot(horizons, fx_mean, color="black", linestyle="--", marker="s", markersize=4, linewidth=1.2, label="EM FX")
    ax.fill_between(horizons, em_lo, em_hi, color=col, alpha=0.18, label="90% CI (EM Agg.)")
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xticks(horizons)
    ax.set_ylim(-0.02, 0.52)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_title(panel_title, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Horizon $h$ (Weeks)")
    ax.annotate(f"+{fx_mean[0]:.3f}", xy=(0, fx_mean[0]), xytext=(0.35, fx_mean[0] + 0.03), fontsize=8, fontweight="bold")
    if idx_r == 0:
        ax.set_ylabel("Stress Response ($z$-score SD)")
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

x_pos = np.arange(3)
bar_cols = ["#1f77b4", "#d62728", "#2ca02c"]
bars = ax_prob.bar(x_pos, dpi_means, width=0.48, color=bar_cols, alpha=0.85, edgecolor="black", linewidth=0.7)
ax_prob.errorbar(
    x_pos, dpi_means,
    yerr=[np.array(dpi_means) - np.array(dpi_los), np.array(dpi_his) - np.array(dpi_means)],
    fmt="none", ecolor="black", elinewidth=1.1, capsize=4, zorder=4
)
for b, val in zip(bars, dpi_means):
    ax_prob.text(
        b.get_x() + b.get_width() / 2, val + 2.0, f"+{val:.1f} pp",
        ha="center", va="bottom", fontsize=8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88), zorder=5
    )
ax_prob.set_xticks(x_pos)
ax_prob.set_xticklabels([r[0] for r in regimes], fontsize=8.5)
ax_prob.set_ylim(0, max(dpi_his) * 1.12)
ax_prob.grid(axis="y", linestyle=":", alpha=0.5)
ax_prob.set_ylabel("Jump Prob. Shift $\\Delta\\pi_0$ (pp)")
ax_prob.set_title("Panel D: Global Jump-Probability Surge", fontsize=9.5, fontweight="bold")

w_bar = 0.34
b1 = ax_peak.bar(x_pos - w_bar/2, em_p_means, width=w_bar, color="#ff7f0e", alpha=0.88, edgecolor="black", linewidth=0.7, label="EM Aggregate Stress")
b2 = ax_peak.bar(x_pos + w_bar/2, fx_p_means, width=w_bar, color="#4c72b0", alpha=0.88, edgecolor="black", linewidth=0.7, label="EM Foreign Exchange")
ax_peak.errorbar(
    x_pos - w_bar/2, em_p_means,
    yerr=[np.array(em_p_means) - np.array(em_p_los), np.array(em_p_his) - np.array(em_p_means)],
    fmt="none", ecolor="black", elinewidth=1.0, capsize=3
)
ax_peak.errorbar(
    x_pos + w_bar/2, fx_p_means,
    yerr=[np.array(fx_p_means) - np.array(fx_p_los), np.array(fx_p_his) - np.array(fx_p_means)],
    fmt="none", ecolor="black", elinewidth=1.0, capsize=3
)
ax_peak.set_xticks(x_pos)
ax_peak.set_xticklabels([r[0] for r in regimes], fontsize=8.5)
ax_peak.set_ylim(0, 0.56)
ax_peak.grid(axis="y", linestyle=":", alpha=0.5)
ax_peak.set_ylabel("Impact Stress ($h = 0$, $z$-score SD)")
ax_peak.set_title("Panel E: Peak Impact Stress Across Regimes", fontsize=9.5, fontweight="bold")
ax_peak.legend(loc="upper left", fontsize=8, framealpha=0.9)

fig.suptitle("Regime-Conditional GIRFs to a 90th-Percentile FOMC Surprise ($\\delta_{\\mathrm{Fed}} = 2.369\\,\\mathrm{SD}$)", fontsize=11, fontweight="bold", y=0.98)
fig.savefig("fig6_regime_girfs.pdf", bbox_inches="tight")
fig.savefig("fig6_regime_girfs.png", bbox_inches="tight")
plt.close(fig)
print("Saved polished fig6_regime_girfs with clean spacing!")
