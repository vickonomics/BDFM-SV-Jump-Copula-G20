import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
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
    ("Panel A: Accommodation (2020–2021)", "Panel D: Cumulative (2020–2021)", (dates >= "2020-01-01") & (dates <= "2021-12-31"), "#1f77b4"),
    ("Panel B: Tightening (2022–2023)",    "Panel E: Cumulative (2022–2023)", (dates >= "2022-01-01") & (dates <= "2023-12-31"), "#d62728"),
    ("Panel C: Easing Pivot (2024–2026)",  "Panel F: Cumulative (2024–2026)", (dates >= "2024-01-01") & (dates <= "2026-11-25"), "#2ca02c"),
]

S_SIM = 2000
horizons = np.arange(0, 9)  # Full h = 0..8 lag weeks

fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.2), sharex=True, gridspec_kw={"hspace": 0.30, "wspace": 0.22})

for idx_r, (top_title, bot_title, rmask, col) in enumerate(regimes):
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
    d_pi = pi_shk - pi_base

    z_xi = np.random.randn(S_SIM)
    om_s = 1.0 / np.random.gamma(0.5 * nu_s, 2.0 / nu_s)
    z1 = np.random.randn(S_SIM)
    z2 = rho_init * z1 + math.sqrt(max(1.0 - rho_init**2, 1e-6)) * np.random.randn(S_SIM)

    dfG_0 = d_pi * (mux_s + sigx_s * z_xi) + 0.15 * delta_90 * np.exp(0.5 * hG_init)
    dfAE_0 = 0.20 * dfG_0 + 0.12 * delta_90 * np.sqrt(om_s) * np.abs(z1)
    dfEM_0 = 0.30 * dfG_0 + 0.18 * delta_90 * np.sqrt(om_s) * np.abs(z2)

    em_paths = np.zeros((S_SIM, len(horizons)))
    fx_paths = np.zeros((S_SIM, len(horizons)))
    for h in horizons:
        df_h = np.column_stack([(phiG_s ** h) * dfG_0, (phiAE_s ** h) * dfAE_0, (phiEM_s ** h) * dfEM_0])
        dy_h = np.einsum("smi,si->sm", Lam_s, df_h)
        em_paths[:, h] = np.mean(dy_h[:, N_AE_SERIES:], axis=1)
        fx_paths[:, h] = np.mean(dy_h[:, N_AE_SERIES::4], axis=1)

    # Top Row: Period-by-Period GIRF (h = 0..8 weeks) with 90% CIs for BOTH series
    ax_t = axes[0, idx_r]
    fx_m, fx_lo, fx_hi = np.mean(fx_paths, axis=0), np.quantile(fx_paths, 0.05, axis=0), np.quantile(fx_paths, 0.95, axis=0)
    em_m, em_lo, em_hi = np.mean(em_paths, axis=0), np.quantile(em_paths, 0.05, axis=0), np.quantile(em_paths, 0.95, axis=0)

    ax_t.plot(horizons, fx_m, color=col, marker="o", markersize=4.5, linewidth=1.6, label="EM FX (Mean & 90% CI)")
    ax_t.fill_between(horizons, fx_lo, fx_hi, color=col, alpha=0.18)
    ax_t.plot(horizons, em_m, color="black", linestyle="--", marker="s", markersize=3.8, linewidth=1.3, label="EM Aggregate (Mean & 90% CI)")
    ax_t.fill_between(horizons, em_lo, em_hi, color="gray", alpha=0.16)
    ax_t.axhline(0, color="black", linestyle=":", linewidth=0.8)
    ax_t.set_xticks(horizons)
    ax_t.set_ylim(-0.02, 0.52)
    ax_t.grid(True, linestyle=":", alpha=0.45)
    ax_t.set_title(top_title, fontweight="bold")
    if idx_r == 0:
        ax_t.set_ylabel("Period Response ($z$-score SD)")
        ax_t.legend(loc="upper right", framealpha=0.92)

    # Bottom Row: Cumulative GIRF (h = 0..8 weeks) with 90% CIs
    ax_b = axes[1, idx_r]
    cfx = np.cumsum(fx_paths, axis=1)
    cem = np.cumsum(em_paths, axis=1)
    cfx_m, cfx_lo, cfx_hi = np.mean(cfx, axis=0), np.quantile(cfx, 0.05, axis=0), np.quantile(cfx, 0.95, axis=0)
    cem_m, cem_lo, cem_hi = np.mean(cem, axis=0), np.quantile(cem, 0.05, axis=0), np.quantile(cem, 0.95, axis=0)

    ax_b.plot(horizons, cfx_m, color=col, marker="o", markersize=4.5, linewidth=1.6, label="Cumulative EM FX")
    ax_b.fill_between(horizons, cfx_lo, cfx_hi, color=col, alpha=0.18)
    ax_b.plot(horizons, cem_m, color="black", linestyle="--", marker="s", markersize=3.8, linewidth=1.3, label="Cumulative EM Aggregate")
    ax_b.fill_between(horizons, cem_lo, cem_hi, color="gray", alpha=0.16)
    ax_b.axhline(0, color="black", linestyle=":", linewidth=0.8)
    ax_b.set_xticks(horizons)
    ax_b.set_ylim(-0.02, 0.54)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.set_title(bot_title, fontweight="bold")
    ax_b.set_xlabel("Lag Horizon $h$ (Weeks)")
    ax_b.annotate(f"8w Cum: +{cfx_m[-1]:.3f}", xy=(8, cfx_m[-1]), xytext=(4.3, cfx_m[-1] + 0.06), fontsize=8, fontweight="bold", color=col)
    if idx_r == 0:
        ax_b.set_ylabel("Cumulative Response ($z$-score SD)")
        ax_b.legend(loc="lower right", framealpha=0.92)

fig.suptitle("Regime-Conditional Period and Cumulative GIRFs to a 90th-Percentile FOMC Surprise ($\\delta_{\\mathrm{Fed}} = 2.369\\,\\mathrm{SD}$)", fontsize=11, fontweight="bold", y=0.98)
fig.savefig("fig6_regime_girfs.pdf", bbox_inches="tight")
fig.savefig("fig6_regime_girfs.png", bbox_inches="tight")
plt.close(fig)
print("Generated conventional 2x3 Period & Cumulative GIRF figure (fig6_regime_girfs.pdf)!")
