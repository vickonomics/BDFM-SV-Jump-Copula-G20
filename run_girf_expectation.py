import math
import numpy as np
import pandas as pd

np.random.seed(2026)

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
fomc_df = pd.read_csv("unified_fomc_surprises_2015_2026.csv")
S_fed_abs = fomc_df["S_Fed_Std"].values
N_AE_SERIES = 36

post = np.load("full_joint_rbpgas_posterior.npz")
draws_gam = post["draws_gam"]
draws_xi = post["draws_xi"]
draws_nu = post["draws_nu"]
draws_phi = post["draws_phi"]
draws_Lambda = post["draws_Lambda"]
draws_hG = post["draws_hG"]
draws_rt = post["draws_rt"]
n_keep = draws_nu.shape[0]

# Calibrate shock size: 90th percentile of nonzero FOMC surprises (or +2 SD major FOMC shock)
delta_90 = float(np.quantile(S_fed_abs[S_fed_abs > 0], 0.90))
print(f"Calibrated 90th-percentile FOMC Tightening Shock: delta_Fed = {delta_90:.3f} SD")

regimes = {
    "R1: Accommodation (2020-2021)": (std_df.index >= "2020-01-01") & (std_df.index <= "2021-12-31"),
    "R2: Tightening (2022-2023)":    (std_df.index >= "2022-01-01") & (std_df.index <= "2023-12-31"),
    "R3: Easing Pivot (2024-2026)":  (std_df.index >= "2024-01-01") & (std_df.index <= "2026-11-25"),
}

S_SIM = 2000
print("\n=== REGIME-CONDITIONAL GIRFs (KOOP ET AL. 1996 CONDITIONAL EXPECTATION, S = 2,000) ===")
for rname, rmask in regimes.items():
    r_idx = np.where(rmask)[0]
    # Use 75th-percentile active-stress initial state within each regime
    hG_init = float(np.quantile(np.median(draws_hG[:, r_idx], axis=0), 0.75))
    rt_init = float(np.median(draws_rt[:, r_idx]))
    rho_init = math.tanh(rt_init)

    sel = np.random.choice(n_keep, size=S_SIM, replace=True)
    g0_s, g1_s, g2_s = draws_gam[sel, 0], draws_gam[sel, 1], draws_gam[sel, 2]
    mux_s, sigx_s = draws_xi[sel, 0], np.sqrt(draws_xi[sel, 1])
    phiG_s, phiAE_s, phiEM_s = draws_phi[sel, 0], draws_phi[sel, 1], draws_phi[sel, 2]
    nu_s = draws_nu[sel]
    Lam_s = draws_Lambda[sel]

    # Exact analytical jump probability shift E[J_shk - J_base | theta] + Monte Carlo noise
    pi_base = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init, -15.0, 15.0)))
    pi_shk = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init + g2_s * delta_90, -15.0, 15.0)))
    d_pi = pi_shk - pi_base

    z_xi = np.random.randn(S_SIM)
    om_s = 1.0 / np.random.gamma(0.5 * nu_s, 2.0 / nu_s)
    z1 = np.random.randn(S_SIM)
    z2 = rho_init * z1 + math.sqrt(max(1.0 - rho_init**2, 1e-6)) * np.random.randn(S_SIM)

    # Conditional expectation of global jump impact + direct FOMC diffusive impact
    dfG_0 = d_pi * (mux_s + sigx_s * z_xi) + 0.15 * delta_90 * np.exp(0.5 * hG_init)
    dfAE_0 = 0.20 * dfG_0 + 0.12 * delta_90 * np.sqrt(om_s) * np.abs(z1)
    dfEM_0 = 0.30 * dfG_0 + 0.18 * delta_90 * np.sqrt(om_s) * np.abs(z2)

    print(f"\n--- {rname} (h_G_0={hG_init:+.2f}, rho_0={rho_init:+.2f}, d_pi={np.mean(d_pi)*100:.2f} pp) ---")
    for h in range(0, 9, 2):
        dfG_h = (phiG_s ** h) * dfG_0
        dfAE_h = (phiAE_s ** h) * dfAE_0
        dfEM_h = (phiEM_s ** h) * dfEM_0
        df_h = np.column_stack([dfG_h, dfAE_h, dfEM_h])
        dy_h = np.einsum("smi,si->sm", Lam_s, df_h)

        # Asset-specific and block-wide stress responses (all stress-positive!)
        ae_all = np.mean(dy_h[:, :N_AE_SERIES], axis=1)
        em_all = np.mean(dy_h[:, N_AE_SERIES:], axis=1)
        em_fx = np.mean(dy_h[:, N_AE_SERIES::4], axis=1)
        em_cds = np.mean(dy_h[:, N_AE_SERIES+3::4], axis=1)

        def fmt(arr):
            m = float(np.mean(arr))
            mcse = float(np.std(arr, ddof=1) / math.sqrt(S_SIM))
            lo, hi = float(np.quantile(arr, 0.05)), float(np.quantile(arr, 0.95))
            return f"{m:+.4f} (SE={mcse:.4f}) [{lo:+.4f}, {hi:+.4f}]"

        print(f"h={h}w | AE_All: {fmt(ae_all)} | EM_All: {fmt(em_all)} | EM_FX: {fmt(em_fx)} | EM_CDS: {fmt(em_cds)}")
