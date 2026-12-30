# BDFM-SV-Jump-Copula-G20
Replication code and data for High-Dimensional Bayesian Dynamic Factor Models with Self-Exciting Jumps and Dynamic Student-t Copulas: G20 Spillovers (2015–2026)
# Replication Package: High-Dimensional Bayesian Dynamic Factor Models with Self-Exciting Jumps and Dynamic Student-t Copulas: G20 Spillovers (2015–2026)

This repository provides the complete raw and processed datasets, saved one-stage RB-PGAS posterior draws, Python replication scripts, and publication-ready vector PDF figures for reproducing all empirical diagnostics, parameter estimates, Bayesian model comparisons, regime-conditional Generalized Impulse Response Functions (GIRFs), Monte Carlo experiments, and robustness checks in the manuscript.

---

## Complete Repository Inventory (52 Files)

### 1. Processed Panels, FOMC Surprises, and Saved Posterior Draws (4 Files)
- `g20_68_prestandardized_weekly.csv`: Pre-standardized, sign-aligned weekly financial stress series ($M = 68$ indicators across $N = 17$ G20 economies, $T = 620$ weeks from January 14, 2015 through November 25, 2026; Section 4.1–4.2, Table 4).
- `g20_68_weekly_stress.csv`: Standardized ($z$-score) $M = 68, T = 620$ G20 weekly stress panel used for state-space estimation.
- `unified_fomc_surprises_2015_2026.csv`: Unified 2015–2026 FOMC announcement-day 2-year U.S. Treasury yield (`DGS2`) surprise series ($S_t^{\text{Fed}}$; Section 4.3).
- `full_joint_rbpgas_posterior.npz`: Saved posterior draws from the full one-stage Woodbury-accelerated RB-PGAS MCMC sampler ($G = 5,000$ sweeps, $1,500$ burn-in, $3,500$ retained draws, $N_p = 300$ particles) enabling immediate reproduction of all posterior tables and figures.

### 2. Country-Level Sovereign Yield, Equity, and CDS Source Datasets (17 Files)
- **Advanced Economy 10-Year Sovereign Yields (7 files):**
  - `AUS_Y10.csv` (Australia), `CAN_Y10.csv` (Canada), `DEU_Y10.csv` (Germany), `FRA_Y10.csv` (France), `GBR_Y10.csv` (United Kingdom), `ITA_Y10.csv` (Italy), `JPN_Y10.csv` (Japan), `KOR_Y10.csv` (South Korea). *(U.S. 10-year yield `DGS10`, Moody's Baa spread `BAA10Y`, and bilateral FX rates are fetched directly via FRED/Yahoo in `extract_68_series.py`.)*
- **Emerging Market 10-Year Sovereign Yields, Equities, and CDS (9 files):**
  - `BRA_Y10.csv` (Brazil), `CHN_Y10.csv` (China), `IDN_Y10.csv` (Indonesia), `IND_Y10.csv` (India), `MEX_Y10.csv` (Mexico), `TUR_Y10.csv` (Türkiye), `ZAF_Y10.csv` (South Africa).
  - `SAU_EQ.csv` (Saudi Arabia Tadawul All Share Index `TASI`), `SAU_CDS10Y.csv` (Saudi Arabia 10Y USD Sovereign CDS `SAGV10YUSAC`).

### 3. Python Replication & Figure-Generation Scripts (19 Files)
- **Data Extraction & Preliminary Diagnostics (Section 4):**
  - `extract_68_series.py`: Builds and aligns the balanced $M = 68, T = 620$ G20 panel from raw daily CSVs and FRED/Yahoo tickers (Sections 4.1–4.2, Tables 2–4).
  - `run_all_section3.py` & `run_all_section3_pure.py`: Runs ADF, PP, KPSS, KSS nonlinear unit-root, ARCH-LM, White cross-product, and BDS nonlinear independence tests (Section 4.4, Table 5).
  - `plot_fig1_pure.py` & `plot_fig1_pure2.py`: Generates the 4-panel preliminary diagnostics figure (`fig1a_kss.pdf`–`fig1d_rolling_corr.pdf` and `fig_preliminary_diagnostics.pdf`).
- **One-Stage Joint RB-PGAS Estimation & Cyclical Analysis (Sections 3 & 5.1–5.5):**
  - `run_full_joint_rbpgas.py`: Executes the core Woodbury-accelerated RB-PGAS sampler with Pólya–Gamma data augmentation (Section 3.4, Appendix A).
  - `run_section4_pure.py`: Runs full-sample posterior estimation and parameter summary routines (Section 5.3, Table 9).
  - `analyze_gfc_cycles.py`: Computes Hamilton (1989, 2018) cyclical asymmetry statistics, jump trigger decompositions, and business-cycle lead–lag correlations, generating `fig_gfc_business_cycle.pdf` (Section 5.1, Figure 2).
  - `plot_fig2_seperate.py` & `fix_fig2_readability.py`: Generates global/regional loading plots and variance decompositions (`fig2a_global_loadings.pdf`, `fig2b_regional_loadings.pdf`, `fig2c_vardecomp.pdf`; Section 5.2, Tables 7–8).
  - `restore_orig_fig5.py`, `fix_fig5_copula.py`, & `regenerate_all_figures.py`: Generates the logistic jump-intensity surface (`fig3_jump_surface.pdf`), smoothed global factor/volatility/jump trajectories (`fig4_global_factor_and_jumps.pdf`), and dynamic Student-$t$ copula correlation and upper-tail dependence trajectories (`fig5_dynamic_copula_tail.pdf`; Sections 5.3–5.5).
- **Model Comparison & Regime-Conditional GIRFs (Sections 5.6–5.7):**
  - `run_step2_models_and_jumps.py`: Evaluates nested model specifications ($\mathcal{M}_0$–$\mathcal{M}_3$), Meng–Wong bridge-sampling log marginal likelihoods, Bayes factors, and predictive scores (Section 5.6, Table 10).
  - `run_girf_expectation.py`, `fix_fig6_girfs.py`, & `fix_fig6_conventional.py`: Simulates Koop et al. (1996) regime-conditional GIRFs across $\mathcal{R}_1$ (2020–2021), $\mathcal{R}_2$ (2022–2023), and $\mathcal{R}_3$ (2024–2026) ($S = 2,000$ paired simulations), generating `fig6_regime_girfs.pdf` (Section 5.7, Table 11).
- **Robustness, Monte Carlo Recovery, & Convergence Diagnostics (Sections 6–7):**
  - `run_section6_robustness.py`: Executes pre/post-2023 subsample stability, country-exclusion ($N = 15, M = 60$), loose-prior, and $+1.0\text{ SD}$ shock-sizing checks (Section 6, Table 12).
  - `run_mc_panel_a.py`: Runs the $R = 50$ finite-sample Monte Carlo parameter recovery experiment (Section 7.1, Table 13).
  - `postprocess_all_tables.py`: Compiles summary parameter tables, variance decompositions, and MCMC convergence diagnostics (Tables 7–9, 12, 14).

### 4. Publication Vector PDF Figures (12 Files)
- `fig1a_kss.pdf`: Panel (a) — KSS nonlinear unit-root $t_{\text{NL}}$ distribution across AE and EM series.
- `fig1b_arch.pdf`: Panel (b) — $\text{ARCH-LM}(12)$ conditional heteroskedasticity statistics by asset class.
- `fig1c_bds.pdf`: Panel (c) — BDS nonlinear independence rejection rates before and after linear DFM-SV filtering.
- `fig1d_rolling_corr.pdf`: Panel (d) — 52-week rolling AE–EM cross-regional stress correlation (2015–2026).
- `fig_preliminary_diagnostics.pdf`: Combined 4-panel preliminary diagnostics figure.
- `fig_gfc_business_cycle.pdf`: Hamilton (2018) regression-filtered Global Financial Cycle ($f_t^G$) vs. G20 macro-financial activity cycle and dynamic lead–lag cross-correlations ($\ell \in [-12, +12]$ weeks).
- `fig2a_global_loadings.pdf`: Global Financial Cycle factor loadings ($\lambda_m^G$) and 90% HPDIs across all $M = 68$ G20 indicators.
- `fig2b_regional_loadings.pdf`: Regional block factor loadings ($\lambda_m^{AE}, \lambda_m^{EM}$) and 90% HPDIs across all $M = 68$ G20 indicators.
- `fig2c_vardecomp.pdf`: Orthogonal variance decomposition across all $N = 17$ G20 economies.
- `fig3_jump_surface.pdf`: Estimated self-exciting logistic jump-intensity contour surface $\pi_t(h_{t-1}^G, |S_t^{\text{Fed}}|)$ with historical FOMC weeks overlaid.
- `fig4_global_factor_and_jumps.pdf`: One-stage joint posterior median $f_t^G$ (with 90% credible band), $h_t^G$, and weekly jump probabilities $P(J_t = 1 \mid \mathbf{y}_{1:T})$.
- `fig5_dynamic_copula_tail.pdf`: Dynamic Student-$t$ copula correlation $\rho_t = \tanh(\tilde{\rho}_t)$ (with 90% credible band) and implied upper-tail dependence $\tau_t^U$.
- `fig6_regime_girfs.pdf`: Regime-conditional period-by-period and cumulative GIRFs ($h = 0, \dots, 8$ weeks) with 90% credible intervals across $\mathcal{R}_1$, $\mathcal{R}_2$, and $\mathcal{R}_3$.

---

## Quick Start

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Reproduce all publication figures and tables immediately from `full_joint_rbpgas_posterior.npz`:**
   ```bash
   python postprocess_all_tables.py
   python regenerate_all_figures.py
   python plot_fig2_seperate.py
   python analyze_gfc_cycles.py
   python fix_fig6_conventional.py
   ```
3. **Re-run full MCMC estimation from scratch (optional, ~92 min on standard laptop CPU):**
   ```bash
   python run_full_joint_rbpgas.py
   ```
