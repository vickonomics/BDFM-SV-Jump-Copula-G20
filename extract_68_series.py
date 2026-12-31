import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import pandas_datareader.data as web

warnings.filterwarnings("ignore")

# 1. SAMPLE WINDOW (T = 620 WEEKS: JAN 14, 2015 - NOV 25, 2026)
RAW_START = "2015-01-01"
RAW_END = "2026-11-25"
FIRST_WED = "2015-01-07"   # Initial differencing base week
LAST_WED = "2026-11-25"    # Final Wednesday (T = 620 weeks)

G20_COUNTRIES = [
    ("USA", "AE", "FRED",  "DTWEXBGS", False, "^GSPC"),
    ("GBR", "AE", "FRED",  "DEXUSUK",  True,  "^FTSE"),
    ("DEU", "AE", "FRED",  "DEXUSEU",  True,  "^GDAXI"),
    ("FRA", "AE", "FRED",  "DEXUSEU",  True,  "^FCHI"),
    ("ITA", "AE", "FRED",  "DEXUSEU",  True,  "FTSEMIB.MI"),
    ("JPN", "AE", "FRED",  "DEXJPUS",  False, "^N225"),
    ("CAN", "AE", "FRED",  "DEXCAUS",  False, "^GSPTSE"),
    ("AUS", "AE", "FRED",  "DEXUSAL",  True,  "^AXJO"),
    ("KOR", "AE", "FRED",  "DEXKOUS",  False, "^KS11"),
    ("CHN", "EM", "FRED",  "DEXCHUS",  False, "000001.SS"),  # SSE Composite (or override via CHN_EQ.csv)
    ("IND", "EM", "FRED",  "DEXINUS",  False, "^NSEI"),
    ("BRA", "EM", "FRED",  "DEXBZUS",  False, "^BVSP"),
    ("MEX", "EM", "FRED",  "DEXMXUS",  False, "^MXX"),
    ("IDN", "EM", "YAHOO", "IDR=X",    False, "^JKSE"),
    ("ZAF", "EM", "FRED",  "DEXSFUS",  False, "EZA"),
    ("TUR", "EM", "YAHOO", "TRY=X",    False, "XU100.IS"),
    ("SAU", "EM", "YAHOO", "SAR=X",    False, "KSA"),        # MSCI Saudi Arabia (or override via SAU_EQ.csv)
]

# 2. DOWNLOAD FRED & YAHOO SERIES (SEQUENTIAL TO AVOID DB LOCKS)
print("Step 1/4: Downloading FRED series (FX, DGS10, BAA10Y)...")
fred_tickers = list({c[3] for c in G20_COUNTRIES if c[2] == "FRED"} | {"DGS10", "BAA10Y"})
fred_df = web.DataReader(fred_tickers, "fred", RAW_START, RAW_END)

print("Step 2/4: Downloading Yahoo Finance series sequentially...")
yahoo_tickers = sorted(list({c[3] for c in G20_COUNTRIES if c[2] == "YAHOO"} | {c[5] for c in G20_COUNTRIES}))
yahoo_series = {}
for tkr in yahoo_tickers:
    try:
        df_t = yf.download(tkr, start=RAW_START, end=RAW_END, progress=False, threads=False)
        if not df_t.empty:
            close_col = df_t["Close"].iloc[:, 0] if isinstance(df_t["Close"], pd.DataFrame) else df_t["Close"]
            yahoo_series[tkr] = close_col
        else:
            print(f"   [WARNING] Empty download for {tkr}")
    except Exception as e:
        print(f"   [WARNING] Failed download for {tkr}: {e}")

yahoo_df = pd.DataFrame(yahoo_series)

# Align onto Monday-Friday business days with LOCF holiday imputation
daily = fred_df.join(yahoo_df, how="outer").sort_index()
daily = daily[daily.index.dayofweek < 5].ffill()

# Optional local CSV overrides for any equity index (e.g., CHN_EQ.csv, SAU_EQ.csv from Investing.com)
for iso, _, _, _, _, eq_tkr in G20_COUNTRIES:
    eq_csv_name = f"{iso}_EQ.csv"
    if os.path.exists(eq_csv_name):
        eq_csv = pd.read_csv(eq_csv_name)
        eq_csv["Date"] = pd.to_datetime(eq_csv["Date"])
        val_col = "Price" if "Price" in eq_csv.columns else eq_csv.columns[1]
        eq_ser = pd.to_numeric(eq_csv[val_col].astype(str).str.replace(",", ""), errors="coerce")
        eq_ser.index = eq_csv["Date"]
        daily[eq_tkr] = eq_ser.sort_index().reindex(daily.index).ffill()
        print(f"   Loaded local equity override: {eq_csv_name}")

# 3. LOAD INVESTING.COM BOND YIELDS & SAUDI CDS
print("Step 3/4: Loading Investing.com bond yields & Saudi CDS...")
for iso, _, _, _, _, _ in G20_COUNTRIES:
    if iso == "USA":
        daily["USA_Y10"] = daily["DGS10"]
        continue
    if iso == "SAU":
        if os.path.exists("SAU_CDS10Y.csv"):
            sau_csv = pd.read_csv("SAU_CDS10Y.csv")
            sau_csv["Date"] = pd.to_datetime(sau_csv["Date"])
            val_col = "Price" if "Price" in sau_csv.columns else sau_csv.columns[1]
            sau_cds = pd.to_numeric(sau_csv[val_col].astype(str).str.replace(",", ""), errors="coerce") / 100.0
            sau_cds.index = sau_csv["Date"]
            daily["SAU_CDS_LEVEL"] = sau_cds.sort_index().reindex(daily.index).ffill()
            daily["SAU_Y10"] = daily["DGS10"] + daily["SAU_CDS_LEVEL"]
        else:
            print("   [WARNING] Missing SAU_CDS10Y.csv")
            daily["SAU_CDS_LEVEL"] = np.nan
            daily["SAU_Y10"] = np.nan
        continue

    fname = f"{iso}_Y10.csv"
    if os.path.exists(fname):
        y_csv = pd.read_csv(fname)
        y_csv["Date"] = pd.to_datetime(y_csv["Date"])
        val_col = "Price" if "Price" in y_csv.columns else y_csv.columns[1]
        y_ser = pd.to_numeric(y_csv[val_col].astype(str).str.replace("%", ""), errors="coerce")
        y_ser.index = y_csv["Date"]
        daily[f"{iso}_Y10"] = y_ser.sort_index().reindex(daily.index).ffill()
    else:
        print(f"   [WARNING] Missing file: {fname}")
        daily[f"{iso}_Y10"] = np.nan

# 4. WEDNESDAY RESAMPLING, TRANSFORMATIONS & SIGN-ALIGNMENT
print("Step 4/4: Resampling to Wednesday-to-Wednesday & transforming...")
weekly = daily.resample("W-WED").last().loc[FIRST_WED:LAST_WED]
us_10y = weekly["DGS10"]

panel = {}
for iso, block, fx_src, fx_tkr, inv_fx, eq_tkr in G20_COUNTRIES:
    fx = (1.0 / weekly[fx_tkr]) if inv_fx else weekly[fx_tkr]
    panel[f"{iso}_FX"] = 100.0 * np.log(fx / fx.shift(1))
    panel[f"{iso}_RATE"] = weekly[f"{iso}_Y10"].diff()
    panel[f"{iso}_EQ"] = -100.0 * np.log(weekly[eq_tkr] / weekly[eq_tkr].shift(1))
    if iso == "USA":
        panel[f"{iso}_CDS"] = weekly["BAA10Y"].diff()
    elif iso == "SAU":
        panel[f"{iso}_CDS"] = weekly["SAU_CDS_LEVEL"].diff()
    else:
        panel[f"{iso}_CDS"] = (weekly[f"{iso}_Y10"] - us_10y).diff()

ordered_cols = [f"{c[0]}_{v}" for c in G20_COUNTRIES for v in ["FX", "RATE", "EQ", "CDS"]]
pre_std = pd.DataFrame(panel, index=weekly.index).iloc[1:][ordered_cols]
standardized = (pre_std - pre_std.mean()) / pre_std.std(ddof=1)

pre_std.to_csv("g20_68_prestandardized_weekly.csv", index_label="Date")
standardized.to_csv("g20_68_weekly_stress.csv", index_label="Date")

print(f"\nDONE! Shape: T = {pre_std.shape[0]} weeks x M = {pre_std.shape[1]} series")
print(f"Date Range : {pre_std.index.min().date()} to {pre_std.index.max().date()}")
print(f"Total NaNs : {pre_std.isna().sum().sum()}")
if pre_std.isna().sum().sum() > 0:
    print("\nMissing values breakdown by column:")
    print(pre_std.isna().sum()[pre_std.isna().sum() > 0])
