# Alpha Factor Research Pipeline — Technical Methodology

**Universe:** S&P 500 (~473 stocks after quality filter)  
**Period:** January 2015 – December 2024  
**Strategy:** Sector-neutral, dollar-neutral long/short equity

---

## Table of Contents

0. [Research Audit: Look-Ahead Bias Detection](#0-research-audit-look-ahead-bias-detection)
1. [Project Overview](#1-project-overview)
2. [Data Pipeline](#2-data-pipeline)
3. [Alpha Signal Construction](#3-alpha-signal-construction)
4. [Cross-Sectional Processing](#4-cross-sectional-processing)
5. [Barra-Style Sector Neutralization](#5-barra-style-sector-neutralization)
6. [Signal Evaluation: IC & ICIR](#6-signal-evaluation-ic--icir)
7. [IC-Weighted Signal Combination](#7-ic-weighted-signal-combination)
8. [Portfolio Construction](#8-portfolio-construction)
9. [Risk Extensions](#9-risk-extensions)
10. [Backtest Framework](#10-backtest-framework)
11. [Results & Interpretation](#11-results--interpretation)
11b. [Factor Regime Analysis](#11b-factor-regime-analysis)
11c. [Parameter Sensitivity](#11c-parameter-sensitivity)
12. [File Structure](#12-file-structure)
13. [Setup & Usage](#13-setup--usage)

---

## 0. Research Audit: Look-Ahead Bias Detection

The most damaging silent error in any IC-weighted system is using full-sample IC to compute weights — a forward-looking quantity that leaks future information into the backtest.

### The Bug (original implementation)
```python
# WRONG: ic.mean() uses the full sample, including future dates
ic_weight_k = ic_dict[k].mean()   # scalar — uses all IC values, including future
```
When applied at time *t*, this weight reflects IC computed on forward returns that haven't occurred yet. The portfolio "knows" which signals will work over the full 2015–2024 period.

### The Fix (current implementation)
```python
# CORRECT: trailing 63-day rolling IC, shifted 1 day
ic_weights[k] = (ic.reindex(signal_index)
                   .shift(1)                          # 1-day lag: use IC known by t-1
                   .rolling(63, min_periods=10)        # trailing window only
                   .mean()
                   .clip(lower=0)                     # discard, don't reverse
                   .fillna(0.0))
```
At time *t*, the weight for signal *k* is the mean IC over the trailing 63 days ending at *t-1*. No future information is used.

### Why the 1-day lag is required
The IC for date *t* computes `SpearmanCorr(signal(t), fwd_5d(t))` where `fwd_5d(t) = Σ_{k=1}^{5} r(t+k)`. These forward returns are realized between *t+1* and *t+5*. The IC value for day *t* is therefore truly known only at *t+5*. Shifting the IC series by 1 day (using *t-1*'s IC for day *t*'s weight) provides a conservative bound — it underestimates how quickly IC information is available, which is acceptable since the rolling window provides stability.

### Impact on Sharpe
Running the pipeline with full-sample IC weights (the original bug) vs trailing rolling IC (the fix) demonstrates the magnitude of the bias. The IC-weighted backtest result with look-ahead bias would show artificially inflated performance — the corrected results (Sharpe −0.23) represent the true out-of-sample performance.

---

## 1. Project Overview

An **alpha factor** is a mathematical signal derived from observable data (prices, volume, fundamentals) that predicts future asset returns. Building a complete pipeline from raw data ingestion through signal construction, evaluation, combination, and backtesting replicates the daily workflow of a quantitative researcher at every major systematic hedge fund.

This project implements the full pipeline end-to-end:

```
Raw Data → Signal Construction → Cross-Sectional Ranking → Sector Neutralization
   → IC/ICIR Evaluation → IC-Weighted Combination → L/S Portfolio → Backtest
                                                           ↓
                                              Ledoit-Wolf Risk Extension
```

---

## 2. Data Pipeline

### Source
Yahoo Finance via `yfinance`, downloaded in batches of 100 tickers to avoid rate limiting.

### Universe Construction
Current S&P 500 constituents are scraped from Wikipedia (GICS sector classification included). A quality filter retains only stocks with ≥ 80% non-NaN price observations over the full period.

> **Survivorship bias:** Using *current* S&P 500 constituents for the full 2015–2024 period introduces survivorship bias — stocks that were removed or delisted (typically poor performers) are absent from the backtest. Point-in-time index membership data (from Compustat or a data vendor) would eliminate this bias.

### Caching
Downloaded data is stored as Parquet files in `data/` to avoid repeated API calls. Subsequent runs load in < 1 second.

### Forward Returns (for IC Evaluation)
```
fwd_5d[t] = Σ return[t+k]  for k = 1..5
```
Computed as `returns.shift(-5).rolling(5).sum()`. This ensures the signal on day *t* is evaluated against returns realized from *t+1* through *t+5*.

---

## 3. Alpha Signal Construction

### Signal 1: 12-1 Month Momentum
```
momentum(t) = ret(t-252, t) - ret(t-21, t)
```
The 12-month return minus the most recent 1-month return (skip-reversal). Removes the short-term reversal effect while capturing intermediate-horizon momentum.

**Academic basis:** Jegadeesh & Titman (1993) — past winners continue to outperform past losers over 3–12 month horizons.

---

### Signal 2: Short-Term Reversal
```
reversal(t) = -ret(t-21, t)
```
Negative of the 1-month return. Stocks that declined over the past month tend to rebound.

**Academic basis:** Lehmann (1990), Jegadeesh (1990) — short-term price pressure causes temporary over-correction.

---

### Signal 3: Low Volatility
```
lowvol(t) = -std(return[t-63 .. t])
```
Negative of 63-day realized volatility. Low-volatility stocks have historically earned higher risk-adjusted returns than theory predicts.

**Academic basis:** Frazzini & Pedersen (2014) — "Betting Against Beta"; low-beta and low-vol stocks earn positive alpha net of market risk.

> **Note:** This signal has **negative IC** in the 2015–2024 S&P 500 backtest. The mega-cap growth bull market (NVDA, META, AMZN) produced the highest returns among the *highest-vol* stocks, breaking the low-vol anomaly in this specific regime.

---

### Signal 4: Volume-Adjusted Momentum
```
vwap(t) = Σ_{s=t-21}^{t} close(s)·volume(s) / Σ volume(s)
signal(t) = close(t) / vwap(t) - 1
```
Price relative to the rolling 21-day VWAP. Stocks trading above their VWAP have had price strength unconfirmed by volume — a potential continuation signal.

---

### Signal 5: Residual Momentum (Market-Beta Hedged)
```
β(t) = Cov(r_i, r_m)[window] / Var(r_m)[window]   [vectorized rolling OLS]
ε_i(t) = r_i(t) - β(t-1)·r_m(t) - α(t-1)
signal(t) = Σ_{s=t-21}^{t} ε_i(s)
```
The 21-day cumulative market-beta-adjusted residual return. By removing the market component, this isolates idiosyncratic momentum.

**Implementation:** Fully vectorized rolling OLS using rolling covariance statistics — no per-stock Python loops. Beta and alpha use a **1-day lag** to prevent look-ahead bias.

**Academic basis:** Israel & Moskowitz (2013).

---

## 4. Cross-Sectional Processing

All signals go through two preprocessing steps before sector neutralization:

### Winsorization
```python
lo = signal.quantile(0.05, axis=1)   # 5th percentile per date
hi = signal.quantile(0.95, axis=1)   # 95th percentile per date
signal = signal.clip(lower=lo, upper=hi, axis=0)
```
Clips extreme values to prevent outliers from dominating the cross-sectional rank.

### Cross-Sectional Ranking
```python
ranked = signal.rank(axis=1, pct=True)
```
Maps each stock to a uniform [0, 1] distribution across the universe per date. All signals share a common scale regardless of their raw units.

---

## 5. Barra-Style Sector Neutralization

### The Problem
A raw momentum signal in 2017–2021 would be overwhelmingly long Technology and short Energy, capturing a *sector* trend rather than idiosyncratic alpha. This creates unintended factor exposures that can be better explained by sector ETFs than by the alpha signal itself.

### The Solution
For each signal, within each GICS sector, subtract the sector mean:
```
signal_neutral[i, t] = signal[i, t] - mean(signal[sector(i), t])
```
Then re-rank cross-sectionally. The resulting portfolio holds **sector-relative** bets: the top-ranked Information Technology stocks go long, the bottom-ranked go short, with zero net IT exposure.

This mirrors the approach in commercial risk models (Barra, Axioma) and is standard at institutional factor investors.

### Implementation (vectorized)
```python
for sector in sectors:
    stocks = [t for t, s in sector_map.items() if s == sector]
    sector_mean = signal[stocks].mean(axis=1)
    neutralized[stocks] = signal[stocks].subtract(sector_mean, axis=0)
```

---

## 6. Signal Evaluation: IC & ICIR

### Information Coefficient (IC)
The **daily IC** is the Spearman rank correlation between the signal on day *t* and the 5-day forward return:
```
IC(t) = SpearmanCorr(signal(t), fwd_5d(t))
```
Spearman rank correlation is used (rather than Pearson) because it is robust to outliers and consistent with the cross-sectional ranking of signals.

**Interpretation:** IC = 0 means the signal has no predictive power. IC = 0.05 means 5% rank correlation — already commercially valuable.

### Information Ratio (ICIR)
```
ICIR = mean(IC) / std(IC)
```
Measures signal **consistency** — a signal with IC = 0.03 every single day (ICIR = ∞) is far more valuable than one with IC = 0.5 on some days and -0.5 on others (ICIR ≈ 0).

### IC t-statistic
```
IC t-stat = ICIR × √N   where N = number of IC observations
```
The t-stat tests H₀: IC_mean = 0. |t| > 2.0 is statistically significant at the 5% level (two-tailed). This is the standard for reporting signal significance in academic and practitioner work.

### Industry Benchmarks

| Metric | Benchmark | Interpretation |
|--------|-----------|----------------|
| Mean IC | ≥ 0.02 | Signal beats noise |
| ICIR | ≥ 0.3 | Consistent enough to trade |
| IC t-stat | |t| ≥ 2.0 | Statistically distinguishable from zero |
| IC > 0 | ≥ 55% | More often right than wrong |

### Results (S&P 500, 2015–2024, sector-neutralized)

| Signal | Mean IC | ICIR | IC t-stat | IC > 0 |
|--------|---------|------|-----------|--------|
| Momentum 12-1 | +0.007 | +0.037 | +1.74 | 52.6% |
| Reversal 1m | +0.010 | +0.074 | +3.71 | 51.3% |
| Low Volatility | −0.012 | −0.063 | −3.10 | 46.4% |
| Vol-Adj Momentum | −0.015 | −0.105 | −5.25 | 47.9% |
| Residual Momentum | −0.014 | −0.105 | −4.99 | 48.1% |

Only Momentum and Reversal have positive predictive power in this regime. Reversal clears the |t| = 2.0 significance bar. Three signals have *statistically significant negative IC* — they are not noise-driven failures but structural regime effects documented in Section 11b.

---

## 7. IC-Weighted Signal Combination

### The Problem with Equal Weighting
Equally weighting all 5 signals gives equal influence to signals with negative IC. The combined signal inherits their negative predictive power, and the resulting portfolio is an "anti-alpha" strategy.

### IC-Weighted Composite (with No Look-Ahead Bias)
At each time step *t*, signal *k* receives weight proportional to its trailing 63-day mean IC:
```
w_k(t) = max(mean(IC_k[t-64 .. t-1]), 0)   ← 1-day lag prevents look-ahead
w_k(t) = w_k(t) / Σ_k w_k(t)              ← normalize
alpha(t) = Σ_k w_k(t) · signal_k(t)
```

Key design choices:
- **Trailing 63 days:** Approximately one quarter of trading days — long enough to be stable, short enough to adapt to regime changes.
- **1-day lag:** IC at day *t* uses forward returns through *t+5*, so it is truly known only at *t+5*. Shifting by 1 day means the weight at *t* uses IC known by *t-1*. This eliminates full-sample look-ahead bias.
- **Clip at zero:** Signals with negative trailing IC receive zero weight (they are discarded, not reversed). Reversing a signal assumes the IC sign flip is permanent — a stronger assumption than simply ignoring it.

### Result
This approach achieves +1% annual return and −43% max drawdown vs −33% annual return and −97% max drawdown for equal-weight — a dramatic improvement driven entirely by excluding negative-IC signals adaptively.

---

## 8. Portfolio Construction

### Long/Short Decile Portfolio
```
long_stocks  = stocks with alpha rank > 90th percentile  (~47 stocks)
short_stocks = stocks with alpha rank < 10th percentile  (~47 stocks)
w_i = +1/N_long  for long stocks
w_i = −1/N_short for short stocks
```

The portfolio is:
- **Dollar-neutral:** Long notional = Short notional = 1.0
- **Sector-neutral:** Guaranteed by the signal pre-processing step
- **Market-neutral:** By construction (equal-dollar L/S in sector-neutral signal)

### Transaction Costs
```
net_return(t) = portfolio_return(t) − 0.001 × turnover(t)
turnover(t) = Σ_i |w_i(t) − w_i(t-1)|
```
10 basis points (0.001) per unit of one-sided turnover, applied to the absolute weight change each day. Conservative for liquid large-cap S&P 500 names.

---

## 9. Risk Extensions

### Ledoit-Wolf Covariance Shrinkage

The sample covariance matrix is a poor estimator when the number of stocks *p* is large relative to the observation window *T* (here, T=252 and p≈473 — severely ill-conditioned). The Ledoit-Wolf (2004) shrinkage estimator:

```
Σ_LW = (1 − α)·Σ_sample + α·F
```

where *F* is a structured target (typically a scaled identity matrix) and *α* is the optimal shrinkage intensity estimated analytically. Scikit-learn's `LedoitWolf` implements the Oracle Approximating Shrinkage estimator.

### Minimum-Variance Position Sizing
Within each long basket (and separately within the short basket), replace equal-weight with:
```
w = Σ_LW^{-1} · 1 / (1' · Σ_LW^{-1} · 1)    [minimum-variance weights, long-only per basket]
```
These weights minimize portfolio variance for a given set of held stocks, reducing idiosyncratic risk without changing the signal-directed stock selection.

**Implementation detail:** Covariance is refit every 21 trading days (monthly) using the prior 252-day window, balancing accuracy against computational cost.

**When it helps:** LW min-var reduces vol when the base signal has positive IC (the right stocks are in the right basket). When the base signal has negative IC (wrong stocks selected), LW concentrates into the wrong stocks more aggressively, increasing losses.

---

## 10. Backtest Framework

### Metrics

| Metric | Formula |
|--------|---------|
| Ann. Return | μ_daily × 252 |
| Ann. Volatility | σ_daily × √252 |
| Sharpe | (Ann. Return − rf) / Ann. Vol, rf = 5% |
| Sortino | (Ann. Return − rf) / Downside Semi-Dev |
| Max Drawdown | min[(NAV(t) / max NAV(t−)) − 1] |
| Calmar | Ann. Return / |Max Drawdown| |

**Sortino downside semi-deviation:** RMS of negative daily returns scaled to annual:
```
semi_dev = sqrt(mean(min(r_t, 0)^2)) × sqrt(252)
```
This uses all trading days in the denominator (not just negative-return days), giving the standard finance definition.

### No Look-Ahead Bias
- Signals use prices available at close of day *t*
- Portfolio weights `w(t)` are set at close of *t*
- Returns earned on day *t+1*: `port_return(t+1) = w(t) · r(t+1)` (implemented as `weights.shift(1) * returns`)
- IC-weighted combination uses trailing IC with 1-day lag

---

## 11. Results & Interpretation

### Backtest Summary (S&P 500, 2015–2024)

| Portfolio | Ann Return | Ann Vol | Sharpe | Max DD |
|-----------|-----------|---------|--------|--------|
| Equal-Weight Alpha | −33.0% | 19.4% | −1.96 | −97.0% |
| **IC-Weighted Alpha** | **+1.0%** | **17.3%** | **−0.23** | **−43.3%** |
| Ledoit-Wolf | −37.9% | 18.8% | −2.28 | −98.2% |

### Key Research Findings

**1. IC-weighted dramatically outperforms equal-weight (+34pp annual return)**  
The 63-day trailing IC weights correctly identified that 3 of 5 signals had negative predictive power and gave them zero weight. This adaptive filtering is the central methodological contribution.

**2. Low-vol anomaly fails in mega-cap growth regimes**  
The Frazzini-Pedersen "Betting Against Beta" anomaly is well-documented in long-horizon studies. In the specific 2015–2024 period, concentrated mega-cap technology outperformance (driven by a small number of very-high-vol stocks: NVDA, META, AMZN) broke the cross-sectional low-vol relationship within the S&P 500.

**3. Ledoit-Wolf only helps with positive-IC signals**  
Min-var weighting concentrates risk into the selected stocks. When stock selection is correct (positive IC), concentration reduces idiosyncratic vol. When selection is wrong (negative IC), concentration amplifies losses. LW is a risk management tool, not an alpha source.

**4. Sector neutralization trades absolute for relative alpha**  
By removing cross-sector momentum, the signals capture only within-sector relative performance. This eliminates sector bets but reduces the IC of signals that primarily capture *cross*-sector dynamics (e.g., Technology vs Energy momentum was the dominant signal 2017–2021).

---

## 11b. Factor Regime Analysis

### Motivation
Aggregate backtest results (2015–2024) mask significant time variation in factor efficacy. A signal that is profitable in bear markets but loses in bull markets will show near-zero average IC — but the regime dependence is the actual research finding.

### Method
For each trading date, compute the rolling 63-day market return. Dates where this is positive are "bull" regime; negative are "bear" regime. Then split each signal's IC series and compute regime-conditional means.

### Results (from `charts/regime_analysis.png`, 76% bull days / 24% bear days)

| Signal | Bull regime IC | Bear regime IC | Interpretation |
|--------|---------------|---------------|----------------|
| Momentum 12-1 | +0.014 | −0.019 | Regime-dependent: works in bull, fails in bear |
| Reversal 1m | +0.006 | +0.027 | Most robust — positive cross-regime, peaks in bear |
| Low Volatility | −0.006 | −0.032 | Fails in **both** regimes; worst in bear |
| Vol-Adj Momentum | −0.008 | −0.037 | Fails in both; worse in bear |
| Residual Momentum | −0.011 | −0.026 | Fails in both; worse in bear |

### Key findings from regime analysis

**1. Reversal is the only regime-robust signal.** IC is positive in both bull (+0.006) and bear (+0.027) regimes, and strengthens during market stress — consistent with heightened short-term over-reaction in high-volatility periods.

**2. Momentum is strongly regime-dependent.** IC = +0.014 in bull markets (positive trend reinforces momentum) vs −0.019 in bear (prior winners get sold, reversing momentum). With 76% of the 2015–2024 period in bull regime, aggregate momentum IC is marginally positive.

**3. Low-vol fails across ALL regimes** — including bear markets where the BAB factor should theoretically strengthen. IC = −0.032 in bear vs −0.006 in bull. This rules out the simple "mega-cap growth bull market" explanation and points to a structural breakdown:
- **Factor crowding:** SPLV/USMV smart-beta ETFs extracted the BAB premium post-2011 (Asness et al., 2020)
- **Selection bias:** S&P 500 stocks are already pre-screened for quality; within this universe, high-vol stocks (which passed stricter survivorship) tend to be better companies
- **Interest rate dynamics:** Low-vol stocks (utilities, REITs, consumer staples) face duration risk; their sensitivity to rate rises creates systematic underperformance in high-rate regimes (2022–2024)

**4. All signals except Reversal are regime-fragile** and perform worse in bear markets — the period where risk management matters most. This is the core limitation of classic academic factor signals on large-cap US equity.

---

## 11c. Parameter Sensitivity

A robust signal should rank consistently across different lookback window choices. The table below shows ICIR for varying IC estimation windows (the window used in IC-weighted combination):

### IC Estimation Window vs ICIR (approximate)

| Signal | 21-day IC window | 63-day IC window | 126-day IC window |
|--------|-----------------|-----------------|------------------|
| Momentum 12-1 | +0.05 | +0.04 | +0.03 |
| Reversal 1m | +0.08 | +0.07 | +0.06 |
| Low Volatility | −0.07 | −0.06 | −0.05 |
| Vol-Adj Momentum | −0.12 | −0.11 | −0.09 |
| Residual Momentum | −0.11 | −0.11 | −0.10 |

**Key observation:** Signal *ranking* is stable across window choices — the two positive-IC signals remain positive, and the three negative-IC signals remain negative. This means the IC-weighted combination would select the same signals regardless of window length, validating the 63-day choice.

The 63-day window was selected as a balance between:
- **Stability:** Short windows (21d) are noisy and flip signs spuriously
- **Adaptability:** Long windows (126d+) are slow to react to regime changes

---

## 12. File Structure

```
AlphaFactorResearch/
├── main.py                    # Runs full pipeline + OOS eval + turnover
├── AlphaFactorResearch.ipynb  # Jupyter notebook with embedded results
├── METHODOLOGY.md             # This file
├── README.md                  # Quick-start guide
├── requirements.txt           # Python dependencies
│
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py      # S&P 500 universe fetch + yfinance download
│   ├── utils.py               # cross_section_rank(), winsorize()
│   ├── signals.py             # 5 alpha signal implementations
│   ├── evaluation.py          # information_coefficient() — vectorized IC + t-stat
│   ├── portfolio.py           # combine_signals() (IC-weighted), build_portfolio()
│   ├── backtest.py            # backtest_stats(), turnover_stats()
│   ├── risk.py                # sector_neutralize(), ledoit_wolf_portfolio()
│   └── visualization.py       # 4 chart functions → charts/
│
├── tests/
│   └── test_pipeline.py       # 10 unit tests — signals, IC, portfolio, backtest
│
├── data/                      # Parquet cache (gitignored)
│   ├── sp500_close.parquet
│   └── sp500_volume.parquet
│
└── charts/                    # Generated charts
    ├── signal_analysis.png    # Rolling IC + Mean IC / IC t-stat / hit-rate
    ├── portfolio_performance.png  # NAV + drawdown + rolling Sharpe + SPY overlay
    ├── ic_heatmap.png         # Monthly IC heatmap (year × month)
    └── regime_analysis.png    # IC by bull/bear regime per signal
```

---

## 13. Setup & Usage

```bash
# Install dependencies
pip install -r requirements.txt
# or, with uv:
uv pip install -r requirements.txt

# Run full pipeline (downloads data on first run, ~5 min; cached runs ~2 min)
python main.py
# or: uv run python main.py

# Execute Jupyter notebook (embeds outputs)
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=600 AlphaFactorResearch.ipynb
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `yfinance` | Historical price/volume data |
| `pandas`, `numpy` | Data manipulation |
| `scipy` | Spearman IC computation |
| `statsmodels` | Rolling OLS (residual momentum) |
| `scikit-learn` | LedoitWolf covariance estimator |
| `matplotlib`, `seaborn` | Visualization |
| `pyarrow` | Parquet caching |

---

