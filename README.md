# Alpha Factor Research Pipeline

**Research question:** Can classic academic equity factors generate cross-sectional alpha on the S&P 500 in the post-QE era (2015–2024)?

**Universe:** S&P 500 (~473 stocks) · **Period:** 2015–2024 · **Strategy:** Sector-neutral, dollar-neutral long/short equity

---

## Key Findings

1. **Classic academic factors failed to generate positive absolute alpha in this regime.**  
   Momentum (Jegadeesh-Titman), reversal (Lehmann), and low-vol (Frazzini-Pedersen) all had negative or negligible IC. Regime analysis shows this is attributable to mega-cap tech concentration and factor crowding — not a pipeline error.

2. **IC-weighted dynamic combination reduced max drawdown by 54 percentage points** (−43% vs −97%) vs equal-weight by adaptively zeroing underperforming signals using trailing 63-day rolling IC with a 1-day lag.

3. **Look-ahead bias audit:** The original IC-weighting implementation used full-sample `ic.mean()` — a forward-looking quantity. Fixed to `ic.shift(1).rolling(63).mean()` (trailing, no look-ahead). This is the most common silent backtest error in IC-weighted systems.

4. **Low-vol anomaly is structurally broken in this universe:** IC = −0.006 in bull regimes AND −0.032 in bear regimes — fails across all market conditions. Consistent with Asness et al. (2020): factor crowding via smart-beta ETFs (SPLV, USMV) eliminated the BAB premium post-2015.

---

## Results (S&P 500, 2015–2024)

| Portfolio | Ann Return | Ann Vol | Sharpe | Sortino | Max DD |
|-----------|-----------|---------|--------|---------|--------|
| Equal-Weight Alpha | −33.0% | 19.4% | −1.96 | −1.21 | −97.0% |
| **IC-Weighted Alpha** | **+1.0%** | **17.3%** | **−0.23** | **−0.14** | **−43.3%** |
| Ledoit-Wolf | −37.9% | 18.8% | −2.28 | −1.42 | −98.2% |

> All strategies are **market-neutral by construction** (zero beta). SPY returned ~13% annually during this period — the comparison is meaningless for L/S equity. The relevant metric is the IC-Weighted vs Equal-Weight spread (+34pp annual return improvement).

---

## Signal IC Summary

| Signal | Mean IC | IC t-stat | IC > 0 | Verdict |
|--------|---------|-----------|--------|---------|
| Momentum 12-1 | +0.007 | +1.74 | 52.6% | Marginal positive, not significant |
| Reversal 1m | +0.010 | +3.71 | 51.3% | Statistically significant |
| Low Volatility | −0.012 | −3.10 | 46.4% | Significant — wrong sign |
| Vol-Adj Momentum | −0.015 | −5.25 | 47.9% | Significant — wrong sign |
| Residual Momentum | −0.014 | −4.99 | 48.1% | Significant — wrong sign |

IC t-stat = ICIR × √N. |t| > 2.0 is statistically significant at 5% level. Only Reversal clears the bar. Three signals have statistically significant *negative* IC — not noise, but structural regime effects.

---

## Pipeline Components

| Component | Implementation |
|-----------|----------------|
| **5 alpha signals** | Momentum 12-1, Reversal 1m, Low-Vol, Vol-Adj Momentum, Residual Momentum |
| **Sector neutralization** | Barra-style within-GICS-sector demeaning (11 sectors) |
| **Signal evaluation** | Spearman rank IC, IC t-stat, rolling ICIR, monthly heatmap |
| **IC-weighted combination** | Trailing 63-day rolling IC weights, 1-day lag (no look-ahead) |
| **Portfolio construction** | Long/short decile, dollar-neutral, 10 bps transaction cost |
| **Ledoit-Wolf shrinkage** | Minimum-variance weights via shrunk covariance (monthly refit) |
| **OOS validation** | In-sample 2015–2019, out-of-sample 2020–2024 |
| **Regime analysis** | IC split by bull/bear regime (rolling 63-day market return) |

---

## Generated Charts (`charts/`)

| File | Content |
|------|---------|
| `signal_analysis.png` | Rolling IC time series + Mean IC / IC t-stat / hit-rate bar charts |
| `portfolio_performance.png` | Log-scale NAV curves + drawdowns + rolling 252-day Sharpe (+ SPY overlay) |
| `ic_heatmap.png` | Monthly mean IC by signal (year × month heatmap) |
| `regime_analysis.png` | IC by market regime — bull vs bear comparison per signal |

---

## Project Structure

```
src/
  data_ingestion.py   Wikipedia S&P 500 scraper + yfinance download + parquet cache
  utils.py            cross_section_rank(), winsorize()
  signals.py          5 vectorized alpha signals with academic citations
  evaluation.py       information_coefficient() — vectorized Spearman IC + t-stat
  portfolio.py        combine_signals() (IC-weighted), build_portfolio()
  backtest.py         backtest_stats(), turnover_stats()
  risk.py             sector_neutralize(), ledoit_wolf_portfolio()
  visualization.py    4 chart generators
tests/
  test_pipeline.py    10 unit tests covering signals, IC, portfolio, backtest
main.py               Orchestrates full pipeline + OOS evaluation
AlphaFactorResearch.ipynb   Executed notebook with embedded outputs
METHODOLOGY.md        Full technical documentation with regime analysis
```

---

## Quick Start

```bash
uv pip install -r requirements.txt
uv run python main.py          # ~5 min first run (downloads data); ~2 min cached

# Run tests
uv run python -m pytest tests/ -v
```

---

## Dependencies

```
yfinance  pandas  numpy  scipy  statsmodels  scikit-learn
matplotlib  seaborn  pyarrow  requests  pytest
```

For full technical documentation including look-ahead bias analysis, regime decomposition, and parameter sensitivity, see **[METHODOLOGY.md](METHODOLOGY.md)**.
