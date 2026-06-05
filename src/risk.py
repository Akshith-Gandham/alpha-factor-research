import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from src.utils import cross_section_rank

REFIT_FREQ_DAYS = 21   # monthly covariance refit
COV_WINDOW      = 252  # 1-year rolling window for LW estimation
LONG_THRESHOLD  = 0.9
SHORT_THRESHOLD = 0.1
TRANSACTION_COST = 0.001


def sector_neutralize(signal, sector_map):
    sector_series = pd.Series(sector_map)
    neutralized   = signal.copy().astype(float)

    for sector in sector_series.unique():
        stocks = sector_series[sector_series == sector].index.tolist()
        stocks_present = [s for s in stocks if s in signal.columns]
        if len(stocks_present) < 2:
            continue
        sector_mean = signal[stocks_present].mean(axis=1)
        neutralized[stocks_present] = signal[stocks_present].subtract(sector_mean, axis=0)

    return cross_section_rank(neutralized)


def _min_var_weights(cov_sub: np.ndarray) -> np.ndarray:
    n    = len(cov_sub)
    ones = np.ones(n)
    try:
        inv_cov = np.linalg.pinv(cov_sub)
        raw = inv_cov @ ones
        raw = np.maximum(raw, 0.0)   # long-only within the long/short basket
        total = raw.sum()
        return raw / total if total > 0 else ones / n
    except np.linalg.LinAlgError:
        return ones / n


def ledoit_wolf_portfolio(alpha, returns, transaction_cost=TRANSACTION_COST,
                          window=COV_WINDOW, refit_freq=REFIT_FREQ_DAYS,
                          top_pct=LONG_THRESHOLD, bottom_pct=SHORT_THRESHOLD):
    weights = pd.DataFrame(0.0, index=alpha.index, columns=alpha.columns)
    cov_df  = None
    cols    = None

    for i, date in enumerate(alpha.index):
        if i < window:
            continue

        # Refit LW covariance every refit_freq trading days
        if cov_df is None or (i - window) % refit_freq == 0:
            hist = returns.iloc[i - window:i].dropna(axis=1, how="any")
            cols = hist.columns.intersection(alpha.columns)
            if len(cols) < 4:
                cov_df = None
                continue
            lw     = LedoitWolf().fit(hist[cols].values)
            cov_df = pd.DataFrame(lw.covariance_, index=cols, columns=cols)

        if cov_df is None:
            continue

        alpha_row = alpha.loc[date, cols].dropna()
        ranked    = alpha_row.rank(pct=True)
        longs     = [t for t in ranked.index[ranked > top_pct]   if t in cov_df.index]
        shorts    = [t for t in ranked.index[ranked < bottom_pct] if t in cov_df.index]

        if longs:
            w = _min_var_weights(cov_df.loc[longs, longs].values)
            weights.loc[date, longs] = w

        if shorts:
            w = _min_var_weights(cov_df.loc[shorts, shorts].values)
            weights.loc[date, shorts] = -w

    port_ret = (weights.shift(1) * returns).sum(axis=1)
    turnover = (weights - weights.shift(1)).abs().sum(axis=1)
    return port_ret - transaction_cost * turnover
