import numpy as np
import pandas as pd

from src.utils import cross_section_rank, winsorize

MOMENTUM_WINDOW  = 252  # 12-month lookback (trading days)
SHORT_REV_WINDOW = 21   # 1-month short-term reversal / VWAP window
VOL_WINDOW       = 63   # 3-month volatility estimation
RESIDUAL_WINDOW  = 252  # rolling OLS beta estimation window
RESIDUAL_HOLD    = 21   # cumulative residual holding period


def momentum_12_1(close):
    ret_12m = close.pct_change(MOMENTUM_WINDOW)
    ret_1m  = close.pct_change(SHORT_REV_WINDOW)
    return cross_section_rank(winsorize(ret_12m - ret_1m))


def reversal_1m(close):
    return cross_section_rank(winsorize(-close.pct_change(SHORT_REV_WINDOW)))


def low_volatility(returns, window=VOL_WINDOW):
    return cross_section_rank(winsorize(-returns.rolling(window).std()))


def volume_weighted_momentum(close, volume, window=SHORT_REV_WINDOW):
    vwap   = (close * volume).rolling(window).sum() / volume.rolling(window).sum()
    signal = close / vwap - 1
    return cross_section_rank(winsorize(signal))


def residual_momentum(returns, market_returns, window=RESIDUAL_WINDOW):
    mkt = market_returns.reindex(returns.index)

    # Rolling statistics
    r_bar  = returns.rolling(window).mean()
    m_bar  = mkt.rolling(window).mean()
    rm_bar = returns.multiply(mkt, axis=0).rolling(window).mean()
    m2_bar = mkt.pow(2).rolling(window).mean()

    # Rolling OLS beta (1-day lag for out-of-sample residual)
    roll_cov = rm_bar.subtract(r_bar.multiply(m_bar, axis=0))
    roll_var = m2_bar.subtract(m_bar.pow(2)).clip(lower=1e-10)
    beta     = roll_cov.divide(roll_var, axis=0).shift(1)
    alpha    = r_bar.shift(1).subtract(beta.multiply(m_bar.shift(1), axis=0))

    predicted = beta.multiply(mkt, axis=0).add(alpha, axis=0)
    residuals = returns - predicted

    return cross_section_rank(winsorize(residuals.rolling(RESIDUAL_HOLD).sum()))
