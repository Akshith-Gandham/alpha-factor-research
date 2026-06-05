import numpy as np
import pandas as pd

from src.utils import cross_section_rank

LONG_THRESHOLD  = 0.9    # top decile — long basket
SHORT_THRESHOLD = 0.1    # bottom decile — short basket
TRANSACTION_COST = 0.001  # 10 basis points per unit of turnover
IC_WINDOW       = 63     # trailing days for rolling IC weights
IC_MIN_PERIODS  = 10     # minimum observations before IC weight is used


def _nanmean_signals(signal_dict, scalar_weights=None):
    keys   = list(signal_dict.keys())
    arrays = np.array([signal_dict[k].values for k in keys], dtype=float)
    if scalar_weights is not None:
        w = np.array([scalar_weights[k] for k in keys], dtype=float)
        w = w / w.sum()
        arrays = arrays * w[:, None, None]
        return pd.DataFrame(
            np.nansum(arrays, axis=0),
            index=list(signal_dict.values())[0].index,
            columns=list(signal_dict.values())[0].columns,
        )
    return pd.DataFrame(
        np.nanmean(arrays, axis=0),
        index=list(signal_dict.values())[0].index,
        columns=list(signal_dict.values())[0].columns,
    )


def combine_signals(signal_dict, ic_dict=None, method="equal_weight"):
    signal_index = list(signal_dict.values())[0].index
    signal_cols  = list(signal_dict.values())[0].columns

    if method == "ic_weighted" and ic_dict is not None:
        # Trailing IC_WINDOW-day IC, shifted 1 day — no look-ahead bias.
        keys = list(signal_dict.keys())
        ic_w = {}
        for k, ic in ic_dict.items():
            if len(ic) == 0:
                ic_w[k] = pd.Series(0.0, index=signal_index)
            else:
                ic_w[k] = (ic.reindex(signal_index)
                             .shift(1)
                             .rolling(IC_WINDOW, min_periods=IC_MIN_PERIODS)
                             .mean()
                             .clip(lower=0)
                             .fillna(0.0))

        w_arr = np.stack([ic_w[k].values for k in keys], axis=0)   # (n_sig, n_dates)
        w_sum = w_arr.sum(axis=0)
        has_w = w_sum > 0
        w_arr[:, has_w] /= w_sum[has_w]

        s_arr    = np.stack([signal_dict[k].values for k in keys], axis=0)
        weighted = w_arr[:, :, np.newaxis] * s_arr
        combined = np.nansum(weighted, axis=0)
        if (~has_w).any():
            combined[~has_w] = np.nanmean(s_arr[:, ~has_w, :], axis=0)

        return cross_section_rank(
            pd.DataFrame(combined, index=signal_index, columns=signal_cols)
        )

    return cross_section_rank(_nanmean_signals(signal_dict))


def build_portfolio(alpha, returns, transaction_cost=TRANSACTION_COST,
                    top_pct=LONG_THRESHOLD, bottom_pct=SHORT_THRESHOLD):
    ranked = alpha.rank(axis=1, pct=True)

    long_mask  = (ranked > top_pct).astype(float)
    short_mask = (ranked < bottom_pct).astype(float)

    n_long  = long_mask.sum(axis=1).replace(0, np.nan)
    n_short = short_mask.sum(axis=1).replace(0, np.nan)

    long_w  =  long_mask.divide(n_long,  axis=0).fillna(0.0)
    short_w = -short_mask.divide(n_short, axis=0).fillna(0.0)
    weights  = long_w + short_w

    port_ret = (weights.shift(1) * returns).sum(axis=1)
    turnover = (weights - weights.shift(1)).abs().sum(axis=1)
    return port_ret - transaction_cost * turnover
