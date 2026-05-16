"""
Feature Engineering for Market Regime Detection
================================================
Builds the multi-dimensional feature vector used to train the Gaussian HMM.

Feature space evolution:
  2D baseline : log_return, volatility_20d
  5D extended : + hurst_index, vol_surprise, vol_regime_change_prob

The 5D version integrates fractional Brownian motion metrics, enabling the HMM
to distinguish not just the *direction* and *magnitude* of risk but also its
*texture* — whether volatility is rough (anti-persistent) or smooth (persistent).

References:
    Hamilton, J.D. (1989). A new approach to the economic analysis of
        nonstationary time series and the business cycle. Econometrica, 57(2).
    Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). Volatility is rough.
        Quantitative Finance, 18(6), 933-949.
"""

import numpy as np
import pandas as pd


def _hurst_dfa(returns: np.ndarray,
               min_scale: int = 4,
               max_scale: int = 25,
               n_scales: int = 12) -> float:
    """Detrended Fluctuation Analysis Hurst estimator (Peng et al., 1994)."""
    n = len(returns)
    effective_max = min(max_scale, n // 4)
    if n < min_scale * 2 or effective_max < min_scale:
        return -1.0

    y = np.cumsum(returns - np.mean(returns))
    scales = np.unique(
        np.logspace(np.log10(min_scale), np.log10(effective_max), n_scales, dtype=int)
    )

    fluct, valid_scales = [], []
    for s in scales:
        n_seg = n // s
        if n_seg < 2:
            continue
        variances = []
        for k in range(n_seg):
            seg = y[k * s : (k + 1) * s]
            t = np.arange(s, dtype=float)
            try:
                coeffs = np.polyfit(t, seg, 1)
                variances.append(np.var(seg - np.polyval(coeffs, t)))
            except np.linalg.LinAlgError:
                continue
        if variances:
            fluct.append(np.sqrt(np.mean(variances)))
            valid_scales.append(s)

    if len(fluct) < 4:
        return -1.0

    log_s = np.log10(np.array(valid_scales, dtype=float))
    log_f = np.log10(np.array(fluct) + 1e-12)
    try:
        H, _ = np.polyfit(log_s, log_f, 1)
    except Exception:
        return -1.0
    return float(np.clip(H, 0.05, 0.95))


def _autocorr_hurst_proxy(returns: np.ndarray) -> float:
    """Lag-1 autocorrelation proxy when DFA has insufficient data."""
    if len(returns) < 20:
        return 0.5
    ac1 = float(pd.Series(returns).autocorr(lag=1))
    if np.isnan(ac1):
        return 0.5
    return float(np.clip(0.5 + ac1 * 0.5, 0.35, 0.65))


def build_feature_matrix(
    prices: pd.Series,
    window: int = 60,
    window_short: int = 20,
    include_rough_vol: bool = True,
) -> pd.DataFrame:
    """
    Construct the HMM feature matrix from a price series.

    Parameters
    ----------
    prices : pd.Series
        Daily closing prices (DatetimeIndex).
    window : int
        Rolling window for Hurst / long-vol estimation (default 60 ~ 1 quarter).
    window_short : int
        Short window for realized vol (default 20 ~ 1 month).
    include_rough_vol : bool
        If True, compute the 5D feature set (adds Hurst, surprise, change_prob).
        If False, return the 2D baseline (log_return, vol_20d only).

    Returns
    -------
    pd.DataFrame with columns:
        log_return, vol_20d  [always]
        hurst_index, vol_surprise, vol_regime_change_p  [if include_rough_vol]
    """
    df = pd.DataFrame(index=prices.index)
    df["log_return"] = np.log(prices / prices.shift(1))
    df["vol_20d"] = df["log_return"].rolling(window_short).std() * np.sqrt(252)
    df = df.dropna()

    if not include_rough_vol:
        return df

    returns_arr = df["log_return"].values
    n = len(returns_arr)

    H_arr       = np.full(n, 0.5)
    surp_arr    = np.zeros(n)
    change_arr  = np.full(n, 0.5)

    for i in range(window, n):
        win = returns_arr[i - window : i]
        H = _hurst_dfa(win)

        # Fallback to autocorrelation proxy if DFA failed
        if H < 0:
            H = _autocorr_hurst_proxy(win)
        H_arr[i] = H

        # Vol surprise: fractional scaling law
        r_short = returns_arr[max(0, i - window_short) : i]
        sigma_real  = np.std(r_short)   * np.sqrt(252)
        sigma_long  = np.std(win)       * np.sqrt(252)
        frac_scale  = (window_short / window) ** (H - 0.5)
        sigma_fcast = sigma_long * frac_scale
        if sigma_fcast > 1e-8:
            surp = (sigma_real - sigma_fcast) / sigma_fcast
            surp_arr[i] = float(np.clip(surp, -2.0, 5.0))

        # Regime change probability
        vols = [np.std(returns_arr[max(0, i-w):i]) for w in [10, 15, 20, 30] if i >= w]
        if len(vols) >= 2:
            v = np.array(vols)
            cv  = np.std(v) / (np.mean(v) + 1e-10)
            p   = (0.40 * min(cv / 0.5, 1.0)
                   + 0.35 * max(0.0, 2.0 * (0.5 - H))
                   + 0.25 * min(abs(surp_arr[i]) / 2.0, 1.0))
            change_arr[i] = float(np.clip(p, 0.0, 1.0))

    # Fill warm-up period with median
    for arr in [H_arr, surp_arr, change_arr]:
        arr[:window] = np.nanmedian(arr[window:]) if n > window else 0.5

    df["hurst_index"]      = H_arr
    df["vol_surprise"]     = surp_arr
    df["vol_regime_change_p"] = change_arr

    return df
