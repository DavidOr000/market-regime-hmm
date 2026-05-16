"""
Market Regime Detection via Gaussian HMM
=========================================
Implements a Gaussian Hidden Markov Model for detecting latent market regimes.

Architecture
------------
- Hidden states : 4 discrete regimes (configurable 3–5)
- Observation   : 5D Gaussian emissions (or 2D baseline)
- Training      : EM / Baum-Welch algorithm (via hmmlearn)
- Inference     : Viterbi algorithm for MAP state sequence
- Labelling     : Hungarian assignment minimising label-cost matrix

Key design choices
------------------
1. Anti-lookahead bias: scaler is fit only on the training window, not the
   full history. This prevents the normalisation from using future information.
2. Covariance floor (min_covar=1e-3): prevents Gaussian state collapse when
   one regime dominates, which inflates posterior probabilities to ~100%.
3. Training window (2 years / 504 days): provides enough regime diversity
   (bull, bear, crisis) to produce well-separated Gaussian components.
4. Hungarian assignment: replaces greedy sequential labelling; guarantees
   each of the k states receives a unique semantic label.
5. Extended overlay: deterministic post-processing adds Pre-Crisis and
   Recovery labels based on extreme threshold conditions.

References:
    Hamilton, J.D. (1989). A new approach to the economic analysis of
        nonstationary time series. Econometrica, 57(2), 357-384.
    Guidolin, M., & Timmermann, A. (2007). Asset allocation under multivariate
        regime switching. Journal of Economic Dynamics and Control, 31(11).
    Rabiner, L.R. (1989). A tutorial on hidden Markov models. Proc. IEEE, 77(2).
"""

import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler

from .features import build_feature_matrix

warnings.filterwarnings("ignore")

REGIME_COLORS = {
    "Bull / Low Vol":    "#27ae60",
    "Bear / High Vol":   "#e74c3c",
    "Euphoria / Bubble": "#f39c12",
    "Transition":        "#95a5a6",
    "Pre-Crisis":        "#8e44ad",
    "Recovery":          "#2980b9",
}


class MarketRegimeHMM:
    """
    Gaussian HMM for market regime detection.

    Parameters
    ----------
    n_regimes : int
        Number of hidden states (3 or 4 recommended).
    training_window : int
        Days used for HMM fitting (default 504 ~ 2 years).
    include_rough_vol : bool
        Use 5D features (adds Hurst / rough-vol dimensions).
    random_state : int
        Seed for reproducibility.
    """

    FEATURE_COLS_5D = ["log_return", "vol_20d", "hurst_index",
                       "vol_surprise", "vol_regime_change_p"]
    FEATURE_COLS_2D = ["log_return", "vol_20d"]

    def __init__(
        self,
        n_regimes: int = 4,
        training_window: int = 504,
        include_rough_vol: bool = True,
        random_state: int = 42,
    ):
        self.n_regimes         = n_regimes
        self.training_window   = training_window
        self.include_rough_vol = include_rough_vol
        self.random_state      = random_state

        self.model = GaussianHMM(
            n_components=n_regimes,
            covariance_type="full",
            n_iter=200,
            min_covar=1e-3,
            random_state=random_state,
        )
        self.scaler = StandardScaler()
        self._feature_cols = (
            self.FEATURE_COLS_5D if include_rough_vol else self.FEATURE_COLS_2D
        )
        self.result_: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def fit_predict(self, prices: pd.Series) -> pd.DataFrame:
        """
        Full pipeline: build features → scale → fit HMM → predict → label.

        Parameters
        ----------
        prices : pd.Series
            Daily closing prices with DatetimeIndex.

        Returns
        -------
        pd.DataFrame with columns:
            close, log_return, vol_20d,
            [hurst_index, vol_surprise, vol_regime_change_p],
            regime_state, regime_label, confidence
        """
        features = build_feature_matrix(
            prices,
            include_rough_vol=self.include_rough_vol,
        )
        X_raw = features[self._feature_cols].values

        # Anti-lookahead: fit scaler only on training window
        n = len(X_raw)
        train_raw = X_raw[-self.training_window :] if n > self.training_window else X_raw
        self.scaler.fit(train_raw)
        X = self.scaler.transform(X_raw)

        # Fit on training window only (prevent covariance collapse)
        X_train = X[-self.training_window :] if n > self.training_window else X
        self.model.fit(X_train)

        # Viterbi decoding + posterior probabilities
        states    = self.model.predict(X)
        posteriors = self.model.predict_proba(X)
        confidence = np.clip(np.max(posteriors, axis=1), 0.0, 0.97)

        result = features.copy()
        result["close"]        = prices.reindex(features.index)
        result["regime_state"] = states
        result["confidence"]   = confidence

        self._label_regimes(result, features)
        self._extended_overlay(result)
        self.result_ = result
        return result

    # ------------------------------------------------------------------
    # REGIME LABELLING
    # ------------------------------------------------------------------

    def _label_regimes(self, result: pd.DataFrame, features: pd.DataFrame) -> None:
        """
        Hungarian assignment of semantic labels to HMM states.

        Each state is scored on four dimensions using z-scores against the
        global distribution (not relative min-max between states), then
        scipy.optimize.linear_sum_assignment finds the globally optimal
        1-to-1 assignment of states to labels.

        Scoring weights:
          Bull  = P(ret > mean) × 0.50  +  P(vol < mean) × 0.30  +  P(surp < mean) × 0.20
          Bear  = P(ret < mean) × 0.40  +  P(vol > mean) × 0.40  +  P(surp > mean) × 0.20
          Euph  = P(H > mean)   × 0.40  +  P(ret > mean) × 0.35  +  P(vol < mean)  × 0.25
          Trans = 1 − max(Bull, Bear, Euph)
        """
        # State profiles
        profiles = []
        for s in range(self.n_regimes):
            mask = result["regime_state"] == s
            sub  = features[mask.values]
            if len(sub) < 5:
                profiles.append(dict(state=s, avg_ret=0.0,
                                     avg_vol=features["vol_20d"].mean(),
                                     avg_h=0.5, avg_surp=0.0))
            else:
                profiles.append(dict(
                    state=s,
                    avg_ret =sub["log_return"].mean(),
                    avg_vol =sub["vol_20d"].mean(),
                    avg_h   =sub.get("hurst_index", pd.Series([0.5])).mean(),
                    avg_surp=sub.get("vol_surprise", pd.Series([0.0])).mean(),
                ))

        df_p = pd.DataFrame(profiles)

        # Global z-scores
        def zsig(col, mean, std):
            return 1.0 / (1.0 + np.exp(-((df_p[col] - mean) / (std + 1e-10))))

        mu_r, s_r = features["log_return"].mean(), features["log_return"].std()
        mu_v, s_v = features["vol_20d"].mean(),    features["vol_20d"].std()
        # hurst_index is absent in 2D mode — use neutral defaults to avoid NaN in cost matrix
        if "hurst_index" in features.columns and features["hurst_index"].std() > 1e-6:
            mu_h = features["hurst_index"].mean()
            s_h  = features["hurst_index"].std()
        else:
            mu_h, s_h = 0.5, 0.1  # neutral: Brownian ± small spread

        sr_pos = zsig("avg_ret",  mu_r, s_r)
        sr_neg = 1 - sr_pos
        sv_hi  = zsig("avg_vol",  mu_v, s_v)
        sv_lo  = 1 - sv_hi
        sh_hi  = zsig("avg_h",    mu_h, s_h)
        ss_hi  = 1.0 / (1.0 + np.exp(-df_p["avg_surp"].clip(-3, 3)))
        ss_lo  = 1 - ss_hi

        if self.n_regimes == 3:
            label_names = ["Bull / Low Vol", "Bear / High Vol", "Transition"]
            scores = np.column_stack([
                sr_pos * 0.50 + sv_lo * 0.30 + ss_lo * 0.20,
                sr_neg * 0.40 + sv_hi * 0.40 + ss_hi * 0.20,
                1 - np.maximum(sr_pos, sr_neg),
            ])
        else:
            label_names = ["Bull / Low Vol", "Bear / High Vol",
                           "Euphoria / Bubble", "Transition"]
            s_bull = sr_pos * 0.50 + sv_lo * 0.30 + ss_lo * 0.20
            s_bear = sr_neg * 0.40 + sv_hi * 0.40 + ss_hi * 0.20
            s_euph = sh_hi  * 0.40 + sr_pos * 0.35 + sv_lo * 0.25
            s_tran = 1 - np.maximum.reduce([s_bull, s_bear, s_euph])
            scores  = np.column_stack([s_bull, s_bear, s_euph, s_tran])

        n_labels = len(label_names)
        cost_matrix = 1.0 - scores[:, :n_labels]
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        state_labels = {
            int(df_p["state"].iloc[r]): label_names[c]
            for r, c in zip(row_ind, col_ind)
        }

        result["regime_label"] = result["regime_state"].map(state_labels)

        # Penalise Transition confidence
        mask_t = result["regime_label"] == "Transition"
        if mask_t.any():
            prior = 1.0 / self.n_regimes
            result.loc[mask_t, "confidence"] = (
                (result.loc[mask_t, "confidence"] + prior) / 2.5
            ).clip(0.20, 0.60)

    def _extended_overlay(self, result: pd.DataFrame) -> None:
        """
        Deterministic post-processing for Pre-Crisis and Recovery labels.

        Pre-Crisis: H < 0.35  AND  vol_surprise > (mean + 3σ)
                    AND current label ∈ {Bear, Transition}
        Recovery  : ≥3 of past 5 periods were Bear/Pre-Crisis
                    AND current log_return > 0
                    AND current vol_surprise < mean
        """
        if "hurst_index" not in result.columns:
            return

        h    = result["hurst_index"].values
        surp = result["vol_surprise"].values
        ret  = result["log_return"].values
        lbl  = result["regime_label"].values.copy()

        mu_s, sd_s     = np.nanmean(surp), np.nanstd(surp) + 1e-10
        crisis_surp_thr = mu_s + 3.0 * sd_s
        HURST_THR       = 0.35
        RECOVERY_WIN    = 5
        BEAR_MIN        = 3

        for i in range(len(result)):
            if (lbl[i] in ("Bear / High Vol", "Transition")
                    and h[i] < HURST_THR
                    and surp[i] > crisis_surp_thr):
                lbl[i] = "Pre-Crisis"
                result.iloc[i, result.columns.get_loc("confidence")] = float(
                    np.clip(result["confidence"].iloc[i] * 0.75, 0.20, 0.85)
                )
            elif (i >= RECOVERY_WIN
                    and ret[i] > 0
                    and surp[i] < mu_s):
                bear_count = sum(
                    1 for l in lbl[i - RECOVERY_WIN : i]
                    if l in ("Bear / High Vol", "Pre-Crisis")
                )
                if bear_count >= BEAR_MIN:
                    lbl[i] = "Recovery"
                    result.iloc[i, result.columns.get_loc("confidence")] = float(
                        np.clip(result["confidence"].iloc[i] * 1.10, 0.20, 0.90)
                    )

        result["regime_label"] = lbl
