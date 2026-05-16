# Market Regime Detection via Gaussian HMM

**Hidden Markov Models for detecting latent market regimes, extended with rough-volatility features.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

Financial markets alternate between latent *regimes* — persistent states that govern the statistical
properties of returns and volatility but cannot be directly observed. This repository implements a
**Gaussian Hidden Markov Model** for market regime detection, with two feature configurations:

| Model | Features | Regimes |
|-------|----------|---------|
| **2D Baseline** | log_return, vol_20d | Bull, Bear, Euphoria, Transition |
| **5D Extended** | + Hurst H, vol_surprise, P(change) | + Pre-Crisis, Recovery |

The 5D model integrates rough-volatility metrics from the fractional Brownian motion framework
(Gatheral et al., 2018), enabling detection of *texture* differences that the 2D model cannot see.

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| [`01_gaussian_hmm_implementation.ipynb`](notebooks/01_gaussian_hmm_implementation.ipynb) | HMM fundamentals, transition matrix, emission distributions, ANOVA |
| [`02_historical_regime_analysis.ipynb`](notebooks/02_historical_regime_analysis.ipynb) | 2010–2024 timeline with 15 macro events, backtest, cross-asset |
| [`03_5d_rough_vol_extension.ipynb`](notebooks/03_5d_rough_vol_extension.ipynb) | 2D vs 5D comparison, Pre-Crisis detection, BIC, forward returns |

---

## Mathematical Framework

### Gaussian HMM

A Gaussian HMM defines:
- **Hidden chain**: $S_t \in \{1, \ldots, K\}$ with initial distribution $\pi$ and transition matrix $A$.
- **Emissions**: $x_t | S_t = k \sim \mathcal{N}(\mu_k, \Sigma_k)$ — each state emits observations from a multivariate Gaussian.

The three canonical inference problems:

| Problem | Algorithm | Complexity |
|---------|-----------|------------|
| Parameter estimation | EM / Baum-Welch | $O(K^2 T)$ per iteration |
| State sequence (MAP) | Viterbi | $O(K^2 T)$ |
| Smoothed posteriors | Forward-Backward | $O(K^2 T)$ |

### 5D Feature Vector

$$x_t = \begin{pmatrix} r_t \\ \sigma_{20d,t} \\ H_t \\ \text{Surprise}_t \\ P(\text{change})_t \end{pmatrix}$$

where:
- $r_t = \log(S_t / S_{t-1})$ — daily log-return
- $\sigma_{20d}$ — 20-day rolling realised volatility (annualised)
- $H_t$ — Hurst index via DFA (Peng et al., 1994) on 60-day rolling window
- $\text{Surprise}_t = (\sigma_{\text{real}} - \sigma_{\text{fBm forecast}}) / \sigma_{\text{fBm forecast}}$
- $P(\text{change})$ — composite instability probability

### Hungarian Regime Assignment

To avoid greedy label assignment (which can misidentify regimes in bull-dominated samples),
each HMM state $k$ receives a semantic label via **linear_sum_assignment** (scipy),
minimising the total label-cost matrix:

$$\text{Cost}_{k,\ell} = 1 - \text{score}(k, \ell)$$

where scores are computed from z-scores of each state's feature means against the global distribution.

### Extended Overlay (Pre-Crisis / Recovery)

Post-processing adds two deterministic states:

**Pre-Crisis**: $H_t < 0.35$ AND $\text{Surprise}_t > \mu_s + 3\sigma_s$ AND label $\in$ {Bear, Transition}

**Recovery**: $\geq 3$ of past 5 periods were Bear/Pre-Crisis AND $r_t > 0$ AND $\text{Surprise}_t < \mu_s$

---

## Quick Start

```bash
git clone https://github.com/yourusername/market-regime-hmm.git
cd market-regime-hmm
pip install -r requirements.txt
jupyter notebook notebooks/01_gaussian_hmm_implementation.ipynb
```

### Minimal Example

```python
import yfinance as yf
from src.regime_hmm import MarketRegimeHMM

prices = yf.download('SPY', start='2010-01-01', end='2024-12-31', progress=False)['Close'].squeeze()

# 5D model (includes rough-vol features)
model = MarketRegimeHMM(n_regimes=4, include_rough_vol=True)
result = model.fit_predict(prices)

print(result['regime_label'].value_counts())
print(result[['regime_label', 'confidence']].tail(5))
```

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| `training_window=504` (2 years) | Prevents covariance collapse in bull-dominated samples |
| `n_iter=200` (not 2000) | Excessive iterations cause Gaussian degeneracy |
| `min_covar=1e-3` | Floor prevents posteriors approaching 100% |
| Scaler fit on training window only | Eliminates lookahead bias in normalisation |
| Confidence cap at 0.97 | Posterior = 100% indicates overfitting, not certainty |

---

## Project Structure

```
market-regime-hmm/
├── src/regime_hmm/
│   ├── features.py      # Feature engineering (2D and 5D)
│   ├── detector.py      # MarketRegimeHMM class (HMM + labelling)
│   └── __init__.py
├── notebooks/
│   ├── 01_gaussian_hmm_implementation.ipynb
│   ├── 02_historical_regime_analysis.ipynb
│   └── 03_5d_rough_vol_extension.ipynb
├── data/                # Generated figures
├── requirements.txt
└── README.md
```

---

## References

- Hamilton, J.D. (1989). **A new approach to the economic analysis of nonstationary time series and the business cycle.** *Econometrica*, 57(2), 357–384.
- Guidolin, M., & Timmermann, A. (2007). **Asset allocation under multivariate regime switching.** *Journal of Economic Dynamics and Control*, 31(11).
- Rabiner, L.R. (1989). **A tutorial on hidden Markov models and selected applications in speech recognition.** *Proc. IEEE*, 77(2), 257–286.
- Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). **Volatility is rough.** *Quantitative Finance*, 18(6), 933–949.
- Peng, C.-K. et al. (1994). **Mosaic organization of DNA nucleotides.** *Physical Review E*, 49(2), 1685.

---

## License

MIT — see [LICENSE](LICENSE) for details.
