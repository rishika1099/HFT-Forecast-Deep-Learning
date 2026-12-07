# Data and features

[Back to the overview](../README.md)

## Data

| | |
|---|---|
| Source | WRDS TAQ: consolidated NBBO quotes and trades (`taqm_2024`), licensed, so the raw data and predictions live in the team GCS bucket, not in git |
| Universe | 40 large US stocks shared by all three groups (`common_run_2024/nbbo_pull/symbols_shared40.txt`); the 1 min trade signing study uses 50 |
| Period | calendar 2024; common test sample 2024-05-01 to 2024-12-31 (169 days), 10:00 to 15:53 ET |
| Bars | 5 s quote bars (bid, ask, sizes, quote count), 5 s trade bars (volume, trade count, VWAP) and 5 s **signed** trade bars where every trade is classified buyer or seller initiated on WRDS (quote, tick, Lee and Ready, Ellis Michaely O'Hara rules) |
| Labels | forward log return of the mid; at 1 min the duration weighted mid (`mid_twap`) so bid ask bounce does not pass for signal |

## Feature sets by horizon

Each horizon group engineered its own features from the same bars. All features are causal
(only past data at each decision time) and restart every session.

```mermaid
flowchart TB
    subgraph S5["5 min group: GRU"]
        direction TB
        c1["h5m_seq: last 20 one minute bars x 6 raw measures<br/>return, queue imbalance, spread,<br/>microprice gap, TWAP gap, quote count"]
    end
    subgraph S1["1 min group: logit ridge"]
        direction TB
        b1["basic<br/>returns over 5 s to 30 min,<br/>1 and 5 min volatility"]
        b2["ofi<br/>order flow imbalance<br/>5 s, 1, 5, 30 min, since open"]
        b3["quote_dynamics<br/>5 and 30 min imbalance<br/>and spread averages"]
        b4["trade_flow<br/>Lee and Ready signs,<br/>1 min and since open"]
        b5["session_context<br/>time of day vs<br/>20 session history"]
    end
    subgraph S30["30 s group: ridge_D"]
        direction TB
        a1["A: quote state<br/>imbalance, spread, microprice,<br/>quote activity, short returns"]
        a2["B: historical returns<br/>since open, lagged windows"]
        a3["C: historical behavior<br/>order flow since open"]
        a4["D: trade direction<br/>signed volume and imbalance"]
    end
```

| Horizon | Idea | Feature families | Best model |
|---|---|---|---|
| 30 s | hand built microstructure factors, tested as nested sets A to E | quote state, historical returns, historical behavior, trade direction (see `backend/hft_forecast/ml/horizons/h30s/us_2024`) | ridge on set D |
| 1 min | classic order flow and quote features, every lookback tuned against the 60 s horizon | `basic`, `ofi`, `quote_dynamics`, `trade_flow`, `session_context` (`backend/hft_forecast/ml/horizons/h1m/config.yaml`) | logit ridge |
| 5 min | no hand engineering: give a sequence model the raw recent history and let it learn its own summaries | `h5m_seq` (`backend/hft_forecast/ml/features/h5m_seq.py`) | GRU |

## Feature experiments at 1 min

```mermaid
flowchart LR
    A["A: h1m features<br/>IC 0.1472"] -->|"+ trade level signs<br/>+0.0044, t 17.3,<br/>81 of 84 days better"| D["D: A + trade level<br/>IC 0.1516"]
    D -->|"+ V10 inputs<br/>longer OFI, VWAP gap,<br/>trade intensities<br/>+0.0005"| DV["DV<br/>IC 0.1520"]
    D -->|"steer a TWAP order"| TW["+0.30 bps per<br/>30 min parent order"]
```

* **Trade level signing.** The bar level `trade_flow` guesses the side of a whole 5 s bar from its
  VWAP. We signed **every trade** on WRDS against the NBBO in force just before it, then rebuilt
  the same columns. That is the largest single gain we found (A to D above, 50 names, Sep to Dec
  2024 test). Details: [`signed_flow/README.md`](../backend/hft_forecast/ml/horizons/h1m/signed_flow/README.md).
* **Longer windows and extra trade flow inputs** (the sponsor notebook's "V10" features: 5, 15
  and 30 min OFI summaries, buy and sell intensities, VWAP deviation, Lee and Ready vs EMO
  disagreement) add almost nothing once trade level signs are in.
* Forecast IC in this table is on the 1 min group's own linear test, which is why it is higher
  than the common run IC below (different label, sampling and test window).
