# Execution

[Back to the overview](../README.md)

## Execution Lab: replaying the trades

[**hft-lab.web.app**](https://hft-lab.web.app) replays every model's saved forecasts trade by trade
against the real bid and ask, so the "does it pay" question is answered with fills, not averages.

```mermaid
flowchart LR
    Q["New forecast<br/>every bar"] --> H{"Forecast beats<br/>spread + fees<br/>+ 0.5 bps?"}
    H -- no --> W["Stay flat"]
    H -- yes --> O["Cross the spread<br/>at the next 5 s quote<br/>buy at ask / sell at bid"]
    O --> HD["Hold one horizon"]
    HD --> CL["Close at the bid / ask<br/>pay $0.003 a share"]
    CL --> PL["Net P&L per trade,<br/>per day, per model"]
```

![Execution Lab dashboard](../common_run_2024/results/charts/execution_lab.png)

Over 169 days and 40 names no main model makes money at the default costs: 30 s ridge_D trades
once (net -$0.15), 1 min logit ridge -$89 on 14 trades, 5 min GRU -$1,429 on 680 trades (+$1,579
before costs). The forecasts almost never clear the cost hurdle, and when they do, the spread
eats the gain. Code: [`common_run_2024/execution_lab`](../common_run_2024/execution_lab).

## Execution timing: steering a TWAP order

The same 1 min forecast does pay when it only decides **when** to trade, not **whether** to.
A parent order (one stock, buy or sell, over 30 minutes) is sent one child per minute by TWAP;
the steered schedule shifts children toward the minutes the forecast favors.

| Forecast | Parent order | Saving vs TWAP (bps) | t | Days better | Shuffled forecast |
|---|---|---|---|---|---|
| D (h1m features + trade level signs) | 30 min | **+0.30** | 6.1 | 86% | -0.02 |

The shuffled control saves nothing, so the gain comes from the forecast, not the schedule.
Details: [`signed_flow/README.md`](../backend/hft_forecast/ml/horizons/h1m/signed_flow/README.md#is-it-worth-anything-to-an-execution-desk).
