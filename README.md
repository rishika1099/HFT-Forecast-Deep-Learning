# Can a short horizon stock forecast pay for its own trades?

IEOR 4511 capstone with **Occudo** (team P041, Columbia, Fall 2026). We built an end to end
research and backtesting pipeline on real US quote and trade data, forecast mid price moves
30 seconds, 1 minute and 5 minutes ahead, and then asked the question a trading desk would ask:
**does the forecast earn more than it costs to trade on it?**

| | Link |
|---|---|
| Presentation (Google Slides) | [HFT cross horizon results](https://docs.google.com/presentation/d/1-ZiPENvrdFLU2yeP4cipX28j_dIdLfdHpMfJ-AMYbGk/edit) (shared with the team; ask for access) |
| Results deck (web, opens in any browser) | [common_run_2024/deck](https://raw.githack.com/rishika1099/HFT-Forecast-Deep-Learning/main/common_run_2024/deck/index.html) (arrow keys to move, N for speaker notes) |
| Results deck (PowerPoint) | [HFT_cross_horizon_results.pptx](common_run_2024/deck/HFT_cross_horizon_results.pptx) |
| **Execution Lab app** (live replay of every trade) | **[hft-lab.web.app](https://hft-lab.web.app)** |
| Team repository (original) | [arnavahuja/hft-forecast-ieor4511](https://github.com/arnavahuja/hft-forecast-ieor4511) |

This fork's `main` merges the three horizon branches (`1min`, `h5m`), the common 2024 run, the
Execution Lab and the trade level signing work into one tree. The original repository is
untouched; its pull requests are still open there.

## The short answer

* The signal is **real**: at 30 s and 1 min the daily rank correlation (IC) between forecast and
  realized return is positive in every month of 2024, with t statistics above 30.
* It is **too small to trade on its own**: the most confident 10% of forecasts earn about
  0.65 bps gross, while a round trip costs 5 to 9 bps (full quoted spread plus 1.288 bps of fees).
  The best model covers about **a tenth** of its cost.
* The Execution Lab replays every model trade by trade on real quotes and confirms it: no main
  model makes money after costs.
* Where the forecast **does** pay is execution: steering a TWAP parent order with the 1 min
  forecast saves **+0.30 bps per 30 minute order** (86% of days better, t = 6.1), while a
  shuffled forecast saves nothing.

## Pipeline

```mermaid
flowchart LR
    A[("WRDS TAQ<br/>NBBO quotes + trades<br/>2024")] --> B["5 s bars<br/>quote, trade and<br/>per trade signed bars"]
    B --> C["Feature sets<br/>per horizon"]
    B --> L["Labels<br/>forward mid return<br/>30 s / 1 min / 5 min"]
    C --> M["Models<br/>ridge, logit ridge,<br/>LightGBM, GRU, MLP"]
    L --> M
    M -->|"purged walk forward CV<br/>out of sample forecasts"| P[("Saved predictions")]
    P --> E["Common scoring<br/>IC, balanced accuracy,<br/>top 10% gross edge vs cost"]
    P --> X["Execution Lab<br/>trade by trade replay<br/>on real bid and ask"]
    P --> T["Execution timing<br/>steered schedule vs TWAP"]
    E --> R{{"Does the edge<br/>beat the cost?"}}
    X --> R
    T --> R
```

## Read more

| Folder | What is in it |
|---|---|
| [`features/`](features) | the data (WRDS TAQ 2024, 5 s bars, per trade signing), what each horizon group fed its models, and the 1 min feature experiments |
| [`results/`](results) | how every model was scored, the cross horizon results table and all the charts |
| [`execution/`](execution) | the Execution Lab replay and the TWAP timing result |
| [`docs/framework.md`](docs/framework.md) | how to install and run the code |

## Where things are

| Path | What it is |
|---|---|
| [`common_run_2024/`](common_run_2024) | the common 2024 run across horizons: scoring, robustness, charts, deck, Execution Lab |
| [`backend/hft_forecast/ml/horizons/h30s/us_2024`](backend/hft_forecast/ml/horizons/h30s/us_2024) | 30 s pipeline, feature catalog and configs |
| [`backend/hft_forecast/ml/horizons/h1m`](backend/hft_forecast/ml/horizons/h1m) | 1 min config, trade level signing study (`signed_flow/`) and V10 feature test |
| [`backend/hft_forecast/ml/horizons/h5m`](backend/hft_forecast/ml/horizons/h5m) | 5 min configs, sequence features, signal decay and cost aware studies |
| [`backend/hft_forecast/ml/features`](backend/hft_forecast/ml/features) | shared feature sets (`basic`, `ofi`, `quote_dynamics`, `trade_flow`, `session_context`, `h5m_seq`, ...) |
| [`docs/framework.md`](docs/framework.md) | how to install and run the code (quick start, layout, WRDS, development) |
