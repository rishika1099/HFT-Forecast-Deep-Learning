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

## Data

| | |
|---|---|
| Source | WRDS TAQ: consolidated NBBO quotes and trades (`taqm_2024`), licensed, so the raw data and predictions live in the team GCS bucket, not in git |
| Universe | 40 large US stocks shared by all three groups (`common_run_2024/nbbo_pull/symbols_shared40.txt`); the 1 min trade signing study uses 50 |
| Period | calendar 2024; common test sample 2024-05-01 to 2024-12-31 (169 days), 10:00 to 15:53 ET |
| Bars | 5 s quote bars (bid, ask, sizes, quote count), 5 s trade bars (volume, trade count, VWAP) and 5 s **signed** trade bars where every trade is classified buyer or seller initiated on WRDS (quote, tick, Lee and Ready, Ellis Michaely O'Hara rules) |
| Labels | forward log return of the mid; at 1 min the duration weighted mid (`mid_twap`) so bid ask bounce does not pass for signal |

## What we fed the models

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

### Feature experiments at 1 min

```mermaid
flowchart LR
    A["A: h1m features<br/>IC 0.1472"] -->|"+ trade level signs<br/>+0.0044, t 17.3,<br/>81 of 84 days better"| D["D: A + trade level<br/>IC 0.1516"]
    D -->|"+ V10 inputs<br/>longer OFI, VWAP gap,<br/>trade intensities<br/>+0.0005"| DV["DV<br/>IC 0.1520"]
    D -->|"steer a TWAP order"| TW["+0.30 bps per<br/>30 min parent order"]
```

* **Trade level signing.** The bar level `trade_flow` guesses the side of a whole 5 s bar from its
  VWAP. We signed **every trade** on WRDS against the NBBO in force just before it, then rebuilt
  the same columns. That is the largest single gain we found (A to D above, 50 names, Sep to Dec
  2024 test). Details: [`signed_flow/README.md`](backend/hft_forecast/ml/horizons/h1m/signed_flow/README.md).
* **Longer windows and extra trade flow inputs** (the sponsor notebook's "V10" features: 5, 15
  and 30 min OFI summaries, buy and sell intensities, VWAP deviation, Lee and Ready vs EMO
  disagreement) add almost nothing once trade level signs are in.
* Forecast IC in this table is on the 1 min group's own linear test, which is why it is higher
  than the common run IC below (different label, sampling and test window).

## How every model was scored (common run)

```mermaid
flowchart LR
    F["Out of sample<br/>forecast"] --> K["Keep the most<br/>confident 10%"]
    K --> G["Gross edge<br/>average realized move<br/>in the forecast direction, bps"]
    S["Full quoted spread<br/>+ 1.288 bps fees"] --> C["Round trip cost, bps"]
    G --> V{{"Coverage =<br/>gross edge / cost<br/>1.0 = break even"}}
    C --> V
```

| Horizon | Model | IC | t | Gross (bps) | Cost (bps) | Coverage |
|---|---|---|---|---|---|---|
| 30 s | ridge_D | 0.050 | 58 | 0.65 | 6.67 | **0.098** |
| 30 s | LightGBM | 0.053 | 59 | 0.63 | 6.89 | 0.092 |
| 1 min | logit ridge | 0.042 | 34 | 0.67 | 8.73 | **0.076** |
| 1 min | GRU | 0.025 | 20 | 0.28 | 6.45 | 0.044 |
| 5 min | GRU | 0.004 | 0.5 | 0.17 | 4.86 | 0.035 |
| 5 min | LightGBM | 0.001 | 0.6 | 0.17 | 4.74 | 0.036 |

40 names, 169 common days. Full table and method: [`common_run_2024/README.md`](common_run_2024/README.md).

<p align="center">
  <img src="common_run_2024/results/charts/edge_vs_cost.png" width="70%" alt="Gross edge of the top 10% of forecasts next to the round trip cost for each horizon">
  <br><em>Gross edge of the top 10% of forecasts (colored) against the round trip cost (gray).</em>
</p>

| | |
|---|---|
| ![IC by model](common_run_2024/results/charts/ic_by_model.png) | ![IC and coverage by month](common_run_2024/results/charts/monthly.png) |
| *Forecast skill (IC) by model and horizon* | *Month by month: the 30 s and 1 min IC is positive in all 8 months* |
| ![Coverage by time of day](common_run_2024/results/charts/time_of_day.png) | ![Coverage per stock](common_run_2024/results/charts/per_name_coverage.png) |
| *By half hour: no time of day covers more than 0.11 of cost* | *Per stock: stronger in wider spread names, still below break even* |
| ![Tail curve](common_run_2024/results/charts/tail_curve.png) | ![Bootstrap intervals](common_run_2024/results/charts/bootstrap.png) |
| *Gross edge as the confidence cut tightens* | *95% day bootstrap intervals for coverage* |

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

![Execution Lab dashboard](common_run_2024/results/charts/execution_lab.png)

Over 169 days and 40 names no main model makes money at the default costs: 30 s ridge_D trades
once (net -$0.15), 1 min logit ridge -$89 on 14 trades, 5 min GRU -$1,429 on 680 trades (+$1,579
before costs). The forecasts almost never clear the cost hurdle, and when they do, the spread
eats the gain. Code: [`common_run_2024/execution_lab`](common_run_2024/execution_lab).

## What we take from it

```mermaid
flowchart LR
    S["Statistically strong<br/>30 s and 1 min signal"] --> N["Too small to cross<br/>the spread on its own<br/>about 10% of cost"]
    N --> U["Use it where the spread<br/>is paid anyway:<br/>execution timing,<br/>+0.30 bps vs TWAP"]
    N --> F["Next steps: passive fills,<br/>wider spread names,<br/>combine horizons"]
```

## Where things are

| Path | What it is |
|---|---|
| [`common_run_2024/`](common_run_2024) | the common 2024 run across horizons: scoring, robustness, charts, deck, Execution Lab |
| [`backend/hft_forecast/ml/horizons/h30s/us_2024`](backend/hft_forecast/ml/horizons/h30s/us_2024) | 30 s pipeline, feature catalog and configs |
| [`backend/hft_forecast/ml/horizons/h1m`](backend/hft_forecast/ml/horizons/h1m) | 1 min config, trade level signing study (`signed_flow/`) and V10 feature test |
| [`backend/hft_forecast/ml/horizons/h5m`](backend/hft_forecast/ml/horizons/h5m) | 5 min configs, sequence features, signal decay and cost aware studies |
| [`backend/hft_forecast/ml/features`](backend/hft_forecast/ml/features) | shared feature sets (`basic`, `ofi`, `quote_dynamics`, `trade_flow`, `session_context`, `h5m_seq`, ...) |

# The framework: running the code

Short-horizon price forecasting on TAQ quote data, with the economic test run through a
backtesting engine. A fork of `backbone` pruned down to what this capstone needs: equity
quote bars, one reference strategy, and an `ml/` package for labels, features, purged
cross-validation, models and evaluation.

Everything runs on your machine and binds to `127.0.0.1`.

## Quick start

Requirements: a Python 3.12+ conda environment, Node 20+ and pnpm.

```bash
make dev          # pip install -e ".[dev]" and pnpm install
cp .env.example .env
make run          # API on http://127.0.0.1:8000, UI on http://127.0.0.1:5173
```

Try it offline: `hftf run configs/examples/buy_and_hold_synthetic.yaml`, then open
http://127.0.0.1:5173/runs. Work is driven from the command line; the front end reads.

From the command line:

```bash
hftf ml eda backend/hft_forecast/ml/horizons/h1m/config.yaml   # rank the features first
hftf ml run backend/hft_forecast/ml/horizons/h1m/config.yaml   # train and predict
hftf ml impact backend/hft_forecast/ml/horizons/h1m/config.yaml  # Cont et al. (2014)
hftf ml econ <run_id>                                          # the economic test
hftf ml compare --experiment h30s --experiment h1m --experiment h5m --out report/

hftf run configs/examples/buy_and_hold_synthetic.yaml
hftf data pull SPY QQQ --start 2015-01-01 --end 2024-12-31
hftf data pull-taq --manifest sp50_2024h1_5s --symbols-file symbols.txt \
  --start 2024-01-02 --end 2024-06-28 --grid 5s
hftf data import my_book.parquet     # level-1 or level-N book bars
hftf new strategy my_strategy
hftf plugins
```

## What's inside

| Area | Highlights |
|---|---|
| Data | WRDS (CRSP daily with delisting returns, S&P 500 point-in-time membership, TAQ NBBO quote bars and trade bars), Yahoo for daily benchmarks, local CSV/Parquet/Excel/Feather import of level-1 or level-N book files with a mapping wizard, synthetic data. Versioned Parquet cache, DuckDB catalog, data quality reports |
| Engine | Vectorized: closed-form drift, lag >= 1 enforced, open/close execution, rebalance schedules, quoted-spread slippage |
| Pipeline | `buy_and_hold` and `prediction_signal` strategies, three portfolio constructors (equal weight, signal proportional, quantile long/short), sizing and limit overlays, before/after reporting per overlay |
| Analytics | Metric groups including deflated Sharpe, PSR and bootstrap CIs; charts, HTML tearsheet, CSV/Parquet export, comparison report, date-range brushing that recomputes metrics |
| ML | Session-guarded forward-return labels, causal feature sets with an automatic lookahead test, feature research (IC ranking, monotonicity, signal decay, redundancy) on the training sessions only, purged and embargoed walk-forward CV with uniqueness weights, three baselines plus two stubs, block-bootstrap metrics, DSR/PBO and one comparison table |
| Front end | Read-only: the data catalog and quality reports, feature studies (two side by side), runs, run detail and Compare. Runs and studies are created from the CLI |

## Layout

```
backend/hft_forecast/   core, data, engine, strategies, portfolio, analytics, ml, services, api, cli
    ml/horizons/h30s|h1m|h5m|h30m   one folder per group (config + README)
frontend/           React + Vite + TypeScript UI (generated API client in src/api)
tests/              unit, integration, golden, fixtures (no network needed)
user_plugins/       your plugins (auto-discovered, hot-reloaded in dev mode)
templates/          one copyable example per plugin kind
docs/               how-to guides and ADRs
configs/examples/   example run configs
```

Layering (`core <- data <- engine <- analytics <- ml <- services <- api`, plugins depend only
on `core`) is enforced by import-linter. Two further contracts matter to the groups: a model
or feature set may not import training, CV or evaluation code, and the three horizon packages
may not import each other (ADR 0008).

## Working in three groups

Three horizon groups share one pipeline: **30 s** on a 5 s mid-price grid, **5 min** and
**30 min** on a 1 min grid. Each group owns `ml/horizons/<h>/`, its own files under
`ml/models/` and `ml/features/`, and anything in `user_plugins/`.

Changing the **frozen interface** needs a PR reviewed by one person from each group:

1. the canonical bar schema and `bar_label = "end"`
2. `hftf data pull-taq` and the manifests, and the file import that mirrors them
   (ADR 0009): the two ways data enters the repo
3. `HorizonSpec`, `LabelParams`, `make_labels`
4. the `FeatureSet` base, its registry and the causality test
5. `CVSpec`, `split`, `label_uniqueness`
6. the `Forecaster` base, the `Prediction` schema and the `predictions.parquet` layout
7. `run_experiment`'s outputs and the `RunStore` registration
8. `ml/economic.py`, `prediction_signal`, `quoted_spread`
9. the metric names in `ml/evaluate.py` and the table rows in `ml/report.py`

Every configuration anyone evaluates is one trial of its experiment (`h30s`, `h1m`, `h5m`,
`h30m`), and the deflated Sharpe divides by that count. Do not delete runs. A feature study
(`hftf ml eda`) is not a trial: looking at a feature does not deflate anyone's Sharpe, and
fitting a model on it does.

## Development

```bash
make check        # ruff, mypy --strict, import-linter, pytest, eslint, prettier, tsc, vitest, build
make e2e          # Playwright smoke tests (starts API and UI)
make openapi      # regenerate the OpenAPI schema and the TypeScript client
pytest -m live    # opt-in tests against Yahoo / WRDS
```

## WRDS

Set `WRDS_USERNAME` in `.env`. The password is read from `~/.pgpass` by the `wrds` library;
create it once with `python -c "import wrds; wrds.Connection()"`. Settings -> Test
connection checks it. Nothing secret is stored by this package.

`hftf data pull-taq` aggregates server-side (one SQL per session), caches one Parquet file per
instrument-month, and records the result in `data/manifests/<name>.yaml`. Re-running the same
command resumes a partial pull. Expect 2-6 hours for 50 names x 6 months; run it as a
background job, not interactively.

The NBBO schema differs by year, so `wrds_taq.NBBO_COLUMNS` holds the column names that have
actually been verified on WRDS (2024 so far). Add a year only after checking it with
`wrds.Connection().describe_table("taqm_<year>", "nbbom_<yyyymmdd>")`; the source refuses to
guess. Verify the `qu_cond` vocabulary for that year at the same time.

Data scope is capped at roughly 50 names x 6 months of TAQ quote bars: a full S&P 500 year
through per-session WRDS SQL is not feasible on one laptop. Raw (unaggregated) NBBO is a
separate, uncached source capped at 5 symbols x 20 sessions.

## Documentation

- [Project status](PROJECT_STATUS.md)
- [How-to guides](docs/howto/README.md): add each kind of plugin, and
  [bring your own bars](docs/howto/08-bring-your-own-bars.md) (level 1 or level 2)
- [Architecture decisions](docs/adr/): [ADR 0008](docs/adr/0008-hft-forecast-fork.md) records
  the decisions behind this fork
- [ADR 0010](docs/adr/0010-prune-to-the-forecast-comparison.md): what was removed from the
  fork and why
