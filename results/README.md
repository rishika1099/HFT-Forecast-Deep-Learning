# Results

[Back to the overview](../README.md)

## How every model was scored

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

40 names, 169 common days. Full table and method: [`common_run_2024/README.md`](../common_run_2024/README.md).

<p align="center">
  <img src="../common_run_2024/results/charts/edge_vs_cost.png" width="70%" alt="Gross edge of the top 10% of forecasts next to the round trip cost for each horizon">
  <br><em>Gross edge of the top 10% of forecasts (colored) against the round trip cost (gray).</em>
</p>

| | |
|---|---|
| ![IC by model](../common_run_2024/results/charts/ic_by_model.png) | ![IC and coverage by month](../common_run_2024/results/charts/monthly.png) |
| *Forecast skill (IC) by model and horizon* | *Month by month: the 30 s and 1 min IC is positive in all 8 months* |
| ![Coverage by time of day](../common_run_2024/results/charts/time_of_day.png) | ![Coverage per stock](../common_run_2024/results/charts/per_name_coverage.png) |
| *By half hour: no time of day covers more than 0.11 of cost* | *Per stock: stronger in wider spread names, still below break even* |
| ![Tail curve](../common_run_2024/results/charts/tail_curve.png) | ![Bootstrap intervals](../common_run_2024/results/charts/bootstrap.png) |
| *Gross edge as the confidence cut tightens* | *95% day bootstrap intervals for coverage* |

## What we take from it

```mermaid
flowchart LR
    S["Statistically strong<br/>30 s and 1 min signal"] --> N["Too small to cross<br/>the spread on its own<br/>about 10% of cost"]
    N --> U["Use it where the spread<br/>is paid anyway:<br/>execution timing,<br/>+0.30 bps vs TWAP"]
    N --> F["Next steps: passive fills,<br/>wider spread names,<br/>combine horizons"]
```
