# ArboviBase AutoML evaluation protocol, round 1 (frozen before the first run)

Version 1.1, 5 December 2026 (supersedes 1.0; see section 7). The experiment code records the SHA-256 of this file in every result,
so any change after the first run is visible.

## 1. Task
Forecast weekly cases by municipality of residence (ID_MN_RESI), 1-4 weeks ahead, for every
municipality with at least one notification in the dataset. Target: log(1 + cases) of the target week,
counted by week of symptom onset. A case counts unless it has been discarded (CLASSI_FIN = 5).
This matches the prediction contract (AD7).

## 2. Data
- Source: the raw SINAN files in `MyDrive/ArboviBase/data/raw/`. Only aggregated weekly counts are used.
- "Known on date t" values (vintages) are rebuilt from the entry date (DT_DIGITA) and the closing date
  of discarded cases (DT_ENCERRA), as in S5. A count for onset week w as known at the end of week t
  includes cases entered by t, minus cases known to be discarded by t. Entry lags of 26 weeks or more
  are pooled, so the value at lag 26 is the final value.
- Datasets: dengue 2010-2024 (main); dengue 2010-2013 and chikungunya 2020-2024 (robustness);
  Zika 2017-2024 (pipeline test only).
- Estimated vintages for years without an entry date (dengue 2014-2019): each case enters the
  system at its notification week plus a gap drawn from the state's distribution of
  notification-to-entry gaps in 2010-2013 and 2020-2022 (expected counts). Final values for these years
  are exact; only the "as known at the time" values are estimated. Before any model runs, the estimate is
  checked against true entry dates on 2010-2013 and 2020-2022, each era using the gap distribution of the
  other era only, and compared with the naive estimate (entry = notification week).
- Inputs: SINAN only (no climate data), as in S2, S3 and S5.

## 3. Time splits (walk-forward, no random splitting anywhere; FM1)
For the 2010-2024 and 2020-2024 datasets (dengue 2010-2013 uses 2012 and 2013 instead of 2023 and 2024):
- Training: forecast origins whose target week falls before 2023-01-01. Two training histories are
  searched as a data option, selected on validation: short (origins from 2020-06-28, as in v1.0) and
  long (all origins from mid-2010, including the estimated 2014-2019 vintages).
- Validation (model and option selection): origins with target weeks in 2023.
- Test (used once, after all selection): origins with target weeks in 2024.
- The first 26 weeks of each dataset serve only as history.
- Deployment time for the test is 2024-01-01: training and validation labels are the values as known on
  that date, not their later final values (FM2). Test labels are final values.
- After selection, each chosen configuration is refitted on training and validation rows together,
  then applied to the test origins.

## 4. Inputs and leakage rules
- Features at origin t: the last eight weekly values (lag 1 = week t), the mean of the last 26 weeks,
  the value 52 weeks before the target week, sine and cosine of the target's week of year, the horizon,
  and the state.
- Real-time evaluation uses each value as known at the origin (FM2, S5). Every main result uses it.
- Final-data evaluation (the usual retrospective backtest) is reported next to it for comparison only:
  every model is trained, selected and tested again with final features and final labels throughout.
- Scaling and all other preprocessing are fitted on training rows only (CL-07).
- No neighbour features in round 1, so spatial leakage (FM3) cannot arise; the GNN in round 2 must use
  region-blocked splits and neighbour values from before the origin only.
- Model choice uses validation data; the test period is scored once (CL-09).

## 5. Models
- Baselines (no training): persistence, 4-week mean, EWMA (weight halving each week), seasonal naive.
- Linear: Ridge-AR; Ridge-AR without the latest week (skip1).
- Classical ML: random forest; LightGBM.
- Deep learning: LSTM; TCN (GPU when available).
- AutoML: AutoGluon (tabular, all its model families) and FLAML, each run two ways:
  - time-aware: validation = the 2023 origins, as in section 3;
  - default: the framework's own default validation on all rows before 2024, with final values
    (the typical practitioner set-up; used for the AutoML-defaults comparison only).
- Data options searched for every trained non-AutoML model (selected on validation): features as known
  at each origin vs final features for training; with or without the latest week (skip1); short vs long
  training history. Ridge-AR and Ridge-AR-skip1 keep their fixed input sets. Time-aware AutoML runs use
  features as known at each origin, with the latest week, and search short vs long history; default
  AutoML runs use all years and final features, as practitioners typically would.
- Compute limits: random forest trains on at most 500,000 rows, other trained models and AutoML on at
  most 1,500,000 rows, sampled at random from the training rows (seed 2026). The same sampled rows
  are used for every model, so short and long histories get the same training budget. AutoGluon runs use the
  medium-quality preset with a 15-minute limit; FLAML runs use a 10-minute budget.
- Round 2 (not in this protocol): TFT, GNN, ARIMA/ETS.

## 6. Metrics and reporting
- Main metric: MAE of log(1 + cases) on test origins, real-time inputs.
- Also: MAE on final-data inputs; Kendall's tau between the two model rankings; interval coverage and
  weighted interval score (WIS) of 50/80/95% intervals from validation residuals; alert sensitivity and
  precision (alert = count at least the municipality's 90th percentile of 2020-2022 weekly counts,
  and at least 10); sensitivity of each forecast to the latest week.
- 95% confidence intervals by bootstrap over municipalities (1,000 resamples).
- The selected ArboviBase model is the configuration with the lowest validation MAE on real-time inputs.
- For default AutoML runs: their internal validation score versus their test score.

## 7. Changes and deviations
- v1.1 (5 December 2026, before any model result was used): added the 2014-2019 dengue years with
  estimated vintages, history length as a searched option, and the vintage-estimate check. The v1.0 run
  was stopped after its data step; the few v1.0 model results written in its first minutes are not used.
  Reason: the 2014-2019 epidemics (including 2015, 2016 and 2019) were otherwise excluded.
- Any later change is logged in DEVIATIONS.md with date, reason and effect.
