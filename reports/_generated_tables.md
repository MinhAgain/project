# Auto-Generated Verified Evidence Tables (`_generated_tables.md`)

- **Generated (UTC):** `2026-12-09T05:14:11Z` | **Profile:** `full`
- **Rule:** Strictly read from actual files on disk. Unrun/missing files are marked `NOT RUN` (JSON `null`, never `0`). Historical metrics are separated from newly reproduced `.venv` runs.

---

## 1. Historical Task A & B Reference (Read-Only Originals)

### Historical Task A (`ablation_A_historical.csv`) `HISTORICAL`

<!-- TABLE:hist_A KIND:csv_7col SOURCE:results/historical/ablation_A_historical.csv -->
| exp_id | description | rmsle | rmsle_all_rows | delta_vs_base | decision | runtime_min |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| A00 | Baseline: raw data + AFeatures + BasicModel | 1.011991 | 1.058076 | +0.000000 | baseline | 14.000 |
| A01 | Weather: timezone alignment only (offset = 14 - peak_utc) | 1.009999 | 1.056147 | -0.001992 | reject | 12.920 |
| A02 | Weather: full hourly grid + per-site interpolation only (no tz align) | 1.008969 | 1.055488 | -0.003022 | accept | 13.600 |
| A03 | Weather: add *_missing flags (>=5% missing) only (no tz align, no interp) | 1.011991 | 1.058076 | +0.000000 | reject | 13.470 |
| A04 | Building: year_built/floor_count unknown_group categories only | 1.011966 | 1.058326 | -0.000025 | accept | 13.010 |
| A05 | Building: year_built/floor_count KNNImputer only | 1.012162 | 1.059097 | +0.000171 | reject | 13.060 |
| A06 | Building: year_built/floor_count IterativeImputer (MICE) only | 1.011752 | 1.057952 | -0.000239 | accept | 13.310 |
| A07 | Combined: timezone align + hourly grid + interpolation (no missing flags) | 1.007126 | 1.052798 | -0.004865 | accept | 12.710 |
| A08 | Combined: timezone align + hourly grid + interpolation + *_missing flags | 1.006845 | 1.052784 | -0.005146 | accept | 12.360 |
| A09 | Final combo: A08 weather + building IterativeImputer (MICE) | 1.006458 | 1.052719 | -0.005533 | accept | 13.280 |
<!-- /TABLE:hist_A -->

### Historical Task B (`ablation_B_historical.csv`) `HISTORICAL`

<!-- TABLE:hist_B KIND:csv_7col SOURCE:results/historical/ablation_B_historical.csv -->
| exp_id | description | rmsle | rmsle_all_rows | delta_vs_base | decision | runtime_min |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| B00 | Baseline: Task A prepared data + BasicFeatures + BasicModel (no cleaning) | 1.017312 | 1.067770 | +0.000000 | baseline | 7.560 |
| B01 | Rule 1 only: Site 0 meter 0 error window (< 2016-05-21) | 0.951666 | 1.167404 | -0.065646 | accept | 8.010 |
| B02a | Rule 2 (strict): flatline pos>=72h all meters, zero>=168h M0 only | 0.987974 | 1.174340 | -0.029338 | reject | 7.950 |
| B02b | Rule 2 (pos-only 168h): flatline pos>=168h all meters, no zero removal | 1.022974 | 1.072944 | +0.005662 | reject | 9.490 |
| B03a | Rule 3 (strict): site simultaneous zeros M0>=0.8, M1-3>=0.85-0.9 (<=168h) | 0.947184 | 1.164176 | -0.070128 | accept | 8.370 |
| B03b | Rule 3 (tight): site simultaneous zeros M0>=0.8, M1-3>=0.9-0.95 (<=120h) | 0.947580 | 1.164492 | -0.069732 | accept | 8.610 |
| B04a | Rule 4 (strict): Hampel 7d log1p (k=8 M0, k=10 M1-3, protect seasonal 0) | 1.019837 | 1.069765 | +0.002525 | reject | 8.580 |
| B04b | Rule 4 (extreme upper): Hampel 7d log1p upper-only (k=12 M0, k=15 M1-3) | 1.017801 | 1.067892 | +0.000489 | reject | 10.300 |
| B05 | Combined accepted (B01 + B03a): Site 0 error + site simultaneous zeros (strict) | 0.947198 | 1.165051 | -0.070114 | accept | 8.440 |
<!-- /TABLE:hist_B -->

---

## 2. Reproduced Task A & B (`profile=full`)

### Reproduced Task A `FULL`

<!-- TABLE:repro_A KIND:csv_7col SOURCE:results/ablation_A.csv -->
| exp_id | description | rmsle | rmsle_all_rows | delta_vs_base | decision | runtime_min |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| A00 | Baseline: raw data + AFeatures + BasicModel | 1.011990 | 1.058077 | +0.000000 | baseline | 4.834 |
| A09 | Final combo: A08 weather + building IterativeImputer (MICE) | 1.006462 | 1.052721 | -0.005528 | accept | 5.161 |
<!-- /TABLE:repro_A -->

#### Reproduced Task A — Per-Meter & Per-Fold Details

<!-- TABLE:repro_A_det KIND:csv_details SOURCE:results/ablation_A_details.csv -->
| exp_id | rmsle | rmsle_meter0 | rmsle_meter1 | rmsle_meter2 | rmsle_meter3 | rmsle_fold0 | rmsle_fold1 | rmsle_fold2 | rmsle_fold3 | meters_not_worse | significant_0005 | protocol_tag | peak_ram_gib |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| A00 | 1.011990 | 0.738156 | 1.222273 | 1.364239 | 1.454837 | 0.949645 | 1.061580 | 1.019367 | 1.015937 | 4 | False | reference_cv | 3.3634 |
| A09 | 1.006462 | 0.735591 | 1.217244 | 1.351877 | 1.445240 | 0.940762 | 1.056997 | 1.016683 | 1.009761 | 4 | True | reference_cv | 3.3634 |
<!-- /TABLE:repro_A_det -->

### Reproduced Task B `FULL`

<!-- TABLE:repro_B KIND:csv_7col SOURCE:results/ablation_B.csv -->
| exp_id | description | rmsle | rmsle_all_rows | delta_vs_base | decision | runtime_min |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| B00 | Baseline: Task A prepared data (A09) + BasicFeatures + BasicModel (no cleaning) | 1.017312 | 1.067771 | +0.000000 | baseline | 4.449 |
| B01 | Rule 1 only: Site 0 meter 0 error window (< 2016-05-21) | 0.951664 | 1.167403 | -0.065648 | accept | 4.650 |
| B03a | Rule 3 (strict): site simultaneous zeros M0>=0.8, M1-3>=0.85-0.9 (<=168h) | 0.947184 | 1.164176 | -0.070128 | accept | 5.080 |
| B05 | Combined accepted (B01 + B03a): Site 0 error + site simultaneous zeros (strict) | 0.947198 | 1.165051 | -0.070114 | accept | 5.142 |
<!-- /TABLE:repro_B -->

#### Reproduced Task B — Per-Meter, Per-Fold & Removal Details

<!-- TABLE:repro_B_det KIND:csv_details SOURCE:results/ablation_B_details.csv -->
| exp_id | rmsle | rmsle_meter0 | rmsle_meter1 | rmsle_meter2 | rmsle_meter3 | rmsle_fold0 | rmsle_fold1 | rmsle_fold2 | rmsle_fold3 | removed_pct_all | meters_not_worse | significant_0005 | protocol_tag | peak_ram_gib |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| B00 | 1.017312 | 0.751874 | 1.222530 | 1.361955 | 1.451950 | 0.949170 | 1.074168 | 1.036648 | 1.007475 | 0.0000 | 4 | False | reference_cv | 2.8656 |
| B01 | 0.951664 | 0.588264 | 1.222530 | 1.361955 | 1.451950 | 0.930948 | 1.013750 | 0.938214 | 0.922992 | 1.7242 | 4 | True | reference_cv | 2.8656 |
| B03a | 0.947184 | 0.584059 | 1.215302 | 1.357736 | 1.450178 | 0.924608 | 1.010270 | 0.935440 | 0.917613 | 2.1270 | 4 | True | reference_cv | 2.8656 |
| B05 | 0.947198 | 0.584096 | 1.215302 | 1.357736 | 1.450178 | 0.924963 | 1.010287 | 0.935140 | 0.917591 | 2.1467 | 4 | True | reference_cv | 2.9440 |
<!-- /TABLE:repro_B_det -->

---

## 3. Task C Feature Engineering Ablation (`C00–C07`, `profile=full`)

### Task C Ablation (7-col contract) `FULL`

<!-- TABLE:task_C KIND:csv_7col SOURCE:results/ablation_C.csv -->
| exp_id | description | rmsle | rmsle_all_rows | delta_vs_base | decision | runtime_min |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| C00 | Baseline: A09 + B05 + FeatureBuilder(C00 = BasicFeatures 7 cols) + BasicModel | 0.947198 | 1.165051 | +0.000000 | baseline | 5.193 |
| C01 | Single-group +C01 vs C00: expanded meta, raw weather & 4 Task A *_missing flags (DEC-020) | 0.942642 | 1.167290 | -0.004556 | accept | 5.970 |
| C02 | Single-group +C02 vs C00: calendar & cyclic time features (hour/dow/doy/month, how) | 0.842917 | 1.081218 | -0.104281 | accept | 6.016 |
| C03 | Single-group +C03 vs C00: physical weather (RH, BoM AT, DPD, HDD/CDD @ 18.3 C, wind) | 0.946239 | 1.163491 | -0.000959 | accept | 5.304 |
| C04 | Single-group +C04 vs C00: strictly trailing per-site rolling weather 24h/72h (DEC-017) | 0.941733 | 1.158747 | -0.005465 | accept | 5.250 |
| C05 | Single-group +C05 vs C00: verifiable operating-schedule flags, no holidays (DEC-019) | 0.971426 | 1.184490 | +0.024228 | reject | 5.227 |
| C06 | Single-group +C06 vs C00: LOMO empirical-Bayes log1p target stats (DEC-007) | 0.981565 | 1.199379 | +0.034367 | reject | 6.298 |
| C07 | Combined accepted groups [C01,C02,C03,C04] vs C00 (dynamic DEC-004 selection) | 0.837973 | 1.083598 | -0.109225 | accept | 8.868 |
<!-- /TABLE:task_C -->

#### Task C — Per-Meter & Per-Fold Details

<!-- TABLE:task_C_det KIND:csv_details SOURCE:results/ablation_C_details.csv -->
| exp_id | rmsle | rmsle_meter0 | rmsle_meter1 | rmsle_meter2 | rmsle_meter3 | rmsle_fold0 | rmsle_fold1 | rmsle_fold2 | rmsle_fold3 | removed_pct_all | meters_not_worse | significant_0005 | protocol_tag | peak_ram_gib |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| C00 | 0.947198 | 0.584096 | 1.215302 | 1.357736 | 1.450178 | 0.924963 | 1.010287 | 0.935140 | 0.917591 | 2.1467 | 4 | False | reference_cv | 2.3449 |
| C01 | 0.942642 | 0.580547 | 1.212080 | 1.348323 | 1.444460 | 0.918375 | 1.003258 | 0.928911 | 0.919304 | 2.1467 | 4 | True | reference_cv | 3.7108 |
| C02 | 0.842917 | 0.507635 | 1.093753 | 1.185905 | 1.344507 | 0.840531 | 0.899032 | 0.834942 | 0.796016 | 2.1467 | 4 | True | reference_cv | 3.7108 |
| C03 | 0.946239 | 0.585788 | 1.214059 | 1.353250 | 1.446442 | 0.926471 | 1.007397 | 0.933465 | 0.916910 | 2.1467 | 3 | True | reference_cv | 3.7108 |
| C04 | 0.941733 | 0.588786 | 1.200640 | 1.349558 | 1.433337 | 0.926984 | 0.997865 | 0.924991 | 0.916555 | 2.1467 | 3 | True | reference_cv | 3.7108 |
| C05 | 0.971426 | 0.608866 | 1.232977 | 1.391118 | 1.489972 | 0.958515 | 1.018777 | 0.945362 | 0.962561 | 2.1467 | 0 | True | reference_cv | 3.7108 |
| C06 | 0.981565 | 0.585140 | 1.250920 | 1.418404 | 1.575434 | 0.956497 | 1.026244 | 0.973645 | 0.969842 | 2.1467 | 0 | True | reference_cv | 3.7108 |
| C07 | 0.837973 | 0.499047 | 1.087972 | 1.190159 | 1.333137 | 0.839872 | 0.894870 | 0.826640 | 0.789121 | 2.1467 | 4 | True | reference_cv | 3.7108 |
<!-- /TABLE:task_C_det -->

---

## 4. Task D Model Comparison & Tuning (`D00–D06`, `profile=full`)

### Task D Ablation (7-col contract) `FULL`

<!-- TABLE:task_D KIND:csv_7col SOURCE:results/ablation_D.csv -->
| exp_id | description | rmsle | rmsle_all_rows | delta_vs_base | decision | runtime_min |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| D00 | Baseline: BasicModel (fixed trees, no ES) + A09 + B05 + selected Task C | 0.837973 | 1.083598 | +0.000000 | baseline | 9.449 |
| D01 | LGBMModel default (outer-val early stopping) + A09 + B05 + selected Task C | 0.811162 | 1.061330 | -0.026811 | accept | 27.780 |
| D02 | CatBoostModel default (CPU, native int32 cats, outer-val ES) + selected Task C | 0.976574 | 1.190550 | +0.138601 | reject | 31.778 |
| D03 | RidgeModel sparse (OHE csr, B05 clean, NO Hampel, DEC-013) + selected Task C | 1.087084 | 1.284187 | +0.249111 | reject | 26.263 |
| D04 | Optuna-tuned LGBMModel per meter (4-fold CV confirmation, outer-val ES) | 0.808523 | 1.061857 | -0.029450 | accept | 48.675 |
| D05 | Optuna-tuned CatBoostModel per meter (4-fold CV confirmation, outer-val ES) | 0.897060 | 1.125447 | +0.059087 | reject | 61.210 |
| D06 | Per-meter selected ensemble / best-single (cross-fitted OOF gate over D01,D02,D03,D04,D05; prune_thr=0.005 DEC-022; sel_cv=0.801895) | 0.802803 | 1.055476 | -0.035170 | accept | 0.188 |
<!-- /TABLE:task_D -->

#### Task D — Per-Meter & Per-Fold Details

<!-- TABLE:task_D_det KIND:csv_details SOURCE:results/ablation_D_details.csv -->
| exp_id | rmsle | rmsle_meter0 | rmsle_meter1 | rmsle_meter2 | rmsle_meter3 | rmsle_fold0 | rmsle_fold1 | rmsle_fold2 | rmsle_fold3 | meters_not_worse | significant_0005 | protocol_tag | peak_ram_gib |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| D00 | 0.837973 | 0.499047 | 1.087972 | 1.190159 | 1.333137 | 0.839872 | 0.894870 | 0.826640 | 0.789121 | 4 | False | reference_cv | 5.5437 |
| D01 | 0.811162 | 0.485590 | 1.047796 | 1.147399 | 1.305060 | 0.815271 | 0.862639 | 0.797956 | 0.767652 | 4 | True | selection_cv | 5.5437 |
| D02 | 0.976574 | 0.641102 | 1.285828 | 1.327316 | 1.391220 | 0.966190 | 1.037311 | 0.967902 | 0.934159 | 0 | True | selection_cv | 6.1722 |
| D03 | 1.087084 | 0.635589 | 1.455417 | 1.561420 | 1.611762 | 1.067846 | 1.138326 | 1.085117 | 1.057129 | 0 | True | reference_cv | 6.2427 |
| D04 | 0.808523 | 0.496349 | 1.035293 | 1.135561 | 1.296996 | 0.818305 | 0.859827 | 0.791522 | 0.763018 | 4 | True | selection_cv | 4.7883 |
| D05 | 0.897060 | 0.559908 | 1.194928 | 1.233622 | 1.325798 | 0.891376 | 0.954164 | 0.887586 | 0.854243 | 1 | True | selection_cv | 5.2041 |
| D06 | 0.802803 | 0.483660 | 1.034224 | 1.133342 | 1.292546 | 0.803146 | 0.855968 | 0.790383 | 0.760600 | 4 | True | selection_cv_cross_fitted_weights | 2.5592 |
<!-- /TABLE:task_D_det -->

### Consolidated CV Results (`cv_results`)

<!-- TABLE:cv_results KIND:csv_generic SOURCE:results/cv_results.csv -->
| exp_id | model_type | rmsle_masked | rmsle_all_rows | rmsle_meter0 | rmsle_meter1 | rmsle_meter2 | rmsle_meter3 | protocol_tag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D00 | basic_lgbm | 0.837973 | 1.083598 | 0.499047 | 1.087972 | 1.190159 | 1.333137 | reference_cv |
| D01 | lgbm | 0.811162 | 1.061330 | 0.485590 | 1.047796 | 1.147399 | 1.305060 | selection_cv |
| D02 | catboost | 0.976574 | 1.190550 | 0.641102 | 1.285828 | 1.327316 | 1.391220 | selection_cv |
| D03 | ridge | 1.087084 | 1.284187 | 0.635589 | 1.455417 | 1.561420 | 1.611762 | reference_cv |
| D04 | lgbm | 0.808523 | 1.061857 | 0.496349 | 1.035293 | 1.135561 | 1.296996 | selection_cv |
| D05 | catboost | 0.897060 | 1.125447 | 0.559908 | 1.194928 | 1.233622 | 1.325798 | selection_cv |
| D06_EQUAL | ensemble | 0.858975 | 1.098114 | 0.524433 | 1.126672 | 1.203232 | 1.321377 | selection_cv_equal_weights |
| D06_SELCV | ensemble | 0.801895 | 1.055072 | 0.482251 | 1.033913 | 1.132870 | 1.290269 | selection_cv |
| D06_CF | ensemble | 0.802803 | 1.055476 | 0.483660 | 1.034224 | 1.133342 | 1.292546 | cross_fitted_blend_over_selection_cv_oof |
| D06 | ensemble | 0.802803 | 1.055476 | 0.483660 | 1.034224 | 1.133342 | 1.292546 | selection_cv_cross_fitted_weights |
<!-- /TABLE:cv_results -->

---

## 5. Ensemble Weights & Blend Comparison (`profile=full`)

<!-- TABLE:ensemble_weights KIND:json_ensemble SOURCE:results/ensemble_weights.json -->
| meter | best_single_exp | best_single_rmsle | equal_blend_rmsle | selection_cv_rmsle | cross_fitted_rmsle | selected_mode | selected_weights |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| M0 | D01 | 0.485590 | 0.524433 | 0.482251 | 0.483660 | cross_fitted_mean_blend | D01:0.6446, D04:0.3554 |
| M1 | D04 | 1.035293 | 1.126672 | 1.033913 | 1.034224 | cross_fitted_mean_blend | D01:0.2402, D04:0.7598 |
| M2 | D04 | 1.135561 | 1.203232 | 1.132870 | 1.133342 | cross_fitted_mean_blend | D01:0.3033, D04:0.6967 |
| M3 | D04 | 1.296996 | 1.321377 | 1.290269 | 1.292546 | cross_fitted_mean_blend | D01:0.2093, D02:0.0090, D03:0.0113, D04:0.5468, D05:0.2236 |
<!-- /TABLE:ensemble_weights -->

### Best Tuned Hyperparameters (`best_params.json`)

| exp_id | meter | score | params |
| --- | --- | ---: | --- |
| D01 | M0 | null | {"colsample_bytree": 0.8, "early_stopping_rounds": 50, "learning_rate": 0.05, "min_child_samples": 50, "n_estimators": 2000, "num_leaves": 63, "reg_alpha": 0.1, "reg_lambda": 1.0, "subsample": 0.8, "subsample_freq": 1} |
| D01 | M1 | null | {"colsample_bytree": 0.8, "early_stopping_rounds": 50, "learning_rate": 0.05, "min_child_samples": 50, "n_estimators": 2000, "num_leaves": 63, "reg_alpha": 0.1, "reg_lambda": 1.0, "subsample": 0.8, "subsample_freq": 1} |
| D01 | M2 | null | {"colsample_bytree": 0.8, "early_stopping_rounds": 50, "learning_rate": 0.05, "min_child_samples": 50, "n_estimators": 2000, "num_leaves": 63, "reg_alpha": 0.1, "reg_lambda": 1.0, "subsample": 0.8, "subsample_freq": 1} |
| D01 | M3 | null | {"colsample_bytree": 0.8, "early_stopping_rounds": 50, "learning_rate": 0.05, "min_child_samples": 50, "n_estimators": 2000, "num_leaves": 63, "reg_alpha": 0.1, "reg_lambda": 1.0, "subsample": 0.8, "subsample_freq": 1} |
| D02 | M0 | null | {"allow_writing_files": false, "bagging_temperature": 0.5, "depth": 6, "early_stopping_rounds": 50, "extra_params": {"border_count": 128, "max_ctr_complexity": 1}, "iterations": 400, "l2_leaf_reg": 5.0, "learning_rate": 0.1, "random_strength": 1.0} |
| D02 | M1 | null | {"allow_writing_files": false, "bagging_temperature": 0.5, "depth": 6, "early_stopping_rounds": 50, "extra_params": {"border_count": 128, "max_ctr_complexity": 1}, "iterations": 400, "l2_leaf_reg": 5.0, "learning_rate": 0.1, "random_strength": 1.0} |
| D02 | M2 | null | {"allow_writing_files": false, "bagging_temperature": 0.5, "depth": 6, "early_stopping_rounds": 50, "extra_params": {"border_count": 128, "max_ctr_complexity": 1}, "iterations": 400, "l2_leaf_reg": 5.0, "learning_rate": 0.1, "random_strength": 1.0} |
| D02 | M3 | null | {"allow_writing_files": false, "bagging_temperature": 0.5, "depth": 6, "early_stopping_rounds": 50, "extra_params": {"border_count": 128, "max_ctr_complexity": 1}, "iterations": 400, "l2_leaf_reg": 5.0, "learning_rate": 0.1, "random_strength": 1.0} |
| D03 | M0 | null | {"alpha": 10.0, "max_iter": 1000, "predict_chunk_size": 1000000, "solver": "lsqr", "tol": 0.0001} |
| D03 | M1 | null | {"alpha": 10.0, "max_iter": 1000, "predict_chunk_size": 1000000, "solver": "lsqr", "tol": 0.0001} |
| D03 | M2 | null | {"alpha": 10.0, "max_iter": 1000, "predict_chunk_size": 1000000, "solver": "lsqr", "tol": 0.0001} |
| D03 | M3 | null | {"alpha": 10.0, "max_iter": 1000, "predict_chunk_size": 1000000, "solver": "lsqr", "tol": 0.0001} |
| D04 | M0 | null | {"colsample_bytree": 0.65, "early_stopping_rounds": 50, "learning_rate": 0.07767343736310288, "max_depth": 16, "min_child_samples": 110, "n_estimators": 3000, "num_leaves": 223, "reg_alpha": 3.0592644736118975, "reg_lambda": 0.20116451331203475, "subsample": 0.7999999999999999, "subsample_freq": 1} |
| D04 | M1 | null | {"colsample_bytree": 0.55, "early_stopping_rounds": 50, "learning_rate": 0.033583882556673675, "max_depth": 16, "min_child_samples": 130, "n_estimators": 3000, "num_leaves": 175, "reg_alpha": 3.6687414814014145, "reg_lambda": 0.7235145726456671, "subsample": 0.85, "subsample_freq": 1} |
| D04 | M2 | null | {"colsample_bytree": 0.55, "early_stopping_rounds": 50, "learning_rate": 0.046883244877602315, "max_depth": -1, "min_child_samples": 30, "n_estimators": 3000, "num_leaves": 223, "reg_alpha": 4.413057909649399, "reg_lambda": 3.8016144747106226, "subsample": 0.8999999999999999, "subsample_freq": 1} |
| D04 | M3 | null | {"colsample_bytree": 0.65, "early_stopping_rounds": 50, "learning_rate": 0.05676028388169123, "max_depth": 16, "min_child_samples": 130, "n_estimators": 3000, "num_leaves": 255, "reg_alpha": 2.548498420235706, "reg_lambda": 0.17568115270140133, "subsample": 0.7999999999999999, "subsample_freq": 1} |
| D05 | M0 | null | {"allow_writing_files": false, "bagging_temperature": 0.18719342440344316, "depth": 8, "early_stopping_rounds": 50, "extra_params": {"border_count": 128, "max_ctr_complexity": 1, "rsm": 0.75}, "iterations": 500, "l2_leaf_reg": 5.059143643296369, "learning_rate": 0.13427403645830358, "random_strength": 0.3051561696410235} |
| D05 | M1 | null | {"allow_writing_files": false, "bagging_temperature": 0.5, "depth": 7, "early_stopping_rounds": 50, "extra_params": {"border_count": 128, "max_ctr_complexity": 1, "rsm": 0.8}, "iterations": 700, "l2_leaf_reg": 5.0, "learning_rate": 0.1, "random_strength": 1.0} |
| D05 | M2 | null | {"allow_writing_files": false, "bagging_temperature": 0.5, "depth": 7, "early_stopping_rounds": 50, "extra_params": {"border_count": 128, "max_ctr_complexity": 1, "rsm": 0.8}, "iterations": 800, "l2_leaf_reg": 5.0, "learning_rate": 0.1, "random_strength": 1.0} |
| D05 | M3 | null | {"allow_writing_files": false, "bagging_temperature": 0.33920064783740084, "depth": 8, "early_stopping_rounds": 50, "extra_params": {"border_count": 128, "max_ctr_complexity": 2, "rsm": 0.7}, "iterations": 800, "l2_leaf_reg": 3.574171634985735, "learning_rate": 0.10408157353890873, "random_strength": 1.0670892218007335} |

---

## 6. Integrated Leave-One-Component-Out Ablations (`profile=full`)

### Pipeline Ablation (`FINAL` vs `-A/-B/-C/-D`) `FULL`

<!-- TABLE:pipe_ablation KIND:csv_7col SOURCE:results/ablation_pipeline.csv -->
| exp_id | description | rmsle | rmsle_all_rows | delta_vs_base | decision | runtime_min |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| FINAL | Full integrated pipeline: A09 + B05 + selected Task C + selected Task D (D06) | 0.802803 | 1.055476 | +0.000000 | baseline | 0.188 |
| NO_A | Leave-one-out NO_A: raw weather/building + B05 + selected Task C + selected pruned D06 | 0.807435 | 1.057038 | +0.004631 | component_helpful | 80.850 |
| NO_B | Leave-one-out NO_B: A09 + NO cleaning + selected Task C (52 cols) + selected pruned D06 | 0.816542 | 0.813198 | +0.013738 | component_helpful | 111.031 |
| NO_C | Leave-one-out NO_C: A09 + B05 + BasicFeatures (7 cols) + selected pruned D06 | 0.954249 | 1.160036 | +0.151446 | component_helpful | 18.958 |
| NO_D | Leave-one-out NO_D: A09 + B05 + selected Task C + BasicModel (reused D00 OOF) | 0.837973 | 1.083598 | +0.035170 | component_helpful | 9.449 |
<!-- /TABLE:pipe_ablation -->

---

## 7. Temporal Holdout Evaluation `T1–9 → T10–12` (`DIAGNOSTIC`, `profile=full`)

<!-- TABLE:temporal_eval KIND:csv_generic SOURCE:results/temporal_eval.csv -->
| slice | train_months | val_months | rmsle_masked | rmsle_all_rows | n_tr_kept | n_va | label |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| ALL_METERS_POOLED | 1-9 | 10-12 | 1.032539 | 1.032539 | 14,639,130 | 5,163,192 | DIAGNOSTIC |
| METER_0_CONTRACT_REF | 1-9 | 10-12 | 0.591731 | 0.591731 | 8,634,159 | 3,060,976 | DIAGNOSTIC |
| METER_1 | 1-9 | 10-12 | 1.390007 | 1.390007 | 3,072,156 | 1,081,665 | DIAGNOSTIC |
| METER_2 | 1-9 | 10-12 | 1.449256 | 1.449256 | 1,990,871 | 701,454 | DIAGNOSTIC |
| METER_3 | 1-9 | 10-12 | 1.650888 | 1.650888 | 941,944 | 319,097 | DIAGNOSTIC |
<!-- /TABLE:temporal_eval -->

---

## 8. Error Analysis Summary (`profile=full`)


### Error Breakdown — By Meter

<!-- TABLE:error_by_meter KIND:csv_generic SOURCE:results/error_by_meter.csv -->
| meter | n_rows | rmsle | mae_log | bias_log | mean_y_log | mean_pred_log |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 11,712,350 | 0.483660 | 0.220587 | 0.009331 | 4.094708 | 4.104038 |
| 1.0 | 4,182,440 | 1.034224 | 0.506140 | 0.046725 | 4.246052 | 4.292777 |
| 2.0 | 2,708,713 | 1.133342 | 0.598746 | 0.005779 | 5.123080 | 5.128859 |
| 3.0 | 1,264,037 | 1.292546 | 0.740912 | 0.008357 | 3.324528 | 3.332886 |
<!-- /TABLE:error_by_meter -->


### Error Breakdown — By Site

<!-- TABLE:error_by_site KIND:csv_generic SOURCE:results/error_by_site.csv -->
| site_id | n_rows | rmsle | mae_log | bias_log | mean_y_log | mean_pred_log |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 728,102 | 0.732269 | 0.296105 | 0.008676 | 5.566362 | 5.575038 |
| 1.0 | 553,357 | 0.679237 | 0.318389 | 0.011896 | 4.110731 | 4.122627 |
| 2.0 | 2,530,312 | 0.642807 | 0.325279 | 0.001001 | 3.945811 | 3.946813 |
| 3.0 | 2,370,097 | 0.325253 | 0.201779 | -0.003584 | 3.848587 | 3.845003 |
| 4.0 | 746,746 | 0.224287 | 0.138752 | 0.005412 | 4.067903 | 4.073315 |
| 5.0 | 781,776 | 0.568258 | 0.336626 | 0.028254 | 2.574562 | 2.602817 |
| 6.0 | 668,133 | 0.964110 | 0.442700 | 0.009467 | 3.989525 | 3.998992 |
| 7.0 | 366,681 | 1.093871 | 0.534327 | 0.006741 | 4.963360 | 4.970101 |
| 8.0 | 567,915 | 0.456878 | 0.265166 | -0.005577 | 2.632635 | 2.627057 |
| 9.0 | 2,679,323 | 1.009193 | 0.434455 | 0.098127 | 4.510631 | 4.608758 |
| 10.0 | 411,407 | 1.052611 | 0.495735 | 0.008589 | 3.260239 | 3.268829 |
| 11.0 | 119,459 | 0.776346 | 0.385150 | 0.038085 | 3.643650 | 3.681735 |
| 12.0 | 315,909 | 0.441064 | 0.244807 | 0.008054 | 3.972578 | 3.980632 |
| 13.0 | 2,711,763 | 0.703730 | 0.345265 | -0.011314 | 4.602397 | 4.591083 |
| 14.0 | 2,501,506 | 1.293804 | 0.661697 | 0.021685 | 4.807824 | 4.829508 |
| 15.0 | 1,815,054 | 0.548348 | 0.261069 | -0.002686 | 4.246781 | 4.244095 |
<!-- /TABLE:error_by_site -->


### Error Breakdown — By Primary Use

<!-- TABLE:error_by_primary_use KIND:csv_generic SOURCE:results/error_by_primary_use.csv -->
| primary_use | n_rows | rmsle | mae_log | bias_log | mean_y_log | mean_pred_log |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Technology/science | 77,627 | 1.069382 | 0.447576 | 0.016486 | 4.059466 | 4.075951 |
| Healthcare | 398,527 | 0.973786 | 0.449185 | -0.027359 | 4.877423 | 4.850064 |
| Entertainment/public assembly | 2,248,045 | 0.890698 | 0.424987 | 0.023344 | 3.742388 | 3.765733 |
| Services | 96,519 | 0.870646 | 0.345691 | 0.036156 | 4.647819 | 4.683975 |
| Office | 4,315,554 | 0.835262 | 0.392069 | 0.010407 | 4.206473 | 4.216879 |
| Food sales and service | 114,090 | 0.825814 | 0.454495 | 0.023512 | 4.512829 | 4.536341 |
| Education | 8,067,377 | 0.810974 | 0.361669 | 0.022302 | 4.430284 | 4.452586 |
| Lodging/residential | 2,055,045 | 0.721139 | 0.325719 | 0.025494 | 4.174056 | 4.199551 |
| Public services | 1,662,826 | 0.694001 | 0.298836 | 0.003784 | 3.982834 | 3.986619 |
| Retail | 92,354 | 0.683521 | 0.360109 | 0.020855 | 3.761983 | 3.782838 |
| Other | 226,714 | 0.620561 | 0.331089 | -0.005039 | 3.021488 | 3.016450 |
| Manufacturing/industrial | 125,713 | 0.544463 | 0.312912 | -0.016473 | 4.488567 | 4.472095 |
| Utility | 56,203 | 0.425377 | 0.224460 | 0.001895 | 5.344879 | 5.346773 |
| Warehouse/storage | 111,861 | 0.408347 | 0.247475 | 0.001577 | 3.209039 | 3.210617 |
| Religious worship | 32,361 | 0.318045 | 0.245297 | 0.018581 | 1.629733 | 1.648314 |
| Parking | 186,724 | 0.305556 | 0.174624 | -0.006481 | 4.058709 | 4.052229 |
<!-- /TABLE:error_by_primary_use -->


### Error Breakdown — By Month

<!-- TABLE:error_by_month KIND:csv_generic SOURCE:results/error_by_month.csv -->
| month | n_rows | rmsle | mae_log | bias_log | mean_y_log | mean_pred_log |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 1,632,419 | 0.822841 | 0.383477 | 0.028982 | 4.129342 | 4.158324 |
| 2.0 | 1,423,333 | 0.706455 | 0.310516 | -0.004814 | 4.179034 | 4.174220 |
| 3.0 | 1,498,658 | 0.714575 | 0.341496 | 0.002924 | 4.154222 | 4.157146 |
| 4.0 | 1,611,963 | 0.711587 | 0.328496 | -0.005152 | 4.169814 | 4.164662 |
| 5.0 | 1,694,000 | 0.786083 | 0.398385 | 0.007261 | 4.186251 | 4.193512 |
| 6.0 | 1,689,252 | 0.719414 | 0.333046 | -0.018401 | 4.287307 | 4.268907 |
| 7.0 | 1,739,087 | 0.905327 | 0.365508 | 0.074983 | 4.267347 | 4.342330 |
| 8.0 | 1,721,185 | 0.796056 | 0.331603 | 0.014644 | 4.358847 | 4.373490 |
| 9.0 | 1,694,451 | 0.800813 | 0.396798 | -0.079969 | 4.340927 | 4.260958 |
| 10.0 | 1,747,349 | 1.063456 | 0.459679 | 0.133783 | 4.101179 | 4.234962 |
| 11.0 | 1,689,024 | 0.724739 | 0.353293 | 0.014238 | 4.230790 | 4.245028 |
| 12.0 | 1,726,819 | 0.768672 | 0.366820 | 0.020418 | 4.189995 | 4.210413 |
<!-- /TABLE:error_by_month -->

---

## 9. Submission Validation Summary (`profile=full`)

> Status: **NOT RUN** — no prediction/submission manifest found. Kaggle upload status: **`NOT SUBMITTED`** (`DEC-010`).

---

## 10. Report Figure Inventory (`reports/figures/`)

| figure | status | bytes | dimensions_px | color | dpi |
| --- | --- | ---: | ---: | --- | --- |
| `P_pipeline_architecture.png` | OK | 331,588 | 1855×793 | RGBA | 150×150 |
| `E_missingness_metadata_weather.png` | OK | 180,393 | 2059×1018 | RGBA | 150×150 |
| `E_timezone_alignment.png` | OK | 357,222 | 1978×824 | RGBA | 150×150 |
| `E_site0_and_seasonal_zeros.png` | OK | 253,232 | 1873×796 | RGBA | 150×150 |
| `C_feature_ablation.png` | OK | 159,542 | 2030×796 | RGBA | 150×150 |
| `D_model_ablation.png` | OK | 143,345 | 2007×782 | RGBA | 150×150 |
| `P_pipeline_ablation.png` | OK | 95,112 | 1754×769 | RGBA | 150×150 |
| `P_meter_fold_heatmap.png` | OK | 172,534 | 1836×1083 | RGBA | 150×150 |
| `P_ensemble_weights.png` | OK | 123,040 | 1798×866 | RGBA | 150×150 |
| `P_feature_importance.png` | OK | 85,925 | 1390×860 | RGBA | 150×150 |
| `P_error_analysis_residuals.png` | OK | 271,473 | 1879×1410 | RGBA | 150×150 |
