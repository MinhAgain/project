# Contributing Guide — ASHRAE Great Energy Predictor III

This guide defines the repository conventions, branch workflow, protected files, verification steps, and hygiene rules for collaborative contributions to the course repository (`https://github.com/MinhAgain/project.git`).

---

## 1. Source-of-Truth Hierarchy

When resolving interface, evaluation, or governance questions, follow this order of precedence:

1. `PROJECT_CONTRACT.md` (v1.0) — shared interfaces, CV splits, `eval_mask`, RMSLE metric, and acceptance policy.
2. `DECISIONS.md` — recorded architecture, modeling, evaluation, and integration decisions.
3. `docs/YUHMAD-BRANCH-PROVENANCE.md` — provenance, Strategy G2 snapshot integration rules, attribution ledger, and sanitized-copy record for branch `yuhmad`.

Any cross-module interface change must be discussed and recorded in `DECISIONS.md` before modifying implementation files.

---

## 2. Branch & Pull Request Workflow

- **`main`** is the official upstream group repository branch (baseline commit `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63`). **Do not force-push or rewrite `main`.**
- **`yuhmad`** is a non-replacing, proposed improved integration branch branched from official `main` (`6c91f1f8`) for team review (see `DEC-P10-01` in `docs/YUHMAD-BRANCH-PROVENANCE.md`). It does not override `main`; the repository owner (`MinhAgain`) and group retain full discretion to inspect, test, open or review a Pull Request, merge fully or selectively, request changes, or decline it.
- **New work and future experiments** (e.g., `v2.0` GPU CatBoost runs, cyclical-only calendar sensitivity studies, masked early stopping) should start on a descriptive feature branch (such as `exp/<short-topic>` or `fix/<short-topic>`) and be proposed via Pull Request with:
  - A concise summary of motivation, files touched, and affected experiment IDs.
  - Exact verification commands run and their observed results.
  - Confirmation that no protected or ignored artifacts were altered or staged.

---

## 3. Read-Only & Protected Paths

Do **not** modify, delete, or add files inside the following protected paths unless explicitly noted:

| Path | Protection Rule |
|---|---|
| `PROJECT_CONTRACT.md` | Shared v1.0 contract (byte-identical to upstream `main`). Read-only. |
| `src/config.py`, `src/common.py` | Verbatim contract modules (`DEC-003`). No edits without a formal `DECISIONS.md` amendment, diff review, and numerical parity test against reference CV. |
| `results/historical/` | Four original read-only (`0o444`) Task A/B baseline records (`ablation_A_historical.csv`, `ablation_B_historical.csv`, `task_A_historical.md`, `task_B_historical.md`). Never edit, chmod, or add files here. |
| `archive/group_upstream/` | Verbatim 32-file snapshot of differing/unique files from upstream `main` (`6c91f1f8`). Strictly read-only reference archive; never import from `archive/` in active `src/` or `scripts/`. |
| `archive/group_upstream_taskC_v1/` | Verbatim 8-file snapshot of `ManhHaHuy06`'s historical Task C commit (`070fa41c`). Strictly read-only reference archive; never import from `archive/`. |
| `src/*.py` (canonical modules) | Any byte edit to `src/{cleaning,common,config,data,evaluation,features,models,pipeline,utils}.py` changes `pipeline_code_fingerprint` and invalidates cached features, serialized models/preprocessors, and compatibility with existing manifests. Do not edit `src/*.py` during documentation-only or post-hoc packaging changes. |

Also note that `scripts/prepare.py`, `scripts/task_A.py`, `scripts/task_B.py`, and `scripts/task_C.py` are hashed in experiment/cache manifest `extra_files`; avoid incidental edits unless intentionally rerunning and regenerating their corresponding manifests.

---

## 4. Scientific & Engineering Standards

1. **Per-meter native-unit modeling:** Train separately per `meter` in `{0, 1, 2, 3}` on `y_log = np.log1p(meter_reading)`, predict in log space, and invert via `np.clip(np.expm1(pred_log), 0, None)`. Preserve Site 0 electric readings in native `kBTU` (convert via `× 0.293071` only inside explicitly labeled exploratory visualizations).
2. **Fixed reference CV & evaluation mask:** Use `SEED = 42`, `N_FOLDS = 4`, and `fold_id = (month - 1) % 4` (`F0={1,5,9}`, `F1={2,6,10}`, `F2={3,7,11}`, `F3={4,8,12}`). Exclude **only** `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21")` via `eval_mask`. Never drop validation or test rows. Report pooled masked RMSLE, all-rows RMSLE, per-meter RMSLE, and per-fold RMSLE (never substitute the arithmetic mean of fold RMSLEs for pooled RMSLE).
3. **Zero target leakage:**
   - Fit and apply row cleaning strictly on outer training folds.
   - Fit target-derived statistics strictly inside outer training folds using inner time-block cross-fitting (no `total - block` subtraction that risks floating-point cancellation).
   - Never use target lags and never infer training vs. inference mode from `"meter_reading" in df.columns`.
   - Keep Task C rolling weather features strictly trailing (`center=False`, computed per `site_id` on the continuous hourly timeline before test inference chunking). Document the transductive bidirectional interpolation assumption inherited from Task A weather alignment.
4. **Controlled ablations & ID discipline:**
   - Gate one controlled factor/group change at a time against an explicit reference under `DEC-004` (`delta_rmsle < 0` and at least `3/4` meters with `delta_meter <= 0.0`), while recording the transparency flag `significant_0005` (`|delta_rmsle| >= 0.0005`).
   - Avoid reusing colliding IDs when reporting across branches. Use `GRP0-*` (upstream `070fa41c`), `GRP-*` (upstream `6c91f1f8`), `AG-*` (`yuhmad` candidate derived from `4f00d556`), and `SYN-*` (or another distinct prefix) for future joint experiments. See `archive/README.md` for the full 14-ID collision table.
5. **Honest metric & CLI conventions:**
   - Label evaluation regimes explicitly (`reference_cv`, `selection_cv`, `selection_cv_cross_fitted_weights`, `Conditional LOCO`, and `DIAGNOSTIC` temporal holdout). Do not describe outer-validation early-stopped or post-hoc pruned cross-fitted blends as independent nested CV.
   - Record unrun or unavailable metrics as JSON `null` (or blank / `—` in tables), never `0`.
   - Never silently replace `NaN` or `inf` predictions with `0`; raise `ValueError`.
   - Pass explicit CLI flags during execution/reproduction:
     - `scripts/predict.py` requires `--profile` (`DEC-P09-04`). Running with `--validate-only` is read-only by default (does not overwrite `artifacts/manifests/submission_<profile>.json`); supply `--write-validation-report <new_path>` pointing to a non-existing, non-manifest path to persist a JSON validation check.
     - `scripts/evaluate.py` keeps default `--weight-prune-threshold 0.0` (`DEC-P09-06`); pass `--weight-prune-threshold 0.005` explicitly when reproducing `AG-D06` (`DEC-022`).
   - Keep Kaggle submission status marked `NOT SUBMITTED` unless a team member explicitly uploads a file manually and records official verification evidence.
6. **Memory-safe & thread-capped execution:** Never load the full 41,697,600-row `test.csv` into RAM at once (use chunked inference of `1,000,000` rows, max `2,000,000`). Avoid nested parallelism across folds, tuning trials, and multithreaded tree learners.

---

## 5. Verification Checklist

Run targeted checks from `<REPO_ROOT>` with single-threaded / bounded BLAS settings and a headless Matplotlib backend before opening a Pull Request:

```bash
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg

# 1. Verify Python syntax for any modified script/module
python -m py_compile src/*.py scripts/*.py

# 2. Run the automated unit, contract-parity, leakage, and CLI test suite
python -m pytest -q

# 3. Verify report tables, figures, and cross-file numerical consistency
python -m scripts.generate_report --profile full --check-consistency --threads 1

# 4. Inspect staged/working changes and confirm historical files are untouched (mode 0444)
git status --short
ls -la results/historical/
```

Recreate virtual environments locally from `requirements.txt` or `requirements-lock.txt`; do not move or share `.venv/` directories across machines or renamed paths.

---

## 6. Data, Artifact, Privacy & Repository Hygiene

Never commit any of the following (enforced by `.gitignore`):

- **Raw Kaggle data & duplicate source folders:** `data/raw/`, `ashrae-energy-prediction (2)/`, `task_A/`, `task_B/`.
- **Caches & heavy binaries:** `data/processed/`, `data/cache/`, `artifacts/models/`, `artifacts/preprocessors/`, `results/oof/`, `*.parquet`, `*.feather`, `*.npy`, `*.npz`, `*.joblib`, `*.pkl`, `*.pickle`, `*.cbm`, `*.lgb`, `*.db`, `*.sqlite*`, `*.h5`, `*.hdf5`.
- **Large outputs & archive bundles:** `outputs/*.csv`, `outputs/*.csv.gz`, `outputs/*.parquet`, `submission.csv`, `*.zip`, `*.tar.gz`, `*.tgz`.
- **Environments, temp files & runtime logs:** `.venv/`, `venv/`, `env/`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, `.DS_Store`, `Thumbs.db`, `.vscode/`, `catboost_info/`, `logs/.heavy_job.lock`, `logs/**/*.log`.
- **Secrets & credentials:** `.env`, `.env.*`, `kaggle.json`, `*.pem`, `*.key`, API keys, bearer tokens, or cloud credentials.
- **Personal data, private notes & internal tooling prompts:**
  - Do not commit absolute personal filesystem paths; use placeholders such as `<REPO_ROOT>`, `<HOME>`, and `<LOCAL_SCRATCH>`.
  - Do not commit personal machine hostnames (use `<LOCAL_HOST>`), private email addresses, or unredacted private team notes / chat exports (`*.docx`).
  - Do not commit internal AI orchestration handbooks, agent-swarm prompts, or scratch session traces.

Tracked evidence directories include `src/`, `scripts/`, `tests/`, `configs/*.yaml`, `results/*.csv`, `results/*.json`, `results/historical/`, `artifacts/manifests/*.json`, `reports/`, `notebooks/*.ipynb`, `logs/workers/`, `archive/`, `docs/`, root documentation, and `requirements*.txt`. Avoid adding blanket `*.csv` or `logs/` ignore rules that would hide these tracked artifacts.

---

## 7. Attribution & Academic Integrity

- Credit collaborators accurately using Git-verified contributor handles (`MinhAgain`, `ManhHaHuy06`, `yuhmad`) and confirmed course-roster details once approved by the team (`DEC-P09-07`).
- Never fabricate author names, student IDs, metrics, runtimes, citations, plots, or leaderboard scores.
- Preserve existing teammate work transparently in Git history and `archive/` rather than erasing prior contributions.
