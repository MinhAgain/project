# Wave 0 Environment & Scaffold Setup (`W0-ENV`)

- **Task ID**: `W0-ENV` | **Role**: `data-eng` | **Gate**: `G0` | **Dependencies**: `W0-DATA` (`#6`)
- **Workspace**: `<REPO_ROOT>`
- **Virtualenv**: `<REPO_ROOT>/.venv` (`CPython 3.12.4`, `arm64`, isolated)
- **Dependency specs**: [`requirements.txt`](../../../requirements.txt) · [`requirements-lock.txt`](../../../requirements-lock.txt) (`88` frozen packages including `pip==26.3`)
- **Constraint check**: No `git init` executed; `ashrae-energy-prediction (2)/`, `task_A/`, `task_B/`, root `.md` docs, and `.docx` untouched.

---

## 1. OpenMP (`libomp`) Installation

- **Command**: `/opt/homebrew/bin/brew install libomp`
- **Status**: **INSTALLED** — `libomp 23.1.7` (`arm64_tahoe` bottle poured to `/opt/homebrew/Cellar/libomp/23.1.7`, keg-only symlinked at `/opt/homebrew/opt/libomp`).
- **Binary verification**: `/opt/homebrew/opt/libomp/lib/libomp.dylib` (`725,984` bytes) — `Mach-O 64-bit dynamically linked shared library arm64`.
- **LightGBM runtime linkage (`otool -L` / `otool -l` / `lsof`)**:
  - `lib_lightgbm.dylib` references `@rpath/libomp.dylib` with `LC_RPATH = /opt/homebrew/opt/libomp/lib`.
  - Confirmed loaded in live Python process via `lsof`: `/opt/homebrew/Cellar/libomp/23.1.7/lib/libomp.dylib`.
  - Note: `scikit-learn` also loads its vendored `.venv/lib/python3.12/site-packages/sklearn/.dylibs/libomp.dylib`; both coexisted without conflict during multi-threaded smoke testing.

---

## 2. Virtual Environment Creation

- **Command**: `/opt/homebrew/bin/uv venv .venv --python /opt/anaconda3/bin/python3 --seed`
- **Interpreter**: `3.12.4 | packaged by Anaconda, Inc. | (main, Jun 18 2024, 10:07:17) [Clang 14.0.6 ]`
- **Architecture**: `arm64` (`macOS 26.0.1`)
- **`.venv/pyvenv.cfg`**:
  ```ini
  home = /opt/anaconda3/bin
  implementation = CPython
  uv = 0.13.10
  version_info = 3.12.4
  include-system-site-packages = false
  seed = true
  ```

---

## 3. Package Installation & ABI Fix Log

1. Initial install via `uv pip install` resolved 84 packages (`numpy==1.26.4`, `pandas==2.2.3`, `scikit-learn==1.5.2`, `lightgbm==4.7.0`, `catboost==1.2.10`, `optuna==5.1.0`, `pyarrow==26.0.1`, etc.), plus optional **`python-pptx==1.0.2`** (`+ lxml==6.2.1`, `+ xlsxwriter==3.3.5`).
2. **Caught ABI failure on first smoke run**: `pyarrow==26.0.1` omitted a `numpy>=2` constraint in wheel metadata and raised at import:
   ```text
   ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4
   ```
3. **Fix**: Downgraded `pyarrow` to `19.0.1` and pinned **`pyarrow>=17,<20`** in `requirements.txt` (compatible with `numpy>=1.26,<2`). Re-ran full smoke test suite and `pip check` (`No broken requirements found.`).

### Key Installed Package Versions

| Package | Version | Notes |
|---|---:|---|
| `numpy` | `1.26.4` | Pinned `<2` |
| `pandas` | `2.2.3` | Pinned `>=2.2,<2.3` |
| `scipy` | `1.17.1` | — |
| `scikit-learn` | `1.5.2` | Pinned `>=1.4,<1.6` |
| `lightgbm` | `4.7.0` | Linked to Homebrew `libomp 23.1.7` |
| `catboost` | `1.2.10` | — |
| `optuna` | `5.1.0` | SQLite storage via `sqlalchemy==2.1.10` |
| `pyarrow` | `19.0.1` | Pinned `<20` for NumPy 1.26 ABI |
| `matplotlib` | `3.11.2` | Font cache warmed; verified `Agg` backend |
| `seaborn` | `0.13.2` | — |
| `joblib` | `1.6.0` | — |
| `pytest` | `9.2.0` | — |
| `psutil` | `7.2.2` | — |
| `pyyaml` | `6.0.4` | — |
| `holidays` | `0.110` | — |
| `nbformat` | `5.11.1` | — |
| `nbconvert` | `7.17.2` | — |
| `ipykernel` | `7.4.0` | — |
| `python-pptx` | `1.0.2` | **Optional — installed cleanly** |
| `tqdm` | `4.70.1` | Transitive dependency |

---

## 4. Smoke Test Verification Output (`.venv/bin/python`, 20 rows, seed 42)

All **10/10** runtime smoke checks and `pip check` passed (`exit 0`):

```text
python: 3.12.4 (<REPO_ROOT>/.venv/bin/python)
machine: arm64
macos: 26.0.1
SMOKE scipy.stats.pearsonr: PASS (r=-0.6603)
SMOKE LGBMRegressor: PASS (pred range [0.7032, 2.4730])
SMOKE CatBoostRegressor: PASS (pred range [0.2753, 3.0786])
SMOKE Ridge: PASS (pred range [0.1301, 2.7309])
SMOKE IterativeImputer: PASS (imputed [0,1]=-0.0676, [5,3]=0.1597)
SMOKE Optuna SQLite: PASS (n_trials=5, best=0.020348)
SMOKE PyArrow Parquet round-trip: PASS (shape=(20, 4), bytes=3611)
SMOKE Matplotlib/Seaborn Agg: PASS (bytes=10649)
SMOKE python-pptx: PASS (bytes=28213)
SMOKE holidays('US', 2016): PASS (count=11, sample=[(datetime.date(2016, 1, 1), "New Year's Day"), (datetime.date(2016, 1, 18), 'Martin Luther King Jr. Day')])
SMOKE yaml/nbformat/psutil: PASS (rss=371.4 MiB)
ALL_SMOKE_TESTS=PASS
No broken requirements found.
pytest 9.2.0
```

---

## 5. Directory Scaffold (Master Prompt §4)

Created directories (empty where owned by downstream waves; existing `logs/workers/*` preserved):

- `configs/`
- `data/raw/`, `data/processed/`, `data/cache/`
- `src/`
- `scripts/`
- `tests/`
- `notebooks/`
- `artifacts/models/`, `artifacts/preprocessors/`, `artifacts/manifests/`
- `results/historical/`
- `reports/figures/`
- `outputs/`
- `logs/`
- `archive/`

---

## 6. Relative Symlinks in `data/raw/`

All 6 symlinks verified relative, non-broken, `os.path.samefile()` matching originals, with exact byte sizes matching `W0-DATA`:

| Symlink | Target | Verified Bytes |
|---|---|---:|
| `data/raw/building_metadata.csv` | `../../ashrae-energy-prediction (2)/building_metadata.csv` | `45,527` |
| `data/raw/weather_train.csv` | `../../ashrae-energy-prediction (2)/weather_train.csv` | `7,450,075` |
| `data/raw/weather_test.csv` | `../../ashrae-energy-prediction (2)/weather_test.csv` | `14,787,908` |
| `data/raw/train.csv` | `../../ashrae-energy-prediction (2)/train.csv` | `678,616,640` |
| `data/raw/test.csv` | `../../ashrae-energy-prediction (2)/test.csv` | `1,462,461,085` |
| `data/raw/sample_submission.csv` | `../../ashrae-energy-prediction (2)/sample_submission.csv` | `447,562,511` |

---

## 7. Historical Reference Copies in `results/historical/`

Copied via `cp -p` (originals untouched) and marked read-only (`chmod 444`) to prevent accidental overwrite. All 4 verified byte-identical via `cmp -s` and SHA-256:

| Source (Untouched) | Copy (`mode 0444`) | Bytes | SHA-256 |
|---|---|---:|---|
| `task_A/results/ablation_A.csv` | `results/historical/ablation_A_historical.csv` | `1,151` | `68bb46e5a6850ac25d14202d316cfa8c606dba4ace55ddefd6775e9f558fca13` |
| `task_B/results/ablation_B.csv` | `results/historical/ablation_B_historical.csv` | `1,128` | `e007e42d29357d3c629eb5c0eccab0c050ac818397c629aa68d7846754974452` |
| `task_A/reports/task_A.md` | `results/historical/task_A_historical.md` | `21,094` | `5c11efd5a344c6d7494d1a6c9ac2ad7f126924641f40fa5200658b2939db47ef` |
| `task_B/reports/task_B.md` | `results/historical/task_B_historical.md` | `19,862` | `f4d673b89068df5399888bc374a949950ee2c911e6f079d048b3183fe0cbff4a` |
