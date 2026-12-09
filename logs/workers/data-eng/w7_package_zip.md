# Wave 7 Review Package Build & Verification (`W7-PACKAGE-ZIP`)

- **Task ID**: `W7-PACKAGE-ZIP` | **Role**: `data-eng` | **Gate**: `G11` | **Resource class**: `LIGHT`
- **Dependencies**: `#76` (G7–G9 PASS), `#80`, `#81`
- **Constraint check**: Built atomically via `.ASHRAE-GEPIII-v1.0.0-Review.zip.tmp.<pid>` + `os.replace()` (zero `.tmp.*` leftovers). Zero modifications to any source, config, test, report, result, manifest, original, or raw file. *(This summary log itself is written locally immediately after packaging to avoid circular SHA-256 self-reference.)*

---

## 1. Archive Summary & Integrity Verification

| Property | Value |
|---|---|
| Archive path | `<REPO_ROOT>/ASHRAE-GEPIII-v1.0.0-Review.zip` |
| Root prefix | `ASHRAE-GEPIII-v1.0.0-Review/` (sorted deterministic POSIX arcnames) |
| Compression | `zipfile.ZIP_DEFLATED` (`compresslevel=6`) |
| Member count | **`240`** regular files (`0` duplicates, `0` symlinks, `0` directory traversals) |
| Compressed archive size | **`10,728,494` bytes** (**`10.2315 MiB`**; deflate payload `10,680,716` B + ZIP headers `47,778` B) |
| Uncompressed total size | **`13,586,911` bytes** (**`12.9575 MiB`**) |
| Compression savings | **`21.04%`** (`1.266×`; note `9.19 MiB` / `71%` consists of pre-compressed PNG/PPTX assets; code/JSON/CSV compress `~73–76%`) |
| SHA-256 (`shasum -a 256` & `hashlib`) | `decbe95ac58fbe6ff09a7a6b989b3020327f04f2771d856d8185b97562d7e4cf` |
| CRC32 integrity (`ZipFile.testzip()`) | **`None` (`PASS` — 240/240 members verified)** |
| Largest uncompressed member | `reports/presentation.pptx` — **`2,097,136` bytes (`2.0000 MiB`)** (`< 5.0 MiB` cap **PASS**) |
| Git ignore verification (`git check-ignore -v`) | `.gitignore:49:*.zip	ASHRAE-GEPIII-v1.0.0-Review.zip` (**PASS**) |

---

## 2. Category Breakdown (`240` Members)

| Category | Files | Uncompressed (B) | Compressed Payload (B) | Savings (%) |
|---|---:|---:|---:|---:|
| Root docs & specs | 10 | `138,268` | `59,856` | `56.7%` |
| Configs (`configs/*.yaml`) | 3 | `5,722` | `2,776` | `51.5%` |
| Source (`src/*.py`) | 10 | `384,899` | `93,266` | `75.8%` |
| Scripts (`scripts/*.py`) | 11 | `365,880` | `95,045` | `74.0%` |
| Tests (`tests/*.py`) | 8 | `170,785` | `45,825` | `73.2%` |
| Notebooks (`notebooks/*.ipynb`) | 2 | `1,214,583` | `837,075` | `31.1%` |
| Reports Markdown (`reports/*.md`) | 9 | `336,943` | `130,839` | `61.2%` |
| Presentation (`reports/presentation.pptx`) | 1 | `2,097,136` | `2,084,691` | `0.6%` |
| Report Figures (`reports/figures/*.png`) | 22 | `7,088,257` | `6,787,693` | `4.2%` |
| Results (`results/*.{csv,json}`) | 42 | `360,127` | `85,871` | `76.2%` |
| Historical Results (`results/historical/*`) | 4 | `43,235` | `16,735` | `61.3%` |
| Manifests (`artifacts/manifests/*.json`) | 73 | `674,220` | `186,574` | `72.3%` |
| Worker Logs MD (`logs/workers/**/*.md`) | 35 | `432,430` | `190,200` | `56.0%` |
| Worker Logs JSON (`wave0_*`) | 2 | `154,759` | `24,272` | `84.3%` |
| Original Task A (`task_A/`, non-PNG) | 4 | `56,883` | `19,409` | `65.9%` |
| Original Task B (`task_B/`, non-PNG) | 4 | `62,784` | `20,589` | `67.2%` |
| **Total** | **240** | **`13,586,911`** | **`10,680,716`** | **`21.4%` payload (`21.04%` incl. ZIP headers)** |

### Included `reports/*.md` (9 files)
- `reports/_generated_tables.md`
- `reports/artifact_inventory.md`
- `reports/defense_guide.md`
- `reports/final_report.md`
- `reports/presentation.md`
- `reports/task_A.md`, `reports/task_B.md`, `reports/task_C.md`, `reports/task_D.md`

### Included QA Audit & Sign-Off Reports (10 files in `logs/workers/qa-verifier/`)
- `wave0_contract_qa_audit.md`
- `w1_g0_ab_models_audit.md`
- `w1_g1_signoff.md`
- `w2_g2_signoff.md`
- `w2_g3_leakage_audit.md`
- `w3_g4_signoff.md`
- `w4_g5_g6_signoff.md`
- `w4_tune_audit.md`
- `w6_g7_g8_g9_qualification.md`
- `w6_pipeline_code_audit.md`

---

## 3. Top-10 Largest Members (Uncompressed)

| # | Relative Path (`ASHRAE-GEPIII-v1.0.0-Review/...`) | Uncompressed (B) | Uncompressed (MiB) | Compressed (B) |
|---:|---|---:|---:|---:|
| 1 | `reports/presentation.pptx` | `2,097,136` | `2.0000` | `2,084,691` |
| 2 | `reports/figures/B_before_after_heatmap.png` | `1,825,873` | `1.7413` | `1,770,455` |
| 3 | `reports/figures/B_eda_heatmap_meter0.png` | `812,169` | `0.7745` | `808,946` |
| 4 | `notebooks/01_eda.ipynb` | `755,770` | `0.7208` | `539,083` |
| 5 | `reports/figures/B_eda_heatmap_meter1.png` | `525,363` | `0.5010` | `510,580` |
| 6 | `notebooks/02_results_demo.ipynb` | `458,813` | `0.4376` | `297,992` |
| 7 | `reports/figures/E_timezone_alignment.png` | `357,222` | `0.3407` | `349,072` |
| 8 | `reports/figures/P_pipeline_architecture.png` | `331,588` | `0.3162` | `326,022` |
| 9 | `reports/figures/A_timezone_alignment.png` | `327,663` | `0.3125` | `320,041` |
| 10 | `reports/figures/B_eda_heatmap_meter2.png` | `325,909` | `0.3108` | `314,520` |

---

## 4. Automated Exclusion Assertions (`ALL PASS — 0 Matches`)

- **Forbidden directories/prefixes**: `ashrae-energy-prediction (2)/`, `data/`, `.venv/`, `venv/`, `artifacts/models/`, `artifacts/preprocessors/`, `outputs/`, `.git/`, `catboost_info/`, `archive/`, duplicate `task_A/reports/figures/`, duplicate `task_B/reports/figures/`.
- **Forbidden path segments / filenames**: `__pycache__`, `.pytest_cache`, `.ipynb_checkpoints`, `.DS_Store`, `.heavy_job.lock`, `kaggle.json`, `.env`, `.env.*`, `*.tmp.*`.
- **Forbidden extensions**: `.parquet`, `.npy`, `.npz`, `.pkl`, `.joblib`, `.artifact`, `.cbm`, `.lgb`, `.db`, `.sqlite`, `.sqlite3`, `.zip`, `.tmp`, `.pyc`, `.pem`, `.key`, `.env`, `.docx`.
- **Per-member size limit**: `0` members `>= 5 MiB` (`5,242,880` B); max is `2,097,136` B (`2.0000 MiB`).
- **Path hygiene**: `0` backslashes, `0` absolute paths, `0` `..` segments, `0` empty segments, `0` duplicate arcnames, `100%` lexicographically sorted under `ASHRAE-GEPIII-v1.0.0-Review/`.
- **Unlisted files check**: `0` missed regular files across `configs/`, `src/`, `scripts/`, `tests/`, `notebooks/`, `reports/`, `results/`, `artifacts/manifests/`, and `logs/workers/`.
