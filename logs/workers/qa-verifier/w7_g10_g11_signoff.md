# W7-QA-SIGN-G10G11 — Final Independent Gate G10 & G11 Sign-Off Report (`qa-verifier`)

- **Task ID:** `W7-QA-SIGN-G10G11` (Board `#84`)
- **Role / Verifier:** `qa-verifier` (independent read-only audit; `OMP_NUM_THREADS=1`, `MPLBACKEND=Agg`, zero edits to deliverables or ZIP, zero PNG `read_file` calls)
- **Date:** `2026-12-09`
- **Dependencies:** `#75` (`02_results_demo.ipynb` + `README.md`), `#76` (`G7/G8/G9: PASS`), `#77` (`final_report.md`, `presentation.{md,pptx}`, `P_feature_importance.png`), `#80` (`README.md` sync), `#81` (`G7–G9` sync + `artifact_inventory.md`), `#83` (`ASHRAE-GEPIII-v1.0.0-Review.zip`)
- **Verifier Peak RSS:** `0.0867 GiB` (full G10+G11 audit script) | `0.199 GiB` (`generate_report --check-consistency`, `0.02s`)

---

## Executive Verdicts

| Gate | Scope | Verdict | Blocking Defects | Non-Blocking Notes |
|---|---|---|---:|---:|
| **Gate `G10`** | Academic reports (`task_{A..D}`, `final_report`), slides (`presentation.{md,pptx}`), `defense_guide.md`, `_generated_tables.md`, `22` PNGs, executed notebooks (`01_eda`, `02_results_demo`), `README.md` | **`PASS`** | **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM`) | `2 INFO` |
| **Gate `G11`** | `ASHRAE-GEPIII-v1.0.0-Review.zip` integrity, member inventory, disk byte-parity, zip-slip check, exclusions, secret scan, `reports/artifact_inventory.md`, `.gitignore`, lock check | **`PASS`** | **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM`) | `1 INFO` |

---

## 1. Gate `G10` — Academic Delivery Verification — **PASS**

### 1.1 Markdown Deliverables Inventory, Structure & Link Integrity (`10/10` Valid UTF-8)

| File | Lines | Bytes | `##` Sections | PNG Refs (Missing) | SHA-256 (prefix 12) | Status |
|---|---:|---:|---:|---:|---|---|
| `reports/task_A.md` | `262` | `39,885` | `7` (exact §6 template) | `6` (`0`) | `62593001a487` | PASS |
| `reports/task_B.md` | `276` | `34,399` | `7` (exact §6 template) | `7` (`0`) | `23df02038209` | PASS |
| `reports/task_C.md` | `210` | `33,635` | `7` (exact §6 template) | `1` (`0`) | `fac428ce24b3` | PASS |
| `reports/task_D.md` | `255` | `36,538` | `7` (exact §6 template) | `5` (`0`) | `cfb44bbca6c7` | PASS |
| `reports/final_report.md` | `390` | `53,191` | `14` (numbered §12) | `11` (`0`) | `e81790058c9b` | PASS |
| `reports/presentation.md` | `248` | `21,800` | `18` (`Slide 1..18` + `18` notes) | `11` (`0`) | `a423f2bbb36f` | PASS |
| `reports/defense_guide.md` | `299` | `64,244` | `10` (`36` Q&As `Q1–Q36 ≥ 30`) | `0` (`0`) | `5f1221ec30b7` | PASS |
| `reports/_generated_tables.md` | `344` | `28,199` | `10` | `0` (`0`) | `ff4a3ca48426` | PASS |
| `reports/artifact_inventory.md` | `246` | `25,052` | `9` (`43` unique SHA-256s) | `0` (`0`) | `7f14bf301ca3` | PASS |
| `README.md` | `233` | `24,138` | `8` | `0` (`0`) | `7681081d3e19` | PASS |

- **Task A–D contract §6 template (`4/4` exact headings):** `Vấn đề (kèm số liệu EDA)`, `Các phương án đã thử`, `Kết quả (bảng ablation)`, `Phương án chọn và lý do`, `Khác gì so với báo cáo khóa trước`, `Hạn chế, việc chưa làm`, `Đề xuất thay đổi hợp đồng`.
- **`final_report.md` (`14/14` numbered Master Prompt §12 sections):** `1. Tóm tắt (Abstract)` through `14. Tài liệu tham khảo`; neutral author slot preserved (no fabricated team/instructor names or Kaggle leaderboard scores); `G0–G9: PASS`; `NOT SUBMITTED`.
- **Placeholder / stale text scan (`TODO`, `TBD`, `PENDING_VERIFY`, `CHƯA CHẠY`, stale `G7–G9` pending, stale `22.99s` pytest, fabricated LB scores):**
  - `reports/presentation.md`: `0` hits.
  - `reports/final_report.md`: `0` true placeholders (1 case-insensitive match on L34 `"chưa chạy"` defines the §11 manifest policy: *"`null` cho chỉ số chưa chạy, không bao giờ ghi `0`"*).
  - `README.md`: `0` true placeholders (3 matches on L182, L186, L187 belong to §5.2's honest disclosure that monolithic `scripts.run_all --profile {full,standard}` was **not** run end-to-end vs the verified step-by-step full CLI commands).
- **Markdown image references:** `41/41` linked PNG paths exist on disk (`0` missing).

### 1.2 Cross-Document Headline Numeric Check
Verified 20 core tokens (`1.011990`, `1.006462`, `1.017312`, `0.947198`, `433,987`, `0.837973`, `0.811162`, `0.976574`, `1.087084`, `0.808523`, `0.897060`, `0.802803`, `0.801895`, `0.807435`, `0.816542`, `0.954249`, `1.032539`, `0.591731`, `41,697,600`, `NOT SUBMITTED`) + 2 full submission tokens (`796,110,351`, `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`):
- `reports/final_report.md`: **`20/20` core + `2/2` submission meta (`22/22`)**.
- `README.md`: **`20/20` core + `2/2` submission meta (`22/22`)**.
- `reports/presentation.md`: **`20/20` core + `1/2` submission meta** (`796,110,351` exact; SHA-256 displayed in slide-compact form `8e3f5ae3bffa...717a6b` at L210 — matching prefix/suffix).
- `reports/defense_guide.md`: **`18/20` core** (`NO_A` & `NO_C` cited as exact marginal deltas `+0.004631` and `+0.151446` vs `FINAL = 0.802803` at L230) + `0/2` submission meta (intentionally omitted & deferred to `final_report.md` per `#68` pre-`W5` assignment).

### 1.3 `reports/presentation.pptx` Verification — **PASS**
- **Size:** **`2,097,136` bytes (`2.0000 MiB`)** — exact match to `#81`.
- **SHA-256 (`shasum -a 256`):** **`6f3ec2f8773347544ca5074d1420efc36c8c98b395a92adddc07f141c408d5a9`** — exact match to `#81`.
- **ZIP CRC32 `testzip()`:** **`None` (PASS)**.
- **`python-pptx` structural audit:** `13.333 × 7.500 in` (`16:9` widescreen), **`18` slides**, **`11` picture shapes** (`11` `ppt/media/*`), **`13` native tables**, **`18/18` non-empty speaker notes**, **`0` stale `G7–G9` pending strings**.

### 1.4 Generated Tables & 22 Figures (`reports/figures/*.png`) — **PASS**
- **PNG `IHDR` header check (no image reads):** **`22/22` valid PNG signatures & `IHDR` chunks** (all `> 100×100 px`), total size **`7,088,257` bytes (`6.76 MiB`)**.
- **Read-only CLI consistency check** (`scripts/generate_report.py:1642-1643` verified read-only when `--check-consistency` is passed without `--tables-only` or `--figures-only`):
  ```bash
  OMP_NUM_THREADS=1 MPLBACKEND=Agg .venv/bin/python -m scripts.generate_report --profile full --check-consistency --threads 1
  ```
  - Output: **`[CHECK:PASS] blocks=18 cells=839 pngs=22 errors=0`** (`exit 0`, `0.02s`, `peak_rss=0.199 GiB`).
  - Confirmed `reports/_generated_tables.md` SHA-256 **unchanged** (`ff4a3ca484266497cec848689c5deda32fcf7784d3dbffb127ebccb732aa3ac1`).

### 1.5 Executed Notebooks (`nbformat` v4) — **PASS**
- `notebooks/01_eda.ipynb`: `nbformat 4.5`, `17` cells (`9` MD + `8` code), **`8/8` code cells executed** (`execution_count != null`), **`0` error tracebacks**, `5` inline PNG outputs, `755,770 B`.
- `notebooks/02_results_demo.ipynb`: `nbformat 4.5`, `15` cells (`8` MD + `7` code), **`7/7` code cells executed** (`execution_count != null`), **`0` error tracebacks**, `4` inline PNG outputs, `458,813 B`.

---

## 2. Gate `G11` — Review ZIP Integrity & Artifact Inventory — **PASS**

### 2.1 `ASHRAE-GEPIII-v1.0.0-Review.zip` Independent Verification
- **Compressed size (`stat -f "%z"`):** **`10,728,494` bytes (`10.2315 MiB`)** — exact match to `#83`.
- **Uncompressed total:** **`13,586,911` bytes (`12.9575 MiB`)** (compression ratio `1.266×`, `21.04%` saved).
- **Independent SHA-256 (`shasum -a 256`):** **`decbe95ac58fbe6ff09a7a6b989b3020327f04f2771d856d8185b97562d7e4cf`** — exact match to `#83`.
- **CRC32 `zipfile.testzip()`:** **`None` (`PASS` — `240/240` members)**.
- **Structural safety:** `240` regular files, `240` unique POSIX arcnames (all under `ASHRAE-GEPIII-v1.0.0-Review/`), **`0` duplicates**, **`0` symlinks**, **`0` zip-slip violations** (no leading `/`, `\`, or `..` traversal components).
- **Disk byte-for-byte parity:** **`240/240` archive members match current workspace files identically (`0` mismatches)**.
- **Max uncompressed member:** `reports/presentation.pptx` — **`2,097,136` bytes (`2.0000 MiB` `< 5 MiB` PASS)**.

| Category | Count | Verified Required Coverage |
|---|---:|---|
| `root_docs` | `10` | `.gitignore`, `AGENTS.md`, Master Prompt, `DECISIONS.md`, `MASTER_PLAN.md`, `PROGRESS.md`, `PROJECT_CONTRACT.md`, `README.md`, `requirements{,-lock}.txt` |
| `configs` | `3` | `configs/*.yaml` |
| `src` | `10` | `src/*.py` (incl. verbatim `config.py`, `common.py`, G3-verified `features.py`) |
| `scripts` | `11` | `scripts/*.py` |
| `tests` | `8` | `tests/*.py` (`118/118` pytest suite) |
| `notebooks` | `2` | `01_eda.ipynb`, `02_results_demo.ipynb` (both executed, `0` errors) |
| `reports/md` | `9` | `task_{A..D}.md`, `final_report.md`, `presentation.md`, `defense_guide.md`, `_generated_tables.md`, `artifact_inventory.md` |
| `reports/pptx` | `1` | `presentation.pptx` (`18` slides, `2,097,136 B`) |
| `reports/figures` | `22` | `11` generated + `11` historical PNGs (all valid IHDR) |
| `results` | `42` | `results/*.{csv,json}` |
| `results/historical` | `4` | `ablation_{A,B}_historical.csv`, `task_{A,B}_historical.md` |
| `artifacts/manifests` | `73` | All `73/73` strict JSON manifests (`53` PASS + `20` aux schema/optuna) |
| `logs/.md` | `35` | Worker summaries incl. all **`10`** prior `qa-verifier` reports (`w6_g7_g8_g9_qualification.md`, `w4_g5_g6_signoff.md`, `w2_g3_leakage_audit.md`, etc.) |
| `logs/.json` | `2` | `wave0_data_env_audit.json`, `wave0_site_metadata_summary.json` |
| `task_A` / `task_B` | `4` + `4` | Read-only original code/CSV/MD (duplicate figure PNGs & `__pycache__` excluded) |
| **Total** | **`240`** | **100% PASS** |

### 2.2 Exclusions, Secret Scan & Repo Hygiene
- **Exclusion assertions:** **`0` violations** across forbidden directories (`ashrae-energy-prediction (2)/`, `data/`, `.venv/`, `venv/`, `artifacts/models/`, `artifacts/preprocessors/`, `outputs/`, `.git/`, `catboost_info/`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, `.DS_Store`, `archive/`), duplicate `task_{A,B}/reports/figures/`, `logs/.heavy_job.lock`, `kaggle.json`, `.docx`, `.tmp.*`, forbidden extensions (`.parquet`, `.npy`, `.npz`, `.pkl`, `.joblib`, `.artifact`, `.cbm`, `.lgb`, `.db`, `.sqlite`, `.sqlite3`, `.zip`, `.tmp`, `.pyc`, `.pem`, `.key`, `.env`), and size threshold (`>= 5 MiB`).
- **Secret / credential regex scan** (`217` text members decoded UTF-8 + `23` binary accounted for; rules: AWS `AKIA`, GitHub `gh[pousr]_`, OpenAI `sk-`, Google `AIza`, PEM private key headers, Kaggle JSON key pair, `Bearer` tokens, hardcoded `api_key`/`secret_key`/`password`/`access_token`): **`0` hits**.
- **`reports/artifact_inventory.md`:** Covers all excluded large local directories & exact byte totals (`ashrae-energy-prediction (2)/` `2,610,923,746 B`, `outputs/submission.csv` `796,110,351 B`, `outputs/submission_smoke.csv`, `artifacts/{models,preprocessors}/full/` `186,237,146 B`, `data/cache/` `6,170,501,119 B`). **`43/43` unique 64-hex SHA-256 digests matched verified disk files / manifests (`0` unmatched)**.
- **`.gitignore`:** `git check-ignore -v ASHRAE-GEPIII-v1.0.0-Review.zip` → `.gitignore:49:*.zip` (**IGNORED**).
- **`logs/.heavy_job.lock`:** **ABSENT (FREE)**.

---

## 3. Non-Blocking Observations (`INFO` Only)

1. **`INFO` — Compact slide SHA-256 (`reports/presentation.md:210`):** Displays `8e3f5ae3bffa...717a6b` for slide readability; exact prefix/suffix match, and full 64-hex hash appears in `reports/final_report.md`, `README.md`, and `reports/artifact_inventory.md`.
2. **`INFO` — `reports/defense_guide.md` pre-`W5` scope (`#68`):** Expresses `NO_A`/`NO_C` as exact marginal deltas (`+0.004631` / `+0.151446` on `FINAL = 0.802803`) rather than raw absolute RMSLEs, and intentionally defers full-train sizes & `outputs/submission.csv` SHA-256 to `reports/final_report.md` (no fabricated numbers).
3. **`INFO` — Post-packaging log placement (avoiding self-hash cycle):** As expected, `logs/workers/data-eng/w7_package_zip.md` and this final sign-off `logs/workers/qa-verifier/w7_g10_g11_signoff.md` live outside `ASHRAE-GEPIII-v1.0.0-Review.zip` so its SHA-256 remains fixed (`decbe95a...`); all 10 prior QA reports (incl. `w6_g7_g8_g9_qualification.md`) are inside the archive, and docs inside the archive accurately reflect the pre-G10/G11 packaging snapshot (`G0–G9: PASS`, `G10–G11: PENDING QA SIGN-OFF`).
