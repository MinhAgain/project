# Branch `yuhmad` Provenance, Governance & Sanitization Record

- **Repository:** `https://github.com/MinhAgain/project.git`
- **Target integration branch (local staging):** `yuhmad`
- **Official upstream baseline (`main` HEAD):** `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63`
- **Snapshot import commit (Commit #1 on `yuhmad`):** `d0a7fecceb008fecb37e04c9d3d050efcdfaae04`
- **Offline qualified source baseline (not in Git ancestry):** `4f00d556531e50f551197446bf5f0cc75fa8f967` (`a1c1aac1..4f00d556`, Phase 00–07 `G0–G11` ALL PASS)
- **Integration architecture:** **Strategy G2** (single-parent selective snapshot) · **Option A** (zero-retrain canonical preservation) · **Layout 1b** (isolated staging clone)
- **Date recorded:** `2026-12-09` (`+07:00`)
- **Delivery gate:** Phase 10 integration (`Q11-01..Q11-11` qualification **PENDING** prior to any remote push; STOP before Phase 12)
- **Kaggle submission status:** `NOT SUBMITTED` (`DEC-010`)

---

## 1. Non-Replacement & Authorship Statement (`DEC-P10-01`)

Branch `yuhmad` is an **independent, proposed improved integration branch** prepared atop the official group repository `main` (`6c91f1f8`) for transparent technical review.

1. **No sole-authorship claim:** This branch does **not** claim sole authorship of the ASHRAE Great Energy Predictor III project. It directly builds upon the shared `PROJECT_CONTRACT.md` v1.0 (`f6a35dd6ce90`), the Task A and Task B baseline code, reports, and figures from upstream commit `f86797dd`, and cross-branch scientific verification against both `070fa41c` (`ManhHaHuy06`) and `6c91f1f8` (`MinhAgain`).
2. **Does not replace official `main`:** Branch `yuhmad` does **not** overwrite, rebase, force-push, or automatically merge into official `main` (`6c91f1f8`). Upstream `main` commits (`f86797dd`, `070fa41c`, `db58a5be`, `6c91f1f8`) remain fully intact in `yuhmad`'s Git ancestry, and all 32 differing/unique files from `6c91f1f8` plus all 8 Task C v1 files from `070fa41c` are preserved verbatim under `archive/`.
3. **Full owner & team discretion:** The repository owner (`MinhAgain`) and project team retain complete discretion to review branch `yuhmad`, execute automated tests and consistency checks, open or review a Pull Request, adopt changes in full or selectively, request revisions, or decline the branch entirely while leaving official `main` untouched.

---

## 2. Git Ancestry & Offline Source Baseline

```mermaid
flowchart BT
    U1["f86797dd (MinhAgain, 2026-12-08 23:35 +07)\nComplete Task A and Task B (26 files)"]
    U2["070fa41c (ManhHaHuy06, 2026-12-09 01:08 +07)\nAdd Task C v1/v2 (8 files, GRP0-C03=0.934731)"]
    U3["db58a5be (MinhAgain, 2026-12-09 09:58 +07)\nComplete final Task C and Task D (GRP-D06=0.834470)"]
    U4["6c91f1f8 — official main HEAD (MinhAgain, 2026-12-09 09:59 +07)\nMerge commit (tree == db58a5be; 47 tracked files)"]
    Y1["d0a7fecc — yuhmad Commit #1 (yuhmad, 2026-12-09 16:38 +07)\nSingle-parent Strategy G2 snapshot (232 pre-sanitized files)"]
    Y2["yuhmad follow-up Phase 10 commits\nArchives (32+8), .gitignore, CONTRIBUTING, REV-02..06, Q11"]

    L1["a1c1aac1..5bdfd0ac (yuhmad, 7 offline commits)\nPhase 00–06 checkpoints (NOT in remote ancestry)"]
    L2["4f00d556 — offline local v1.0.0 (yuhmad, 2026-12-09 12:30 +07)\nG0–G11 ALL PASS (234 tracked files; NOT merged as parent)"]

    U1 --> U2
    U1 --> U3
    U3 -->|"parent #1"| U4
    U2 -->|"parent #2"| U4
    U4 -->|"sole Git parent (Strategy G2)"| Y1
    Y1 --> Y2
    L1 --> L2
    L2 -.->|"selective sanitized import\n(232 files; 2 internal AI docs excluded)"| Y1
```

### 2.1 Official Group Repository Baseline (`https://github.com/MinhAgain/project.git`)

All 4 official commits are direct ancestors of branch `yuhmad`:

| Order | Commit SHA (Full 40-hex) | Timestamp | Git Handle | Parent(s) | Commit Subject & Role |
|---:|---|---|---|---|---|
| 1 | `f86797dd07419330cb9dc42bd4d874bc3236b457` | `2026-12-08 23:35:54 +0700` | `MinhAgain` | *(root)* | `Complete Task A and Task B (code, ablation, reports, figures)` — 26 files (`GRP-A00..A09`, `GRP-B00..B05`, shared contract v1.0, verbatim `src/config.py` & `src/common.py`, 11 PNGs, plus `ablation_B_details.csv` & `progress_B.md`). |
| 2 | `070fa41ca8d7afbff8046656c0dfae0d84afbafe` | `2026-12-09 01:08:40 +0700` | `ManhHaHuy06` | `f86797dd` | `Add Task C scripts, features, reports and results` — 8 files (`GRP0-C00..C06`, selected `GRP0-C03 = 0.934731`); blobs retained in Git ancestry and exported verbatim to `archive/group_upstream_taskC_v1/`. |
| 3 | `db58a5beb8deb7591be00efe97fec6f01c8165ad` | `2026-12-09 09:58:20 +0700` | `MinhAgain` | `f86797dd` | `Complete Task C and Task D (code, ablation, reports, figures, summary)` — 21 new/final Task C & D files + `.gitignore` update (`GRP-C06b = 0.864957`, GPU `GRP-D05 = 0.864304`, `GRP-D06 = 0.834470`). |
| 4 | `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63` | `2026-12-09 09:59:06 +0700` | `MinhAgain` | `db58a5be`, `070fa41c` | `Replace previous Task C with final Task C and Task D` — official `main` HEAD (47 tracked files; tree matches `db58a5be` 100%). |

### 2.2 Offline Local Qualified Baseline (`4f00d556`, NOT Merged into Branch Ancestry)

Branch `yuhmad` Commit #1 (`d0a7fecceb008fecb37e04c9d3d050efcdfaae04`) was imported selectively from the offline local repository (`<REPO_ROOT>`, `a1c1aac1..4f00d556`, 8 linear commits by `yuhmad`, Phase 00–07 gates `G0–G11` ALL PASS). Under Strategy G2, these 8 commits are **not** Git parent objects of `yuhmad`, so any citation to them in historical reports/logs should be anchored via immutable **content SHA-256 fingerprints** rather than `git show <local_sha>` on the remote:

- **`pipeline_code_fingerprint`** (9 core modules `src/{cleaning,common,config,data,evaluation,features,models,pipeline,utils}.py`, all byte-identical to `4f00d556`):
  `44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7`
- **`dataset_fingerprint.combined_sha256`** (6 raw Kaggle CSVs, gitignored):
  `af5ea67f68e5dbc0d4fc13c88edcc44bd12eae6fe4d53d374076d06758063f4b`
- **Offline full-2016 `outputs/submission.csv`** (`41,697,600` data rows, `796,110,351` bytes, gitignored, `NOT SUBMITTED`):
  `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`

| Order | Offline Commit SHA | Timestamp | Git Handle | Summary (Historical Phase 00–07 Reference Only) |
|---:|---|---|---|---|
| 1 | `a1c1aac1613c61d8b2b88c62cb7ed70330d57f6c` | `2026-12-09 01:15:09 +0700` | `yuhmad` | `checkpoint(g0-g1-g3)`: Phase 00–01 repro, core pipeline/CLI, 118 tests, Task A/B reports |
| 2 | `0e1bce4edd1037b50d14590016e972cf83d6ce57` | `2026-12-09 02:01:58 +0700` | `yuhmad` | `checkpoint(g2)`: full 20.2M Task C ablation `AG-C00..C07` (`0.837973`), G2 PASS, report & figs |
| 3 | `dc317a6fd2ea2fcf960baa4db78db1b34f4709ee` | `2026-12-09 03:42:52 +0700` | `yuhmad` | `checkpoint(g4-base)`: full 20.2M `AG-D00..D03` (LGBM `0.811162`, CatBoost `0.976574`, Ridge `1.087084`) |
| 4 | `acd6f5104325be0a3694098e2bf058cd2bb15b2e` | `2026-12-09 06:50:10 +0700` | `yuhmad` | `checkpoint(d04-d05)`: G4 PASS + Optuna `standard` tuning & full 20.2M `AG-D04` (`0.808523`) / `AG-D05` (`0.897060`) |
| 5 | `8484629fb5e94ece58ce85979683f192a248e022` | `2026-12-09 10:59:54 +0700` | `yuhmad` | `checkpoint(phase04)`: `DEC-022` `AG-D06` (`0.802803`), diagnostic temporal `T1–9 → T10–12` (`1.032539`), conditional LOCO |
| 6 | `ad0b1620ab90652c09fe8f92dd540d58996debe3` | `2026-12-09 11:15:33 +0700` | `yuhmad` | `checkpoint(g5-g6)`: G5/G6 QA PASS, `reports/task_D.md`, `defense_guide.md` (36 Q&A), 21 verified PNGs |
| 7 | `5bdfd0ac8a1b408094bd63e61377a96dbabea7ca` | `2026-12-09 11:58:57 +0700` | `yuhmad` | `checkpoint(phase05)`: full 2016 train (11 models, 4 preprocessors), 41.7M submission PASS, feature importance, `DEC-023` |
| 8 | `4f00d556531e50f551197446bf5f0cc75fa8f967` | `2026-12-09 12:30:53 +0700` | `yuhmad` | `release(v1.0.0)`: G0–G11 ALL PASS — final report, slides/PPTX, demo notebook, qualification & artifact inventory |

---

## 3. Contributor Attribution (`DEC-P09-07` Option B)

In strict compliance with zero-fabrication policy, technical attribution below uses **Git-verified handles only**. Unconfirmed full names, student IDs (MSSV), off-Git Task A/B work splits, course metadata, and instructor name remain explicit placeholders pending group confirmation.

| Git Handle | Verified Commit Scope | Experiment Namespace | Preserved Artifacts on Branch `yuhmad` | Full Name / Student ID / Course Role |
|---|---|---|---|---|
| **`MinhAgain`** | Upstream `f86797dd`, `db58a5be`, `6c91f1f8` (first-parent author of 47/47 files on official `main`; repository owner) | `GRP-*` (37 runs) | 14 byte-identical root files (`PROJECT_CONTRACT.md`, `src/config.py`, `src/common.py`, 11 Task A/B PNGs); 32 verbatim files in `archive/group_upstream/` (incl. recovered `ablation_B_details.csv`, `progress_B.md`, `GRP-C06b`, RTX 4060 GPU `GRP-D05 = 0.864304`, `GRP-D06 = 0.834470`); merged upstream `.gitignore` patterns | `[TBD — full name / MSSV / official role; e.g., Repo Owner]` |
| **`ManhHaHuy06`** | Upstream `070fa41c` (parent #2 of `6c91f1f8`; independent Task C v1/v2 implementation) | `GRP0-*` (7 runs) | Commit `070fa41c` intact in Git ancestry; all 8 files exported verbatim to `archive/group_upstream_taskC_v1/` (`GRP0-C00 = 0.947198` parity anchor, selected `GRP0-C03 = 0.934731`, independent rejection of holidays `GRP0-C04` and LOMO usage profiles `GRP0-C05`) | `[TBD — full name / MSSV / official role]` |
| **`yuhmad`** | Offline `a1c1aac1..4f00d556` → `yuhmad` snapshot `d0a7fecc` + Phase 10 integration commits | `AG-*` (32 runs) | Hardened canonical `src/` (10 files, `DEC-001`–`DEC-024`), CLI scripts, YAML configs, automated `pytest` suite, 73 sanitized manifests, `AG-C07` (52 cols, `0.837973`), per-meter tuning, pruned cross-fitted `AG-D06` (`0.802803`), conditional LOCO, diagnostic temporal holdout, error analysis, executed notebooks, academic reports/slides/defense guide | `[TBD — full name / MSSV / official role]` |
| *Additional off-Git member(s), if any* | *Not verifiable from Git commits alone* | — | `[TBD — confirm any off-Git Task A/B authoring credited outside Git]` | `[TBD — full name / MSSV / official role]` |

- **Course / Class / Term:** `[TBD — confirm course code, class section, and semester]`
- **Instructor / Advisor:** `[TBD — confirm instructor title and full name]`
- **Team / Group Identifier:** `[TBD — confirm official group name/number]`

---

## 4. Integration Architecture Decisions

Phase 10 intentionally implements three concrete engineering choices (refining earlier Phase 09 draft recommendations where noted):

1. **Strategy G2 — Single-Parent Selective Snapshot Integration (Branch `yuhmad`):**
   - Branches cleanly from official upstream `main` (`6c91f1f8`) with **one Git parent** at Commit #1 (`d0a7fecc`), rather than a two-parent `--allow-unrelated-histories` merge of raw local commit `4f00d556`.
   - *Rationale:* Prevents excluded internal AI orchestration documents, raw un-sanitized personal filesystem paths, local machine hostname strings, and private group-chat note extracts from ever entering published Git blob history on a shared remote — while still keeping all 4 official upstream commits (`f86797dd`, `070fa41c`, `db58a5be`, `6c91f1f8`) verbatim in branch ancestry and exposing all 32 + 8 historical files visibly under `archive/`.
   - *Import arithmetic:* `234` tracked files in offline `4f00d556` − `2` excluded internal AI documents = **`232` imported files** in Commit #1 `d0a7fecc` (`174` byte-identical unsanitized + `58` sanitized public copies).
2. **Option A — Zero-Retrain Canonical Preservation:**
   - All **10/10** canonical `src/*.py` files from `4f00d556` are imported byte-identically into branch `yuhmad`.
   - *Rationale:* Preserves `pipeline_code_fingerprint = 44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7`, retaining full compatibility with the offline qualified artifacts — 11 full-2016 trained models + 4 `meter_meta.json` (`186,213,656` B), 4 frozen preprocessors + 4 schema JSONs (`57,864` B), 73 manifests, and the verified 41,697,600-row submission (`796,110,351` B, `NOT SUBMITTED`) — avoiding **`37,995.649 s` (`633.26 min` / `10.55 h`)** of redundant CPU compute on Apple M1 Pro.
   - Follow-up Phase 10 edits are restricted strictly to non-`src` paths (archives, `.gitignore`, `CONTRIBUTING.md`, provenance doc, `REV-04` fix in `scripts/predict.py` + regression tests in `tests/test_pipeline.py`, comment/docstring wording clarifications in `scripts/evaluate.py`, and `REV-02/03/05/06` + `DEC-024` documentation updates).
3. **Layout 1b — Isolated Staging Clone:**
   - All Phase 10 assembly and staging edits execute inside an isolated clone (`<LOCAL_SCRATCH>/project`), leaving the original local repository (`<REPO_ROOT>` at `4f00d556`), its offline binary/cache artifacts (`data/cache/`, `artifacts/models/`, `artifacts/preprocessors/`, `outputs/`), its path-bound `.venv/`, and the read-only Phase 09 reconciliation directory completely untouched.
4. **Historical Preservation Accounting:**
   - `47/47` upstream `6c91f1f8` files accounted for: `14` `KEEP_UPSTREAM` byte-identical at root + `1` `.gitignore` (`SELECTIVE_MERGE`) + `32` verbatim copies in `archive/group_upstream/` (`1,315,676` B: `19` `KEEP_LOCAL` originals + `13` `upstream_only` `PRESERVE_HISTORICAL`).
   - `8/8` `ManhHaHuy06` `070fa41c` Task C v1 files extracted verbatim into `archive/group_upstream_taskC_v1/` (`284,697` B).
   - `4/4` baseline files in `results/historical/` remain strictly untouched (`mode 0o444`).

---

## 5. Approved Governance Decisions (`DEC-P09-01`–`DEC-P09-07`, `DEC-P10-01`)

| Decision ID | Approved Choice | Summary of Binding Rule in Branch `yuhmad` |
|---|---|---|
| **`DEC-P09-01`** | **Option A** *(Sanitize public copies)* | Replace personal absolute paths, local machine hostname, and private chat extract with `<REPO_ROOT>`, `<HOME>`, `<LOCAL_SCRATCH>`, `<LOCAL_HOST>`, and explicit redaction notices across public branch `yuhmad` (58 files in Commit #1). Original immutable files remain offline at `4f00d556`. |
| **`DEC-P09-02`** | **Option B** *(Exclude internal AI docs & `.docx`)* | Exclude `AGENTS.md`, `ASHRAE-GEPIII-Neon-Swarm-Master-Prompt.md`, and the untracked private group-chat `.docx` note from branch `yuhmad` (and guard them in `.gitignore`). Provide concise academic contributor guidelines in `CONTRIBUTING.md`. |
| **`DEC-P09-03`** | **Option B** *(Explicit Task C v1 archive)* | Keep commit `070fa41c` in Git ancestry **and** extract all 8 Task C v1 files (`ManhHaHuy06`) verbatim into `archive/group_upstream_taskC_v1/` with SHA-256 verification and documentation. |
| **`DEC-P09-04`** | **Option A** *(Keep `--profile` required)* | Retain `required=True` on `scripts/predict.py --profile` to prevent accidental invocation on all 41.7M test rows; document this safety deviation from the zero-argument contract example. |
| **`DEC-P09-05`** | **Option A** *(Erratum, no JSON edit/re-run)* | Leave `results/ensemble_weights.json` and `results/ensemble_weights_smoke.json` byte-unchanged; address the historical `"unbiased"` descriptor string via a formal `DEC-024` wording erratum and report disclosures (`REV-02`). |
| **`DEC-P09-06`** | **Option A** *(Keep CLI default `0.0`)* | Keep `scripts/evaluate.py --weight-prune-threshold` default at `0.0` (no runtime logic change); explicitly document passing `--weight-prune-threshold 0.005` when reproducing `AG-D06` (`DEC-022`). |
| **`DEC-P09-07`** | **Option B** *(Keep admin placeholders)* | Credit contributors strictly by Git-verified handles (`MinhAgain`, `ManhHaHuy06`, `yuhmad`) and keep placeholders for unconfirmed full names, MSSV, off-Git Task A/B splits, and instructor details until confirmed by the group. |
| **`DEC-P10-01`** | **Non-replacing branch posture** | Deliver `yuhmad` strictly as a proposed improved branch atop official `main` (`6c91f1f8`) with fair credit to all contributors, no sole-authorship claim, full discretion retained by the repo owner (`MinhAgain`) and team, and an explicit STOP gate before pushing to GitHub (Phase 12). |

---

## 6. Excluded Internal AI Documents & Ignored Local Files

The following items from the offline workspace (`<REPO_ROOT>`) are intentionally **absent** from branch `yuhmad` and blocked by `.gitignore`:

| Item | Status in Offline `<REPO_ROOT>` | Offline Size / SHA-256 (12) | Reason Excluded |
|---|---|---:|---|
| `AGENTS.md` | Tracked in `4f00d556` (1 file) | `11,935` B (`8f0526af61c4`) | Internal AI swarm operational handbook containing hardcoded local path (`DEC-P09-02` Option B; replaced for public collaboration by `CONTRIBUTING.md`). |
| `ASHRAE-GEPIII-Neon-Swarm-Master-Prompt.md` | Tracked in `4f00d556` (1 file) | `28,307` B (`0b5f92b895cb`) | Internal AI orchestration prompt not part of the academic software deliverable (`DEC-P09-02` Option B). |
| Untracked private group-chat note (`*.docx`) | Untracked (1 file; never committed) | `9,783` B (`3ef7488d0abf`) | Private informal team chat note; filename and verbatim text excluded (`DEC-P09-01` / `DEC-P09-02`). |
| `task_A/` (8 files) & `task_B/` (11 files) | Untracked (19 files; never committed) | Duplicates `f86797dd` | Redundant local Drive copies (17 byte-identical + 2 CRLF/LF-identical to upstream `f86797dd`, already preserved in Git ancestry, `results/historical/`, and `archive/group_upstream/`). |
| Raw data, caches, models, preprocessors, OOF arrays, 41.7M submission, release ZIPs, `.venv/` | Untracked / gitignored | Local-only heavy assets | Excluded from Git by `.gitignore` policy (raw CSVs, `data/cache/`, `artifacts/{models,preprocessors}/`, `results/oof/`, `outputs/*.csv`, `*.zip`, `.venv/`). |

---

## 7. Sanitized Public Copies vs. Original Immutable Offline Artifacts (58-File Ledger)

To satisfy `DEC-P09-01` and `DEC-P09-02` without altering any scientific output, **58 of the 232 imported files** in Commit #1 (`d0a7fecceb008fecb37e04c9d3d050efcdfaae04`) are **sanitized public copies** of their immutable counterparts in offline commit `4f00d556531e50f551197446bf5f0cc75fa8f967`. Consequently, the SHA-256 digests of these 58 public copies intentionally differ from the offline `4f00d556` originals.

### 7.1 Verification Summary

- **Ledger identity (`58/58`):** Every row below matches offline `4f00d556` (`Orig Bytes`, `Orig SHA-256`) and staging Commit #1 `d0a7fecc` (`Sanitized Bytes`, `Sanitized SHA-256`) identically (`total orig = 1,887,264 B` → `total sanitized = 1,867,748 B`, `Δ = -19,516 B`).
- **Unsanitized remainder (`174/174`):** All other `174` imported files in Commit #1 — including `10/10` `src/*.py`, `11/11` `scripts/*.py`, `4/4` `results/historical/*` (`0o444`), `8/8` `tests/*.py`, `3/3` `configs/*.yaml`, `22/22` PNGs, and `30/73` untouched manifests — are **byte-identical** between `4f00d556` and `d0a7fecc`.
- **Category breakdown:** `artifacts/manifests/` (**43** files), `logs/workers/` (**8** files), `results/` (**5** files), `notebooks/` (**2** files).
- **Action breakdown:** `path_sanitization` (**58** files), `hostname_sanitization` (**2** files), `private_chat_docx_redacted` (**2** files).
- **Zero experimental hashes or metrics altered:**
  - Structural JSON comparison across all **45** sanitized operational JSON files (`43` `artifacts/manifests/*.json` + `2` `results/error_analysis_{full,smoke}.json`) confirms the **only** difference is literal replacement of the offline repository root prefix with `<REPO_ROOT>` — **`0` key, type, numeric, RMSLE metric, `config_hash`, `code_version`, or SHA-256 digest alterations**.
  - Line-by-line comparison across all **3** sanitized CSV files (`results/ablation_D_details.csv`, `results/ablation_D_details_smoke.csv`, `results/ablation_pipeline_details.csv`) confirms strictly literal `<REPO_ROOT>` prefix replacement (`0` metric alterations).
  - `notebooks/01_eda.ipynb` and `notebooks/02_results_demo.ipynb` each underwent **1** literal `<REPO_ROOT>` display-string replacement (`-26` B each); both retain their verified Phase 07 execution outputs and were **not** re-executed.
  - `logs/workers/data-eng/wave0_data_env_audit.json` and `.md` (Wave 0 hardware/environment audit containing no experiment metrics) additionally masked the local hostname to `<LOCAL_HOST>`, added a `public_copy_notice` field in JSON, and replaced the private group-chat note extract with a redaction notice (`raw_csvs` checksum metadata untouched).

### 7.2 Full 58-File Table (`wave1_sanitization_ledger.json`)

| # | Path | Orig Bytes (`4f00d556`) | Orig SHA-256 (`4f00d556`) | Sanitized Bytes (`d0a7fecc`) | `Δ` B | Sanitized SHA-256 (`d0a7fecc`) | Actions |
|---:|---|---:|---|---:|---:|---|---|
| 1 | `artifacts/manifests/D00_full.json` | 18,060 | `8af5eb7c7d5451a469a995b24fd1257bf8dc7a1e989b5af3f2d617eafbdca698` | 17,930 | -130 | `92f802a6cfbd87e2c94193035b1e0bbe830e6b97e7347056c080e187bf41d9ff` | `path_sanitization` |
| 2 | `artifacts/manifests/D00_smoke.json` | 16,897 | `785947fae08a309cc686403b9b9a87f62b08affe3c66b60c89f75669ab1c8af3` | 16,767 | -130 | `2b8e077e1ade3b448ca491bc56a684a0ce98e57598f877e0d500ecffbeff613a` | `path_sanitization` |
| 3 | `artifacts/manifests/D01_full.json` | 19,075 | `273f7a3f614d7d12976c42cf982758130cffc58bd5fe35f59467dd1bf97a975e` | 18,945 | -130 | `f2320c0e4158ee14fb5406809dd968d48ccdb3e4e5eeb3f1e72d41d4305de1d9` | `path_sanitization` |
| 4 | `artifacts/manifests/D01_smoke.json` | 17,872 | `3e95f40ccbde1039b28b0216806ec085770d1ffc6bd970ac891f3b209a7b0080` | 17,742 | -130 | `7ebea1ff9d20c97c0ca03a8d4762de67c9e2f0de38b3230bc215e2449d089ab6` | `path_sanitization` |
| 5 | `artifacts/manifests/D02_full.json` | 19,246 | `e74508c74c037b30414539aa73bb48b1e25d0300126d11a83840c29707a36269` | 19,116 | -130 | `155a1928e81a7bfea88c5fee1e4b56a0029d235ccedb15611d9c8b18df2be1a9` | `path_sanitization` |
| 6 | `artifacts/manifests/D02_smoke.json` | 17,675 | `4f4e5dfa73d60ff4d5cb4eb8cca992b5614d40e8da63bc1d899b43e7252e6fad` | 17,545 | -130 | `5ca36cdfe0cc37a2cfbcf1bc709be6e7a54a456750daba1db8bc69401dba5c25` | `path_sanitization` |
| 7 | `artifacts/manifests/D03_full.json` | 18,387 | `2d68bb61a7a37aa81ae777d7dc5480149e49d32df30eaf66978b291f10311cad` | 18,257 | -130 | `6b551b5d5bac930d070dda5b74a6c49e6f18c83dd7b40145ae3ef85fd585c7ce` | `path_sanitization` |
| 8 | `artifacts/manifests/D03_smoke.json` | 17,262 | `54f6c046ce43341e7f074e0866ba1dff561abd604af45a88d70410636a540adf` | 17,132 | -130 | `f9b594742f3af3677280ed50cb335d0879e7134f7505dc784a240f44da1b580c` | `path_sanitization` |
| 9 | `artifacts/manifests/D04_full.json` | 19,443 | `a1b892188a35899c3c269a1d142722e5a2412dc59f5da7f5b3b413f1109f1f3d` | 19,313 | -130 | `11f0a8aed0690748df41ea95f947216cae3db02a096657a152940201d93898ea` | `path_sanitization` |
| 10 | `artifacts/manifests/D04_smoke.json` | 18,594 | `d6f557d5469588f8eb943640ef64344a95a8a8196959312f64ef2b7c93626a92` | 18,360 | -234 | `ca3bba5258b8a5512dae11f74c080ea594e0374f0d69043f93ded6ad32479fe2` | `path_sanitization` |
| 11 | `artifacts/manifests/D05_full.json` | 19,514 | `cbdefc542ef5ba176567c7883ef2fce21f450e7c62c5bf83d558e8aa407425ec` | 19,384 | -130 | `220581e8f164f38dc77b7b99f78bf1afa53ece57d9fcfc185242dd147fcb9357` | `path_sanitization` |
| 12 | `artifacts/manifests/D05_smoke.json` | 18,374 | `8c3100ddaed5003a132faf8b6c86e3d13235e5648414beba32181456588ac69d` | 18,140 | -234 | `7dba34b18459f1aea0f9c8ed44a6223b3ae7dbf0315d922032fbf003ec967f81` | `path_sanitization` |
| 13 | `artifacts/manifests/D06_full.json` | 8,738 | `ccac1a73de64736faf4ad8ee9068a6bab995455f3fbf3b3fce98c93fd9c1f993` | 8,400 | -338 | `ae1625bea6270901233d40825a36cc373bfceea0f576368de8e79f1a091521d3` | `path_sanitization` |
| 14 | `artifacts/manifests/D06_smoke.json` | 8,830 | `4f6e907e3a86f0002fcfe3155a9090d4231200c3f9242a419d0131234b7bac73` | 8,492 | -338 | `791449440c8b7d5d9431300bd316ba10a7ce21b9fd3ebc933abfa44c9049ced1` | `path_sanitization` |
| 15 | `artifacts/manifests/ablation_pipeline_FINAL_full.json` | 4,855 | `0399400bfc718a477e4dcbfefb420aa9db505703771c80108dc9cc3e262e49b7` | 4,777 | -78 | `855fcc022e9a1a6b5529b3ee656bd1d4158bc06b1640c3a587c5a6b78125c6a7` | `path_sanitization` |
| 16 | `artifacts/manifests/ablation_pipeline_NO_A_full.json` | 6,459 | `67fb6437d36f8b6770b61c4ea7a4887a21c2d789bf3c39460a4084ce7c4dcdff` | 6,381 | -78 | `ffd0e89410e9edd01dc9620c8690a854bf7c61bb96cf8d671c968da2e888b09e` | `path_sanitization` |
| 17 | `artifacts/manifests/ablation_pipeline_NO_B_full.json` | 5,957 | `4ee79846753561a580a6ec3dda8f8d1bb7b271d725afcb73d0dd472be80ff0e0` | 5,879 | -78 | `abca67edde30aaa8300a62d64d665929bff11ce305b2a3d47445e2246e03e75a` | `path_sanitization` |
| 18 | `artifacts/manifests/ablation_pipeline_NO_C_full.json` | 5,878 | `69a8905550dffa617c1af7bb0074482d01f1110569efe6a5cae423a3f6c43580` | 5,800 | -78 | `ba54217aafb809d1daa03679892ea6e70c38732587fcc102d6550c5a368ebb70` | `path_sanitization` |
| 19 | `artifacts/manifests/ablation_pipeline_NO_D_full.json` | 4,971 | `ab18cccc91ee79cf944faba858464e1f586146621bd13c7c254ae0573315d80e` | 4,893 | -78 | `dfc4dfd3e7a35197af3789471fcb8518a8feef821acb25be7ee37d4a138b67e7` | `path_sanitization` |
| 20 | `artifacts/manifests/optuna_catboost_m0_smoke.json` | 1,827 | `a94d6c98ab6848ffbfe647ebbe4711e22fcab9dc8d1901c8747d6ae0ac50904f` | 1,801 | -26 | `ba0f71562f2fa2ef18a1d177ff66592a696e50bb12ce7a711f0caa22da153c4e` | `path_sanitization` |
| 21 | `artifacts/manifests/optuna_catboost_m0_standard.json` | 1,855 | `e6571c7c0cacb258209d6fcb45cbbd111bff7243b0306f5188be1f91026361ce` | 1,829 | -26 | `4ac47034065618a0b6c570013ebff3bbd907bbc5b7dfd8a8ac17d4c369fc8504` | `path_sanitization` |
| 22 | `artifacts/manifests/optuna_catboost_m1_smoke.json` | 1,828 | `3ff48b8800b652d70d7d3b18cda555c5c16c565782f12cda53d8d7bcd07d2141` | 1,802 | -26 | `bae243e67fb2e8eae056e227e7ab0b121ecc718b5dc3adba15c45e8f28852a71` | `path_sanitization` |
| 23 | `artifacts/manifests/optuna_catboost_m1_standard.json` | 2,428 | `a3a203eef1df404763806fbf6d497a29b401da6975f361d114bae6d34e2f99e8` | 2,402 | -26 | `695f27a800dc435684a72d86b26df21209d1b191baa812c075f640ab770f3ae6` | `path_sanitization` |
| 24 | `artifacts/manifests/optuna_catboost_m2_smoke.json` | 1,821 | `d2c28eceb820bc33587190c773ed9a01ea2faedb8e872d4504707932e350954b` | 1,795 | -26 | `1239f946fb87763d25389eeb778dfdae4f3d015a674df0bc2177786572d00c89` | `path_sanitization` |
| 25 | `artifacts/manifests/optuna_catboost_m2_standard.json` | 2,453 | `589444aa3aa797c4b9f792893ec88d6c40875ebaadef7d3aef0699689e5a228d` | 2,427 | -26 | `983836040a26db9f903a13136e616956eb8a2330d7b0eca43139e1b9f64c3d73` | `path_sanitization` |
| 26 | `artifacts/manifests/optuna_catboost_m3_smoke.json` | 1,819 | `0927b495686de4ce72e3e1fa150ddf2aed08f4b97c224160bc5ac1ab66463909` | 1,793 | -26 | `e041b021150de79aa6844c0129318d6b5a9dd5149204218728818d8325a216da` | `path_sanitization` |
| 27 | `artifacts/manifests/optuna_catboost_m3_standard.json` | 3,059 | `1348fa87de4b78a20970915c52a543a1e5f0d70c45269cf726be34325a81286b` | 3,033 | -26 | `20218f1a8e7ed15190bb93d7c32e5206cd63760033476817cb3586efcdfbb7b9` | `path_sanitization` |
| 28 | `artifacts/manifests/optuna_catboost_standard_trials.json` | 12,153 | `08820c8bf4d6a26b086eac01067227635c1800683e4b189113447f0b799d8d2c` | 12,023 | -130 | `65334ba255c79ad174752844a2858bbbb810d249223324f16f73305fb4ed51fe` | `path_sanitization` |
| 29 | `artifacts/manifests/optuna_lgbm_m0_smoke.json` | 2,014 | `f90b4511434c672d99b105daad0bc71130bb7daedf5b6d11dbfc978c93f3d14f` | 1,988 | -26 | `4368da9a783ead5c77030ae953cba76d92a2a604d8c10dc4a92206fc4ff83561` | `path_sanitization` |
| 30 | `artifacts/manifests/optuna_lgbm_m0_standard.json` | 4,250 | `d868d2629ce4ae6847ae79c1bcd9106781910dca05a084fc23c355b25623a898` | 4,224 | -26 | `8706b672ff05f6800b1ced0750718d218efd1ea26e5ce125bd4200f8f88521d5` | `path_sanitization` |
| 31 | `artifacts/manifests/optuna_lgbm_m1_smoke.json` | 2,006 | `22131db1c7177dd6df6d0e1433c1a3b4655f78544d6ba987b0a773b1cc687f7f` | 1,980 | -26 | `2c5bc4ee17931a153fe9f36a6902aa56a9fa5a70b8c156b0f4b71f6cbcadb144` | `path_sanitization` |
| 32 | `artifacts/manifests/optuna_lgbm_m1_standard.json` | 2,566 | `5aa94f3b5e8ef455bf7d78d0bc32f56c01123b4dc9324d21c78c041abb497b4f` | 2,540 | -26 | `15385642e726a2b6282c506d4f2a20f79c1e25967a23737ad7b8dbe7f6838390` | `path_sanitization` |
| 33 | `artifacts/manifests/optuna_lgbm_m2_smoke.json` | 1,995 | `6cf9d28a38d8202359e564adfa166b2f65dcc936e808884b9bccf97afdd4f21b` | 1,969 | -26 | `87754ab7392e5c55f980e21e3046db573428a6bf1d2fedbe63a74e692e73aec7` | `path_sanitization` |
| 34 | `artifacts/manifests/optuna_lgbm_m2_standard.json` | 3,729 | `7d8d948e6d45df88a95253a65e15c41d594dac4f8ca647016318a2ececd3a2b3` | 3,703 | -26 | `d6588d8d317e0c337b43e1dc41f2aa475e1a9dee663ce9552e039da6de1e917a` | `path_sanitization` |
| 35 | `artifacts/manifests/optuna_lgbm_m3_smoke.json` | 2,003 | `b42716f7d00c0d3c22720de59eae402197c0fb4e0b922bcb09537690f6f05624` | 1,977 | -26 | `32dcd2f9b6e7112d46b3f5cbd48f17b859965221693dc80de616d0b20e97251f` | `path_sanitization` |
| 36 | `artifacts/manifests/optuna_lgbm_m3_standard.json` | 3,695 | `1f01b5297c2ca4a4133afc49927dbe87e6d9f0dbb35db6b594eefcfd1626f679` | 3,669 | -26 | `b03987dc3135f74b64cf2c80a603df5948658e3ac69af4830b76ba0f021f79ae` | `path_sanitization` |
| 37 | `artifacts/manifests/optuna_lgbm_standard_trials.json` | 17,335 | `65589d5707761557398f47c05b75be8abbdda6768ef62390d8b75dd4098ad21e` | 17,205 | -130 | `5e7a34bbc40b6795539e8d6a5c44e70b07ba8fbca813bc84aec0a7dc26de6737` | `path_sanitization` |
| 38 | `artifacts/manifests/run_all_smoke.json` | 1,929 | `678770f9b5ef963729747d101a3b79081b9f34d85163ca63cd1df348e3c9eca3` | 1,877 | -52 | `7a35ce6330e031ead6096a15970be00186b9ecd0dc6249dcb355f646c744cbe2` | `path_sanitization` |
| 39 | `artifacts/manifests/submission_full.json` | 10,809 | `8edcc5feaef7e04538e549cc45417e412f2881878f03eaef8db39cbea10f3bb1` | 10,471 | -338 | `271227a6137069a0f93146b1089470aa0f5533d1c8458ec82e8382faa36cc420` | `path_sanitization` |
| 40 | `artifacts/manifests/submission_smoke.json` | 10,559 | `4efd09dc92419a2ebee08224c0af6a1c9516eb738dd4f6d2013da7c0fa208bbf` | 10,299 | -260 | `f606d299c0d9c68e4ebc79cc40f2f45cdc84fff0a82b44d14685e0d01bda7619` | `path_sanitization` |
| 41 | `artifacts/manifests/temporal_eval_full.json` | 7,845 | `d019609bd9f279ccfe26e06088eaa5def2e343f7bd4ecdfa2a58c395d4f24e12` | 7,741 | -104 | `e88ecf8f95d68242b8fa82c28e2c696f89d9527ba58817d764f2ca665b3abfd3` | `path_sanitization` |
| 42 | `artifacts/manifests/train_full.json` | 32,350 | `58a6fe8a128237d95c30465ebba3a4f5b7d6097263e16f97ab788306ad672275` | 32,246 | -104 | `fbf6f21951b4a5c5d4d33c46015fc6901c440ac03ed6d7302199db9d6f51f0e8` | `path_sanitization` |
| 43 | `artifacts/manifests/train_smoke.json` | 38,120 | `63d4f324ea1b4f97ace992407ab90791ece209e381f9c588a2bb5cbb5df430b0` | 38,016 | -104 | `ed8731bec35597deed382f5d5d1e26f1fe6d72bbc2b6cddc129ddf3c58802e2d` | `path_sanitization` |
| 44 | `logs/workers/academic-writer/w7_sync_inventory.md` | 6,617 | `d12cf3d84a917ea09182fcf14b7c456c24fb1c07579dc463034474772e2a16ea` | 6,551 | -66 | `765b04262e0421cfee173caf047097be3f122c091a4d13645fc29987263cb789` | `path_sanitization` |
| 45 | `logs/workers/data-eng/w7_package_zip.md` | 6,096 | `536ccba96d31a03ea51754c94d48105b8aebecba6aea31120fee93a1e64249ec` | 6,070 | -26 | `a8a2c611afb60828d57b4ddbd274fea9bbf4306e47a7391d3596652966115b5f` | `path_sanitization` |
| 46 | `logs/workers/data-eng/wave0_data_env_audit.json` | 42,946 | `721c47d54bad127a488bce4029a38dcee0ae89c8cad7cb4e966f6bf9c6e17557` | 32,646 | -10,300 | `be549edc52f58fd71838f852f6afa5f03a68db7c91bc9cb87abdf6176e2c96a4` | `path_sanitization`, `hostname_sanitization`, `private_chat_docx_redacted` |
| 47 | `logs/workers/data-eng/wave0_data_env_audit.md` | 23,212 | `6a895bb5ead2ece140ac10d929e289471c464038ccdfb019fbe72b36031006ae` | 19,470 | -3,742 | `a3068484d7278e038aa12960f88aa3c354f502152185a0619413ceb1bfe5c207` | `path_sanitization`, `hostname_sanitization`, `private_chat_docx_redacted` |
| 48 | `logs/workers/data-eng/wave0_env_setup.md` | 6,905 | `a2745686a9224a90be75e2e45fe8845ebfae46169b60a5529537a3b1797c9407` | 6,827 | -78 | `c14ae0fc3bace2e608376535c6a10f183c6e51578e47a044ebd6a4bf13a4c6c3` | `path_sanitization` |
| 49 | `logs/workers/qa-verifier/w1_g0_ab_models_audit.md` | 10,165 | `c6fc81e8778cdfe9e343531605fd50e79d2d9cd5f14ae87c6d2639d8f531e4cd` | 10,139 | -26 | `9cdc6926ff2e0a40c98f0b3616380dedf81e17beaf381490565c2021973e1623` | `path_sanitization` |
| 50 | `logs/workers/qa-verifier/wave0_contract_qa_audit.md` | 56,984 | `9a91f9723ee900110f2efc8b03d3c9d3f62a9b812c1ed3c0111c8ac9680e2253` | 56,958 | -26 | `563e5ae2f83dd8065d69515aae6e6714ecdd376617347561c755685f7b4f2aa2` | `path_sanitization` |
| 51 | `logs/workers/research-eda/wave0_ab_audit.md` | 43,006 | `1172b6faa5b9a5a8c5fd9d5e84c18aed2ba7f3462133c75e26146fb7deecb7a4` | 42,980 | -26 | `3d740bcceb1f742d27ac6d4d88af02fc2a8f430f26df20199a2ecf3327314a23` | `path_sanitization` |
| 52 | `notebooks/01_eda.ipynb` | 755,770 | `588f85e28fae7b2e91865dbc0f8f29081cf037f2668c92b4bd07c80e34728f9c` | 755,744 | -26 | `989391ebf70cf1611736f42629f318b797549a327cb3bba31c99b515f3a91e72` | `path_sanitization` |
| 53 | `notebooks/02_results_demo.ipynb` | 458,813 | `f3d7b812b26f3735b7a20a9822aa207d2a1658aaa1bbf2658f2d13b9fd6f80f5` | 458,787 | -26 | `2828f771790b6bbc2bad8a7ea2ff36f5c6aac137db134118e13e7e2666391c56` | `path_sanitization` |
| 54 | `results/ablation_D_details.csv` | 3,748 | `69b69ce04f42ceea365b40b5fadd4a414b5470d192d8da1a07b63c4573b548ef` | 3,566 | -182 | `0a3be2f7995767c544a4ea20cfe4513822fa55295097a30ba0a22ba277837c04` | `path_sanitization` |
| 55 | `results/ablation_D_details_smoke.csv` | 3,676 | `d48e1e1983a60573c1764bc9c8a713e0a30ab49a833808d791ee4b9ee4dc5049` | 3,494 | -182 | `b51f19c3f02e49d0618d5fe55f2803101ee52536f88f4a06f91024c093237bc4` | `path_sanitization` |
| 56 | `results/ablation_pipeline_details.csv` | 3,580 | `db53a466dec908b750a8b4a20def3d3c415a7317ce338271bdd42f466d9a4843` | 3,450 | -130 | `683513817d04e0fd308f3f4eb01019040d85879b9fb299faa51211c6f293ac7f` | `path_sanitization` |
| 57 | `results/error_analysis_full.json` | 14,677 | `91f75631202ef99f0b37e55d7388df7f79dbd5ac596f1d5e976a3a5d8dba3271` | 14,573 | -104 | `4912d626dcaa2bdbef317cc7b06834112b5a365038ba76f332efc3a032fa0163` | `path_sanitization` |
| 58 | `results/error_analysis_smoke.json` | 14,534 | `97c5b166c33cdc749f80d99ffcaaf22f49843eed393f26e495baa7e3fd707cd2` | 14,430 | -104 | `9bd544e7067946e21508925eaed081382057d76ab40e04b105700eed84e4bae8` | `path_sanitization` |
