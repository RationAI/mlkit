# Provenance release plan

Branch: `feature/prov`. Date: 2026-12-10.

**Rule:** data inside MLflow is pinned by reference (write-once, no fingerprint). Data
outside MLflow (slides) is fingerprinted with **size + mtime** (decision: no content hash
this round). Intermediates (tiles, embeddings) are never fingerprinted — derived from
source + recorded transforms. Verify per run that loads the dataset.

**Decision (2026-12-10):** the library's per-run `.prov.json` artifacts are write-only
(nothing reads them, incl. the tool) → ignore/drop them. The final PROV/CPM JSON is built
by `provenance.py` (tool, on `prov-borisim`, WIP) from raw MLflow runs. So no library-side
CPM conformance work (former point 4) — the tool already carries the fixes in the WIP.

## Changes

- [x] **1. Size+mtime fingerprint, enforced at training** — registration already logs
      `file_sizes` + `file_mtimes`; enforcement already exists (`fail_fast=True` raises
      at `on_fit_start`). The only gap: `verify_manifest` compares size but **never
      mtime** — add the mtime comparison (small tolerance, e.g. 1 s, for fs rounding),
      add `file_mtimes_match` to the result + a logged MLflow param. Mismatch = changed.
      Fix the stale "Hash-based registration (preferred)" section header.
      **Accepted limits (no content hash):** re-copy without mtime preservation → false
      failure; same-length tamper + mtime reset (`touch -r`) → false pass. Practical
      fingerprint, not proof.
- [x] **2. Input weights** — when a run trains from a checkpoint, record where it came
      from as an MLflow tag/param: `mlflow-artifacts:/<run_id>/<path>` if from an
      upstream run, else source path. The tool reads this when building the final JSON.
      Needs a small opt-in param on `ProvenanceCallback` (can't auto-detect — model code
      is user code).
- [x] **3. Code pin** — record git commit + dirty state per run (removed in 4411af9/
      c9ca6ec; docstring at provenance.py:7 is stale). Fallback: mlkit version + script
      path when cwd isn't a git checkout.
- [x] **4. Decorator for step functions** — a `@track_provenance`-style decorator that
      wraps `log_provenance`: captures function name, args (scalars as-is, DataFrames as
      row counts/labels, `mlflow-artifacts:` URIs as-is), env, and the return value, then
      calls `log_provenance` internally — users decorate, never call. For plain functions
      between steps (preprocessing, splitting, export). Semantic roles (which arg is a
      dataset vs a checkpoint) stay declared, not guessed.
- [x] **5. Default provenance callbacks in mlkit `Trainer`** —
      `rationai/mlkit/lightning/trainer.py` already normalizes callbacks and receives
      `ckpt_path` in `_run` (incl. `mlflow-artifacts:` URIs): inject
      `EnvironmentCallback` + `DatasetVerificationCallback` + `ProvenanceCallback` by
      default when the user doesn't pass them, and auto-record `ckpt_path` as the input
      weight source (covers change 2's MLflow-resume case for free). Only works through
      mlkit's `Trainer`, not raw `pl.Trainer`.
- [x] **6. Provenance flag on `autolog` (merged, default OFF)** —
      `@autolog(provenance=True)` or `@autolog(provenance={opts})` calls
      `log_provenance` after the stage returns (best-effort, never breaks the run); the
      return value is the output when it is a DataFrame/dict-of-DataFrames. One
      decorator/import instead of two; `@track_provenance` stays for non-autolog
      functions. Pilot: dysplasia `create_dataset` (run 733c94cd, Default experiment).

## Verify

- [x] Register → verify ✅ → tamper → ❌, end-to-end on the huncrc embeddings bundle
      (6 slides, /tmp/provtest-dysplasia/data, 2026-12-13): registration `19dbfa6e`
      (+ earlier `fea8216c`) in Dataset_Registry; clean train `911f1bb8` = VERIFIED
      (sizes+mtime match, 0 missing); touch-tamper `f18c61c5` = MISMATCH + fail-fast
      abort at `on_fit_start`. Size-tamper variant not run (same code path; a
      corrupted-parquet run showed the check fires before data load). MLflow:
      `MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow` (old in-cluster host is
      dead), runs in Default (+ one registration per run in Dataset_Registry,
      user-approved), venv `.venv`.
- [x] Pseudo-pipeline + tool: `📂 Dataset Creation` (81d790f4) → `📦 Bundle Building`
      (3517e537, `+input_ref=` on config, `@autolog(provenance=True)`) → train
      (911f1bb8, `input_ref` param). `provenance.py` walks the 3-run chain, CPM JSON
      (6 ent/4 act/2 agent), PNG via /home/jovyan/local/bin/dot, PROV-N. Note:
      `gen:org_RationAI` has `cpm:contactId TODO:contactId` placeholder. Lesson:
      register the dataset AFTER the final bundle exists (fingerprint = final mtimes).
- [ ] Then: version bump, release (PR to master — CI only runs there — or tag on branch).

## Housekeeping

- [ ] Commit the uncommitted WIP on `prov-borisim` first (it's the only copy of the
      REVISION-2026-10-20 tool work).
- [ ] Decide fate of `prov-borisim` junk (weights.pt, local_mlruns, .docx).

## Out of scope

Tile/embedding hashing, model-output hashing, **sha256 content hashing** (revisit when
MLflow-pinned loading lands — Jan's storage workstream), mid-run checks, CPM-store
integration.

## Open questions

1. How are checkpoints passed in today (for change 2)?
