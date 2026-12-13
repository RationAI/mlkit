"""Dataset registration, verification, and PROV-O document generation.

Colocates ``build_dataset_prov`` (the PROV document builder) with the
MLflow registration entry points ``register_dataset`` and ``verify_dataset``.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from typing import Any

import mlflow
import pandas as pd

from rationai.mlkit.provenance.common import (
    get_prov_prefixes,
    iso_timestamp,
    qualified,
    qualified_name,
    safe_id,
    typed_value,
)

# Tolerance (seconds) for mtime comparison — absorbs filesystem rounding and
# sub-second clock differences without masking a real change.
_MTIME_TOLERANCE_S = 1.0


# ──────────────────────────────────────────────
# PROV document builder
# ──────────────────────────────────────────────


def _get_user_tags() -> tuple[str, str, str]:
    """Read username, real_name, organization from active MLflow run tags.

    Returns (username, real_name, organization).  Falls back to
    ``mlflow.user`` / empty strings when not set.
    """
    try:
        client = mlflow.tracking.MlflowClient()
        run_id = mlflow.active_run().info.run_id
        tags = {t.key: t.value for t in client.get_run(run_id).data.tags.values()}
    except Exception:
        tags = {}

    username = tags.get("username", tags.get("mlflow.user", "unknown"))
    real_name = tags.get("real_name", username)
    organization = tags.get("organization", "")
    return username, real_name, organization


def build_dataset_prov(
    run_id: str,
    dataset_name: str,
    version: str,
    dataset_root: str,
    num_samples: int,
    num_positive: int,
    num_negative: int,
    file_sizes: dict[str, int],
    manifest_path: str | None = None,
    prov_prefixes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a PROV document for a dataset registration run.

    Produces a ``dataset`` entity (``sosa:Sample``) linked to the
    registration activity and metadata bundle.  Reads user info from
    the active MLflow run's tags to create an agent and associate it
    via ``prov:wasAssociatedWith``.
    """
    prefixes = prov_prefixes or get_prov_prefixes()

    username, real_name, organization = _get_user_tags()

    # ── AGENT (from MLflow tags) ─────────────────────
    agent_local = safe_id(f"user_{username}")
    agent_id = qualified("gen", agent_local)

    agent_props: dict[str, list[Any]] = {}
    agent_props["schema:name"] = typed_value(real_name)
    if organization:
        agent_props["schema:affiliation"] = typed_value(organization)
    agent_props["prov:type"] = [qualified_name("schema", "Person")]

    run_act_local = safe_id(f"run_{run_id}")
    run_act_id = qualified("gen", run_act_local)

    ds_local = safe_id(f"dataset_{dataset_name}_{version.replace('.', '_')}")
    ds_id = qualified("gen", ds_local)

    meta_local = run_id
    meta_id = qualified("meta", meta_local)

    main_act_local = f"DatasetReg_{run_id[:8]}"
    main_act_id = qualified("blank", main_act_local)

    entities: dict[str, dict[str, Any]] = {}
    activities: dict[str, dict[str, Any]] = {}
    agents: dict[str, dict[str, Any]] = {agent_id: agent_props}
    used: dict[str, dict[str, Any]] = {}
    was_generated_by: dict[str, dict[str, Any]] = {}
    was_associated_with: dict[str, dict[str, Any]] = {}

    rel_counter = [0]

    def _blank_rel_id() -> str:
        rid = f"_:n{rel_counter[0]}"
        rel_counter[0] += 1
        return rid

    now = iso_timestamp()

    # ── DATASET ENTITY ───────────────────────────────────
    ds_props: dict[str, list[Any]] = {
        "schema:name": typed_value(dataset_name),
        "prov:type": [qualified_name("sosa", "Sample")],
        "dct:description": typed_value(
            f"Dataset {dataset_name} v{version} ({num_samples} samples)",
        ),
    }
    if manifest_path:
        ds_props["schema:url"] = typed_value(manifest_path)
    entities[ds_id] = ds_props

    # ── ACTIVITY (the registration action) ────────────────
    run_activity: dict[str, Any] = {}
    run_activity["prov:type"] = [qualified_name("schema", "Action")]
    run_activity["prov:startTime"] = [now]
    run_activity["prov:endTime"] = [now]
    run_activity["schema:name"] = typed_value(f"Register dataset {dataset_name}")
    run_activity["gen:dataset_name"] = typed_value(dataset_name)
    run_activity["gen:dataset_version"] = typed_value(version)
    activities[run_act_id] = run_activity

    # ── USED (activity consumed the dataset entity) ──────
    used[_blank_rel_id()] = {
        "prov:activity": run_act_id,
        "prov:entity": ds_id,
    }

    # ── CPM METADATA ENTITY ───────────────────────────────
    meta_entity: dict[str, list[Any]] = {}
    meta_entity["prov:type"] = [qualified_name("cpm", "BundleMetadata")]
    meta_entity["gen:dataset_name"] = typed_value(dataset_name)
    meta_entity["gen:dataset_version"] = typed_value(version)
    meta_entity["gen:dataset_root"] = typed_value(dataset_root)
    meta_entity["gen:num_samples"] = typed_value(str(num_samples))
    meta_entity["gen:num_positive"] = typed_value(str(num_positive))
    meta_entity["gen:num_negative"] = typed_value(str(num_negative))
    if manifest_path:
        meta_entity["gen:manifest_path"] = typed_value(manifest_path)

    file_sizes_str = json.dumps(file_sizes)
    meta_entity["gen:file_sizes"] = [file_sizes_str]
    entities[meta_id] = meta_entity

    # ── CPM MAIN ACTIVITY ────────────────────────────────
    main_activity: dict[str, Any] = {}
    main_activity["prov:type"] = [qualified_name("cpm", "mainActivity")]
    main_activity["cpm:referencedMetaBundleId"] = [
        {"type": "prov:QUALIFIED_NAME", "$": meta_id},
    ]
    main_activity["dct:hasPart"] = [
        {"type": "prov:QUALIFIED_NAME", "$": run_act_id},
    ]
    activities[main_act_id] = main_activity

    # ── RELATIONSHIPS ─────────────────────────────────────
    was_associated_with[_blank_rel_id()] = {
        "prov:activity": run_act_id,
        "prov:agent": agent_id,
    }
    was_generated_by[_blank_rel_id()] = {
        "prov:entity": meta_id,
        "prov:activity": run_act_id,
    }

    # ── ASSEMBLE BUNDLE ───────────────────────────────────
    inner: dict[str, Any] = {"prefix": prefixes}
    if entities:
        inner["entity"] = entities
    if activities:
        inner["activity"] = activities
    if agents:
        inner["agent"] = agents
    if used:
        inner["used"] = used
    if was_generated_by:
        inner["wasGeneratedBy"] = was_generated_by
    if was_associated_with:
        inner["wasAssociatedWith"] = was_associated_with

    bundle_key = f"storage:{run_id}"
    return {"bundle": {bundle_key: inner}}


# ──────────────────────────────────────────────
# MLflow registration & verification helpers
# ──────────────────────────────────────────────


def lookup_experiment(name: str) -> str | None:
    """Return the MLflow experiment ID for *name*, or None."""
    exp = mlflow.get_experiment_by_name(name)
    return exp.experiment_id if exp else None


def lookup_dataset_run() -> str | None:
    """Return the latest Dataset_Registry run ID.

    Falls back to the most recent run so that workflows with only one
    registered dataset still work.
    """
    exp_id = lookup_experiment("Dataset_Registry")
    if exp_id is None:
        return None

    runs_df = mlflow.search_runs(
        experiment_ids=[exp_id],
        order_by=["start_time DESC"],
    )
    if pd.DataFrame(runs_df).empty:
        return None

    return pd.DataFrame(runs_df).iloc[0]["run_id"]


def detect_manifest() -> tuple[str | None, str | None]:
    """Walk data/ looking for manifest.csv.

    Returns (manifest_path, data_root) or (None, None).
    """
    for root_dir in ("data", "test_data", "."):
        for dirpath, _, filenames in os.walk(root_dir):
            if "manifest.csv" in filenames:
                return (
                    os.path.join(dirpath, "manifest.csv"),
                    os.path.dirname(
                        os.path.abspath(
                            os.path.join(dirpath, "manifest.csv"),
                        )
                    ),
                )
    return None, None


# ──────────────────────────────────────────────
# Manifest loading (shared with ProvenanceCallback)
# ──────────────────────────────────────────────


def load_manifest(manifest_path: str, data_root: str) -> list[dict[str, Any]]:
    """Load a manifest.csv and resolve WSI paths.

    Returns a list of dicts with keys ``path`` (absolute) and ``label``.

    Shared by ``register_dataset``, ``verify_dataset``, and
    ``ProvenanceCallback`` to avoid duplicating the CSV iteration pattern.
    """
    df = pd.read_csv(manifest_path)
    samples: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        rel = row["wsi_path"]
        full = os.path.join(data_root, rel) if not os.path.isabs(rel) else rel
        samples.append({"path": full, "label": int(row["cancer"])})
    return samples


# ──────────────────────────────────────────────
# Dataset verification
# ──────────────────────────────────────────────


def verify_dataset(
    manifest_path: str | None = None,
    data_root: str | None = None,
) -> dict[str, Any]:
    """Public entry point — verify the current dataset against MLflow.

    Auto-detects the manifest if *manifest_path* is not given.

    Returns a dict with keys::

        {
            "verified": bool,
            "file_sizes_match": bool | None,
            "file_mtimes_match": bool | None,
            "files_missing": int,
            "files_total": int,
            "details": list[str],
        }
    """
    if manifest_path is None:
        manifest_path, data_root = detect_manifest()

    if manifest_path is None:
        return {
            "verified": False,
            "dataset_run_id": None,
            "file_sizes_match": None,
            "file_mtimes_match": None,
            "files_missing": 0,
            "files_total": 0,
            "details": ["No manifest.csv found — skipping verification"],
        }

    if data_root is None:
        data_root = os.path.dirname(os.path.abspath(manifest_path))

    dataset_run_id = lookup_dataset_run()
    return verify_manifest(manifest_path, data_root, dataset_run_id)


def verify_manifest(
    manifest_path: str,
    data_root: str,
    dataset_run_id: str | None,
) -> dict[str, Any]:
    """Verify the current dataset against the registered version in MLflow.

    Fingerprint is size + mtime (see plan): sizes are compared exactly, mtimes
    within ``_MTIME_TOLERANCE_S``.  A mismatch on either means the file changed
    since registration.

    Checks:
      1. Per-file sizes match (file-level integrity)
      2. Per-file mtimes match within tolerance (change detection)
      3. All WSI files exist on disk

    ``file_mtimes_match`` is None when the registered run has no mtime tag
    (older registration) — verification then falls back to size-only.

    Returns a dict with verification results.
    """
    result: dict[str, Any] = {
        "verified": False,
        "dataset_run_id": dataset_run_id,
        "file_sizes_match": None,
        "file_mtimes_match": None,
        "files_missing": 0,
        "files_total": 0,
        "details": [],
    }

    if not dataset_run_id:
        result["details"].append(
            "No Dataset_Registry run found — skipping verification"
        )
        return result

    # Fetch registered metadata
    try:
        reg_run = mlflow.get_run(dataset_run_id)
        reg_tags = reg_run.data.tags
        reg_file_sizes_str = reg_tags.get("file_sizes", "")
        reg_file_mtimes_str = reg_tags.get("file_mtimes", "")
        reg_file_sizes = json.loads(reg_file_sizes_str) if reg_file_sizes_str else {}
        reg_file_mtimes = json.loads(reg_file_mtimes_str) if reg_file_mtimes_str else {}
    except Exception as e:
        result["details"].append(f"Failed to fetch Dataset_Registry run: {e}")
        return result

    samples = load_manifest(manifest_path, data_root)
    curr_file_sizes: dict[str, int] = {}
    curr_file_mtimes: dict[str, float] = {}
    for s in samples:
        basename = os.path.basename(s["path"])
        if os.path.isfile(s["path"]):
            st = os.stat(s["path"])
            curr_file_sizes[basename] = st.st_size
            curr_file_mtimes[basename] = st.st_mtime
        else:
            curr_file_sizes[basename] = -1  # missing
            curr_file_mtimes[basename] = -1  # missing

    manifest_match = set(curr_file_sizes) == set(reg_file_sizes)
    if not manifest_match:
        result["details"].append(
            f"File manifest mismatch: expected {len(reg_file_sizes)} file(s), found {len(curr_file_sizes)} file(s)"
        )
    sizes_match = all(
        curr_file_sizes.get(k) == reg_file_sizes[k] for k in reg_file_sizes
    )
    result["file_sizes_match"] = manifest_match and sizes_match

    if not result["file_sizes_match"]:
        mismatched = [
            name
            for name in reg_file_sizes
            if curr_file_sizes.get(name) != reg_file_sizes[name]
        ]
        if mismatched:
            result["details"].append(
                f"File size mismatch on {len(mismatched)} file(s): "
                + ", ".join(sorted(mismatched)[:5])
                + ("…" if len(mismatched) > 5 else ""),
            )

    # ── mtime comparison (None → registered run predates mtime capture) ──
    if reg_file_mtimes:
        mtimes_match = set(curr_file_mtimes) == set(reg_file_mtimes) and all(
            abs(curr_file_mtimes.get(k, -1.0) - reg_file_mtimes[k])
            <= _MTIME_TOLERANCE_S
            for k in reg_file_mtimes
        )
        result["file_mtimes_match"] = mtimes_match
        if not mtimes_match:
            mismatched = [
                name
                for name in reg_file_mtimes
                if abs(curr_file_mtimes.get(name, -1.0) - reg_file_mtimes[name])
                > _MTIME_TOLERANCE_S
            ]
            if mismatched:
                result["details"].append(
                    f"File mtime mismatch on {len(mismatched)} file(s): "
                    + ", ".join(sorted(mismatched)[:5])
                    + ("…" if len(mismatched) > 5 else ""),
                )
    # else: file_mtimes_match stays None → size-only verification

    missing = sum(1 for s in samples if not os.path.isfile(s["path"]))
    result["files_total"] = len(samples)
    result["files_missing"] = missing

    if missing > 0:
        result["details"].append(f"{missing}/{len(samples)} WSI files missing on disk")

    # mtime of None (unknown) is treated as "no extra signal", not a failure.
    mtime_ok = result["file_mtimes_match"] in (True, None)
    result["verified"] = result["file_sizes_match"] and mtime_ok and missing == 0

    if result["verified"]:
        result["details"].append("✅ Dataset verified — matches registered version")
    else:
        result["details"].append("❌ Dataset verification FAILED")

    return result


# ──────────────────────────────────────────────
# Fingerprint-based registration (size + mtime)
# ──────────────────────────────────────────────


def register_dataset(
    dataset_dir: str,
    dataset_name: str | None = None,
    version: str = "1.0.0",
    experiment_name: str = "Dataset_Registry",
) -> str:
    """Register a dataset in MLflow's Dataset_Registry experiment.

    Captures per-file metadata (size, last modified) and stores it as tags
    so future training runs can inspect the exact state of the data.

    Args:
        dataset_dir: Path to the dataset root (must contain manifest.csv).
        dataset_name: Human-readable name (defaults to directory basename).
        version: Dataset version string.
        experiment_name: MLflow experiment for registration.

    Returns:
        The run_id of the registration run.

    Example:
        from rationai.mlkit.provenance import register_dataset

        run_id = register_dataset("data/pato_cohort_01", version="2.0")
        print(f"Registered as {run_id}")
    """
    dataset_dir = os.path.abspath(dataset_dir)
    manifest_path = os.path.join(dataset_dir, "manifest.csv")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            f"No manifest.csv found in {dataset_dir}. "
            "Dataset registration requires a manifest.csv file.",
        )

    if dataset_name is None:
        dataset_name = os.path.basename(dataset_dir)

    samples = load_manifest(manifest_path, dataset_dir)
    file_sizes = {}
    file_mtimes = {}

    for s in samples:
        basename = os.path.basename(s["path"])
        if os.path.isfile(s["path"]):
            st = os.stat(s["path"])
            file_sizes[basename] = st.st_size
            file_mtimes[basename] = st.st_mtime
        else:
            file_sizes[basename] = -1
            file_mtimes[basename] = -1

    mlflow.set_experiment(experiment_name)
    run = mlflow.start_run(run_name=f"Dataset_{dataset_name}_{version}")
    run_id = run.info.run_id
    run_active = True

    try:
        # ── Environment + user tags ────────────────────────
        from rationai.mlkit.provenance.environment import capture_environment

        capture_environment(snapshot_env=False)

        mlflow.log_params(
            {
                "dataset_root": dataset_dir,
                "num_samples": len(samples),
                "num_positive": sum(1 for s in samples if s["label"] == 1),
                "num_negative": sum(1 for s in samples if s["label"] == 0),
            }
        )

        mlflow.set_tags(
            {
                "dataset_name": dataset_name,
                "version": version,
                "file_sizes": json.dumps(file_sizes),
                "file_mtimes": json.dumps(file_mtimes),
            }
        )

        # ── PROV-O document ────────────────────────────────
        prov_doc = build_dataset_prov(
            run_id=run_id,
            dataset_name=dataset_name,
            version=version,
            dataset_root=dataset_dir,
            num_samples=len(samples),
            num_positive=sum(1 for s in samples if s["label"] == 1),
            num_negative=sum(1 for s in samples if s["label"] == 0),
            file_sizes=file_sizes,
            manifest_path=manifest_path,
        )

        prov_dir = f"_dataset_prov_{uuid.uuid4().hex[:8]}"
        os.makedirs(prov_dir, exist_ok=True)
        prov_path = os.path.join(prov_dir, "prov.json")
        try:
            with open(prov_path, "w") as f:
                json.dump(prov_doc, f, indent=2)
            mlflow.log_artifact(prov_path, artifact_path="provenance")
        finally:
            shutil.rmtree(prov_dir, ignore_errors=True)

        # ── Legacy dataset provenance JSON (backward compat) ──
        legacy_prov_dir = f"_dataset_legacy_{uuid.uuid4().hex[:8]}"
        os.makedirs(legacy_prov_dir, exist_ok=True)
        legacy_path = os.path.join(legacy_prov_dir, "dataset_provenance.json")
        try:
            with open(legacy_path, "w") as f:
                json.dump(
                    {
                        "dataset_name": dataset_name,
                        "version": version,
                        "dataset_root": dataset_dir,
                        "file_sizes": file_sizes,
                        "file_mtimes": file_mtimes,
                        "num_samples": len(samples),
                    },
                    f,
                    indent=2,
                )
            mlflow.log_artifact(legacy_path, artifact_path="provenance")
        finally:
            shutil.rmtree(legacy_prov_dir, ignore_errors=True)
    finally:
        if run_active:
            mlflow.end_run()

    print(f"  [register_dataset] {dataset_name} v{version} → run_id={run_id}")
    return run_id


# ──────────────────────────────────────────────
# Backward-compatible private aliases (pre-0.5 names)
# ──────────────────────────────────────────────

_detect_manifest = detect_manifest
_lookup_experiment = lookup_experiment
_lookup_dataset_run = lookup_dataset_run
_verify_dataset = verify_manifest
