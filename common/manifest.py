
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "out"

PERSON_MANIFEST = OUTPUT_DIR / "manifest_a.json"
FINAL_MANIFEST = OUTPUT_DIR / "manifest.json"


def calculate_sha256(file_path):
    """Calculate SHA-256 checksum of a file."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def sha256_of(path):
    """Backward-compatible SHA-256 helper for existing DL scripts."""
    return calculate_sha256(path)


def load_manifest(path):
    """Load a Person A manifest or return an empty manifest."""
    path = Path(path)

    if not path.exists() or path.stat().st_size == 0:
        return {"entries": []}

    with path.open("r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        return {"entries": []}

    try:
        manifest = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Manifest contains invalid JSON: {path}"
        ) from e

    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid manifest structure: {path}")

    if not isinstance(manifest.get("entries"), list):
        raise ValueError(f"Invalid manifest format: {path}")

    return manifest


def save_manifest(manifest, path=PERSON_MANIFEST):
    """Save manifest as formatted JSON."""
    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


# ---------------------------------------------------------
# PERSON A: ML MANIFEST IMPLEMENTATION
# ---------------------------------------------------------

def _add_ml_entry(
    file_path,
    artifact_type,
    inputs=None,
    outputs=None,
    labels=None,
    preprocessing="None",
    engine=None,
    version=1,
    manifest_path=None,
):
    """Register a delivered ML artifact in a specified manifest."""

    file_path = Path(file_path)

    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    if artifact_type not in {"model", "engine", "pack"}:
        raise ValueError(
            "artifact_type must be model, engine or pack."
        )

    if version < 1:
        raise ValueError("Version must be >= 1.")

    entry = {
        "id": file_path.stem,
        "type": artifact_type,
        "version": version,
        "file": file_path.name,
        "sha256": calculate_sha256(file_path),
        "inputs": inputs or [],
        "outputs": outputs or [],
        "labels": labels or [],
        "preprocessing": preprocessing,
    }

    if artifact_type == "pack":
        if not engine:
            raise ValueError(
                "Pack entries must specify their engine."
            )
        entry["engine"] = engine

    manifest_path = Path(manifest_path or PERSON_MANIFEST)

    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path

    manifest = load_manifest(manifest_path)

    existing_index = next(
        (
            i for i, old in enumerate(manifest["entries"])
            if old["id"] == entry["id"]
        ),
        None,
    )

    if existing_index is None:
        manifest["entries"].append(entry)
    else:
        manifest["entries"][existing_index] = entry

    save_manifest(manifest, manifest_path)

    return entry


# ---------------------------------------------------------
# BACKWARD COMPATIBILITY: EXISTING DL SCRIPTS
# ---------------------------------------------------------

def make_entry(
    name,
    path,
    type_,
    inputs,
    outputs,
    preprocessing,
    labels=None,
    engine=None,
    version=1,
):
    """Build a legacy DL manifest entry."""

    entry = {
        "id": name,
        "type": type_,
        "version": version,
        "file": Path(path).name,
        "sha256": sha256_of(path),
        "inputs": inputs,
        "outputs": outputs,
        "labels": labels,
        "preprocessing": preprocessing,
    }

    if engine:
        entry["engine"] = engine

    return entry


def add_entry(*args, **kwargs):
    """
    Support both manifest interfaces.

    Legacy DL:
        add_entry(entry, part_file)

    Person A ML:
        add_entry(file_path, artifact_type, ...)
    """

    if args and isinstance(args[0], dict):
        if len(args) != 2 or kwargs:
            raise TypeError(
                "Legacy add_entry expects exactly (entry, part_file)."
            )

        entry, part_file = args

        part_file = Path(part_file)

        if not part_file.is_absolute():
            part_file = PROJECT_ROOT / part_file

        entries = []

        if part_file.exists():
            with part_file.open("r", encoding="utf-8") as f:
                entries = json.load(f)

        if not isinstance(entries, list):
            raise ValueError(
                f"Legacy manifest must contain a JSON list: {part_file}"
            )

        entries = [
            old for old in entries
            if old["id"] != entry["id"]
        ]

        entries.append(entry)

        part_file.parent.mkdir(parents=True, exist_ok=True)

        with part_file.open("w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)

        return entry

    return _add_ml_entry(*args, **kwargs)


# ---------------------------------------------------------
# LEGACY DL MANIFEST MERGER
# ---------------------------------------------------------

def join_manifest(out="out/manifest.json"):
    """
    Backward-compatible merger.

    Reads both legacy list manifests and Person A's
    object-based manifest.

    Writes the legacy {"files": [...]} format.
    """

    entries = []

    for path in sorted(OUTPUT_DIR.glob("manifest_[abc].json")):
        with path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        if isinstance(manifest, list):
            current_entries = manifest
        elif isinstance(manifest, dict):
            current_entries = manifest.get("entries", [])
        else:
            raise ValueError(
                f"Invalid manifest format: {path}"
            )

        entries.extend(current_entries)

    ids = [entry["id"] for entry in entries]

    duplicates = {
        item for item in ids if ids.count(item) > 1
    }

    if duplicates:
        raise ValueError(
            f"Duplicate IDs: {duplicates}"
        )

    output_path = Path(out)

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump({"files": entries}, f, indent=2)

    print(
        len(entries),
        "entries written to",
        output_path,
    )


# ---------------------------------------------------------
# PERSON A: UNIFIED MANIFEST MERGER
# ---------------------------------------------------------

def merge_manifests(
    manifest_paths=None,
    output_path=FINAL_MANIFEST,
):
    """
    Merge manifests A, B and C.

    Supports:
      - Person A/B object format: {"entries": [...]}
      - Legacy DL list format: [...]

    Writes the unified {"entries": [...]} format.
    """

    if manifest_paths is None:
        manifest_paths = [
            OUTPUT_DIR / "manifest_a.json",
            OUTPUT_DIR / "manifest_b.json",
            OUTPUT_DIR / "manifest_c.json",
        ]

    combined = {"entries": []}
    seen_ids = set()

    for path in manifest_paths:
        path = Path(path)

        if not path.exists():
            continue

        with path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        if isinstance(manifest, list):
            entries = manifest
        elif isinstance(manifest, dict):
            entries = manifest.get("entries", [])
        else:
            raise ValueError(
                f"Invalid manifest format: {path}"
            )

        for entry in entries:
            artifact_id = entry["id"]

            if artifact_id in seen_ids:
                raise ValueError(
                    f"Duplicate artifact ID: {artifact_id}"
                )

            seen_ids.add(artifact_id)
            combined["entries"].append(entry)

    save_manifest(combined, output_path)

    return combined
