
import hashlib
import json
from pathlib import Path

from common.packs import read_pack
from common.manifest import load_manifest, merge_manifests


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "out"
PACK_DIR = OUT / "packs"
ENGINE_DIR = OUT / "models"
GOLDEN_DIR = OUT / "golden"
METRICS_DIR = OUT / "metrics"

MANIFEST_PATH = OUT / "manifest_a.json"

EXPECTED_ENGINES = [
    "engine_tree_b1",
    "engine_tree_b2500",
    "engine_projection_b1",
    "engine_projection_b2500",
]

EXPECTED_PACKS = [
    # ML-1: Decision Trees
    "ml1_moons_gini_leaf1",
    "ml1_moons_gini_leaf5",
    "ml1_moons_gini_leaf20",
    "ml1_moons_entropy_leaf1",
    "ml1_moons_entropy_leaf5",
    "ml1_moons_entropy_leaf20",
    "ml1_moons_gain_ratio_leaf1",
    "ml1_moons_gain_ratio_leaf5",
    "ml1_moons_gain_ratio_leaf20",

    # ML-5: PCA
    "ml5_wine_scaled",
    "ml5_wine_unscaled",
    "ml5_digits8_centered",
    "ml5_mnist_pca32",

    # ML-10: Random Forest
    "ml10_bc_m1",
    "ml10_bc_m5",
    "ml10_bc_m30",
    "ml10_moons_m1",
    "ml10_moons_m2",

    # ML-11: Gradient Boosting
    "ml11_gb_eta005_sub10",
    "ml11_gb_eta005_sub05",
    "ml11_gb_eta03_sub10",
    "ml11_gb_eta03_sub05",
    "ml11_gb_eta10_sub10",
    "ml11_gb_eta10_sub05",

    # ML-11: AdaBoost
    "ml11_adaboost_moons",
]


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_engines():
    print("\nChecking engines...")

    for name in EXPECTED_ENGINES:
        path = ENGINE_DIR / f"{name}.tflite"

        check(path.is_file(), f"Missing engine: {path}")
        check(path.stat().st_size > 0, f"Empty engine: {path}")

        print(f"PASS: {name}")


def verify_packs():
    print("\nChecking packs...")

    for name in EXPECTED_PACKS:
        prefix = PACK_DIR / name
        binary = prefix.with_suffix(".bin")
        metadata_file = prefix.with_suffix(".json")

        check(binary.is_file(), f"Missing pack: {binary}")
        check(metadata_file.is_file(), f"Missing metadata: {metadata_file}")

        arrays, metadata = read_pack(str(prefix))

        check(bool(arrays), f"No arrays in {name}")
        check(isinstance(metadata, dict), f"Invalid metadata: {name}")

        print(
            f"PASS: {name} "
            f"({metadata.get('algorithm', metadata.get('criterion', 'pack'))})"
        )


def verify_golden_files():
    print("\nChecking golden files...")

    for name in EXPECTED_PACKS:
        input_path = GOLDEN_DIR / f"{name}_golden_in.npy"
        output_path = GOLDEN_DIR / f"{name}_golden_out.npy"

        check(input_path.is_file(), f"Missing golden input: {input_path}")
        check(output_path.is_file(), f"Missing golden output: {output_path}")

        print(f"PASS: {name}")


def verify_metrics():
    print("\nChecking metrics...")

    for name in EXPECTED_PACKS:
        path = METRICS_DIR / f"{name}_metrics.json"

        check(path.is_file(), f"Missing metrics: {path}")

        with open(path, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        required = {"name", "date", "seed", "dataset", "settings"}

        check(
            required.issubset(metrics),
            f"Missing common metric keys: {name}",
        )

        check(
            metrics["name"] == name,
            f"Incorrect metrics name: {name}",
        )

        print(f"PASS: {name}")


def verify_manifest():
    print("\nChecking manifest...")

    manifest = load_manifest(MANIFEST_PATH)
    entries = manifest["entries"]

    by_id = {}

    for entry in entries:
        artifact_id = entry["id"]

        check(
            artifact_id not in by_id,
            f"Duplicate manifest ID: {artifact_id}",
        )

        by_id[artifact_id] = entry

        file_path = OUT / entry["file"]

        # Entries use the filename only, so search expected artifact dirs.
        if not file_path.is_file():
            candidates = [
                ENGINE_DIR / entry["file"],
                PACK_DIR / entry["file"],
            ]

            file_path = next(
                (candidate for candidate in candidates if candidate.is_file()),
                None,
            )

        check(
            file_path is not None and file_path.is_file(),
            f"Manifest file missing: {entry['file']}",
        )

        actual_hash = sha256(file_path)

        check(
            actual_hash == entry["sha256"],
            f"SHA-256 mismatch: {artifact_id}",
        )

    expected_ids = set(EXPECTED_ENGINES + EXPECTED_PACKS)

    missing = expected_ids - set(by_id)

    check(
        not missing,
        f"Missing manifest entries: {sorted(missing)}",
    )

    for name in EXPECTED_ENGINES:
        check(
            by_id[name]["type"] == "engine",
            f"Incorrect engine type: {name}",
        )

    for name in EXPECTED_PACKS:
        check(
            by_id[name]["type"] == "pack",
            f"Incorrect pack type: {name}",
        )

    print("Manifest entries:", len(entries))
    print("Expected Person A entries:", len(expected_ids))
    print("All expected entries and checksums verified.")


def main():
    print("=" * 65)
    print("PERSON A FINAL ARTIFACT AUDIT")
    print("=" * 65)

    verify_engines()
    verify_packs()
    verify_golden_files()
    verify_metrics()
    verify_manifest()

    print("\n" + "=" * 65)
    print("MERGING FINAL MANIFEST")
    print("=" * 65)

    combined = merge_manifests()

    print(
        "Combined manifest entries:",
        len(combined["entries"]),
    )

    print("\nALL PERSON A AUDIT CHECKS PASSED.")


if __name__ == "__main__":
    main()
