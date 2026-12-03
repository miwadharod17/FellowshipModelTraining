
from common.manifest import (
    add_entry,
    load_manifest,
    calculate_sha256,
)

entry = add_entry(
    file_path="out/packs/test_tree_pack.bin",
    artifact_type="pack",
    inputs=[
        {
            "name": "features",
            "shape": [None, 2],
            "dtype": "float32",
            "range": [-5.0, 5.0],
        }
    ],
    outputs=[
        {
            "name": "class_distribution",
            "shape": [3, 2],
        }
    ],
    labels=["class_0", "class_1"],
    preprocessing="No preprocessing.",
    engine="engine_tree_b1.tflite",
)

print("Manifest entry created!")
print("ID:", entry["id"])
print("SHA256:", entry["sha256"])

manifest = load_manifest("out/manifest_a.json")

assert len(manifest["entries"]) >= 1
saved_entry = next(
    item for item in manifest["entries"]
    if item["id"] == entry["id"]
)

expected_hash = calculate_sha256("out/packs/test_tree_pack.bin")

assert saved_entry["sha256"] == expected_hash
assert entry["sha256"] == expected_hash

print("Manifest test passed!")
