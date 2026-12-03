
import json
from pathlib import Path

import numpy as np


def write_pack(prefix, arrays, meta=None):
    """
    Write a pack as:
        prefix.bin
        prefix.json

    All arrays are stored as little-endian float32.
    JSON offsets are measured in float32 elements.
    """
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    if not arrays:
        raise ValueError("A pack must contain at least one array.")

    if meta is None:
        meta = {}

    index = []
    offset = 0

    bin_path = prefix.with_suffix(".bin")
    json_path = prefix.with_suffix(".json")

    with bin_path.open("wb") as f:
        for name, arr in arrays.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Array names must be non-empty strings.")

            a = np.asarray(arr, dtype="<f4")

            if not np.all(np.isfinite(a)):
                raise ValueError(
                    f"Array '{name}' contains NaN or infinite values."
                )

            f.write(a.tobytes(order="C"))

            index.append({
                "name": name,
                "shape": list(a.shape),
                "offset": offset,
            })

            offset += a.size

    info = {
        "arrays": index,
        "meta": meta,
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    return bin_path, json_path


def read_pack(prefix):
    """
    Read a pack written by write_pack().

    Returns:
        arrays: dictionary of NumPy float32 arrays
        meta: metadata dictionary
    """
    prefix = Path(prefix)

    bin_path = prefix.with_suffix(".bin")
    json_path = prefix.with_suffix(".json")

    if not bin_path.exists():
        raise FileNotFoundError(bin_path)

    if not json_path.exists():
        raise FileNotFoundError(json_path)

    with json_path.open("r", encoding="utf-8") as f:
        info = json.load(f)

    if "arrays" not in info or "meta" not in info:
        raise ValueError("Invalid pack JSON structure.")

    data = np.fromfile(bin_path, dtype="<f4")

    output = {}
    previous_end = 0

    for entry in info["arrays"]:
        name = entry["name"]
        shape = tuple(entry["shape"])
        offset = int(entry["offset"])

        if offset < 0:
            raise ValueError(f"Negative offset for '{name}'.")

        size = int(np.prod(shape, dtype=np.int64))

        if size < 0 or offset + size > data.size:
            raise ValueError(f"Invalid array bounds for '{name}'.")

        if offset < previous_end:
            raise ValueError(f"Overlapping or unordered array '{name}'.")

        output[name] = data[offset:offset + size].reshape(shape).copy()
        previous_end = offset + size

    if previous_end != data.size:
        raise ValueError("Binary file contains unexpected trailing data.")

    return output, info["meta"]
