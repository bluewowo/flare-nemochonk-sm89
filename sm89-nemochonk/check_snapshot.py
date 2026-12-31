"""Check the checkpoint index, tensor names and shard lengths without loading weights."""

import json
import sys
from pathlib import Path


def validate(root):
    for name in ("params.json", "tekken.json"):
        metadata = root / name
        if not metadata.is_file() or not metadata.stat().st_size:
            raise ValueError(f"Missing or empty snapshot metadata: {name}")
    mapping = json.loads((root / "consolidated.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    if not mapping:
        raise ValueError("Empty weight map")
    for name in sorted(set(mapping.values())):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard name {name!r}")
        path = root / name
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n <= 100_000_000:
                raise ValueError(f"Invalid header length in {name}")
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        if any(k not in header for k, v in mapping.items() if v == name):
            raise ValueError(f"Missing indexed tensors in {name}")
        pos = 0
        for a, b in sorted(v["data_offsets"] for v in header.values()):
            if a != pos or b < a:
                raise ValueError(f"Invalid tensor extent in {name}")
            pos = b
        if path.stat().st_size != 8 + n + pos:
            raise ValueError(f"Length mismatch in {name}")
    print(len(mapping), "indexed tensors in", len(set(mapping.values())), "shards")


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
