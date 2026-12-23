"""Check pinned HF LFS objects offline before starting inference."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fjord.backend import NINE

HASHES = {
    "model-00001-of-00002.safetensors": "a68b87558c6ef43f74c2bd63ce7e9092ceddc3101f3def0030774bae5f42aadd",
    "model-00002-of-00002.safetensors": "b0a770bf8469c7f3f18756a0e0283f1c1174344a83e059a4e483f6af4907352d",
    "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
}


def verify():
    index = json.loads((NINE/"model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != set(HASHES)-{"tokenizer.json"}:
        raise ValueError("unexpected shard list")
    for name, expected in HASHES.items():
        with (NINE/name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"checksum mismatch for {name}")
        print(name, "OK")


if __name__ == "__main__":
    verify()
