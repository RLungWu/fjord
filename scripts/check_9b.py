"""Check pinned HF LFS objects offline before starting inference.

Usage: python scripts/check_9b.py [9b|35b|35b-ud|9b-flash]
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fjord.backend import MODELS
from fjord.flash import NINE_FLASH


HASHES = {"9b-flash": {
    "model.safetensors": "0a42274b32554f48de1faa0d42824e9c2ceda649c30ae0a731cddf410dd698c7",
}, "9b": {
    "model-00001-of-00002.safetensors": "a68b87558c6ef43f74c2bd63ce7e9092ceddc3101f3def0030774bae5f42aadd",
    "model-00002-of-00002.safetensors": "b0a770bf8469c7f3f18756a0e0283f1c1174344a83e059a4e483f6af4907352d",
    "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
}, "35b": {
    "model-00001-of-00004.safetensors": "1745d895f73dc43cd008f4da6a08d697812002d5528d6c0ba187ed62140cff7e",
    "model-00002-of-00004.safetensors": "4792521efe0e61c474ca95799ae58d0f8ce6e4f9474dd2ba5ecc47f62b2ee61a",
    "model-00003-of-00004.safetensors": "9440182d1dcaf5c14a321f97a97c282553e8b74f5fea0649bcdb2cd4f8b7b0a2",
    "model-00004-of-00004.safetensors": "398d45137e1d5f6388a971de48a8a8bd8f887aaf07ec764b47d63f355ad0028c",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
}, "35b-ud": {
    "model-00001-of-00004.safetensors": "6ec1bd2e807de0990abc08402943fac88cde4822054044393d1ddedc4a4f0b05",
    "model-00002-of-00004.safetensors": "c2ed63a13453e1e11c454ac10ef396ffc3012026d297648916285ef14a98041e",
    "model-00003-of-00004.safetensors": "edde34f4bcdf003fa4a6dcb758646f81f99f3bd46da8aff671b4f6dba61dd902",
    "model-00004-of-00004.safetensors": "8f15f5cda4b4930b0c429e8bf5a2a59471bc22bb123009ba301f4324c09521a4",
    "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
}}


def verify(model="9b"):
    folder, hashes = {**MODELS, "9b-flash": NINE_FLASH}[model], HASHES[model]
    index = folder/"model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if shards != set(hashes)-{"tokenizer.json"}:
        raise ValueError("unexpected shard list")
    for name, expected in hashes.items():
        with (folder/name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"checksum mismatch for {name}")
        print(name, "OK")


if __name__ == "__main__":
    verify(*sys.argv[1:])
