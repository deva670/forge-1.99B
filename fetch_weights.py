"""Download decoder/model.safetensors from this repository's GitHub release and verify it.

GitHub limits release files to 2 GiB, so the 3.98 GB decoder ships in two parts.
This script downloads both, checks each part, joins them and checks the result
against SHA256SUMS. It uses only the Python standard library.

    python fetch_weights.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

RELEASE = "https://github.com/deva670/forge-1.99B/releases/download/v1.0"
PARTS = {
    "model.safetensors.part-aa": "78374c103c9ae8cb00b3921e03b16e2b4d8c4cc1d6552f729514cc73ec878210",
    "model.safetensors.part-ab": "1ea553c312b2561859e35ba2de68df72328c7b8e4d78a921328f825c84d9a376",
}
HERE = Path(__file__).resolve().parent
TARGET = HERE / "decoder" / "model.safetensors"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def expected():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name.strip() == "decoder/model.safetensors":
            return digest
    sys.exit("decoder/model.safetensors is missing from SHA256SUMS")


def main():
    want = expected()
    if TARGET.exists() and sha256(TARGET) == want:
        print("decoder/model.safetensors already present and verified")
        return
    TARGET.parent.mkdir(exist_ok=True)
    for name, digest in PARTS.items():
        part = HERE / name
        if not (part.exists() and sha256(part) == digest):
            print(f"downloading {name}", flush=True)
            urllib.request.urlretrieve(f"{RELEASE}/{name}", part)
            if sha256(part) != digest:
                sys.exit(f"checksum mismatch for {name}")
    tmp = TARGET.with_suffix(".tmp")
    with open(tmp, "wb") as out:
        for name in PARTS:
            with open(HERE / name, "rb") as f:
                while block := f.read(1 << 24):
                    out.write(block)
    if sha256(tmp) != want:
        tmp.unlink()
        sys.exit("checksum mismatch for the joined decoder")
    tmp.replace(TARGET)
    for name in PARTS:
        (HERE / name).unlink()
    print("decoder/model.safetensors verified")


if __name__ == "__main__":
    main()
