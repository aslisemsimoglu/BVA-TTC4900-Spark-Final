import hashlib
import json
import shutil

from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "dataset.json"
RAW = ROOT / "data" / "raw" / "ttc4900.parquet"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8-sig"))

    revision = config["revision"]

    url = (
        f"https://huggingface.co/datasets/{config['dataset_id']}"
        f"/resolve/{revision}/ttc4900/train-00000-of-00001.parquet"
    )

    RAW.parent.mkdir(parents=True, exist_ok=True)

    if not RAW.exists():
        temporary = RAW.with_suffix(".part")

        request = Request(
            url,
            headers={"User-Agent": "TTC4900-Academic-Benchmark"}
        )

        with urlopen(request, timeout=180) as source:
            with temporary.open("wb") as destination:
                shutil.copyfileobj(source, destination)

        temporary.replace(RAW)

    actual_hash = sha256_file(RAW)

    if actual_hash != config["sha256"]:
        raise ValueError(
            f"Dataset integrity verification failed: {actual_hash}"
        )

    print("Dataset:", config["dataset_id"])
    print("Revision:", revision)
    print("File:", RAW)
    print("Bytes:", RAW.stat().st_size)
    print("SHA256:", actual_hash)
    print("DATASET_DOWNLOAD_OK")


if __name__ == "__main__":
    main()
