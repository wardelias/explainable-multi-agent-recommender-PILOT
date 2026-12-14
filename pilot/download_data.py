"""Download MovieLens 1M from the official GroupLens site and check its MD5.

Usage:  python -m pilot.download_data [--cafile PATH]

The MovieLens licence allows research use but not redistribution, so the data
is never committed to git (data/ is in .gitignore). Everyone downloads it here.

Note: files.grouplens.org's certificate chains up to "emSign Root CA - G1",
which some trust stores (e.g. Python's certifi) do not contain. If the download
fails with a certificate error, either download ml-1m.zip in a browser and put
it in data/raw/, or pass --cafile with a bundle that includes that root.
"""

import argparse
import hashlib
import ssl
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
EXPECTED_MD5 = "c4d9eecfca2ab87c1945afe126590906"  # published at URL + ".md5"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cafile", help="extra CA bundle for the TLS check")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "ml-1m.zip"

    if not zip_path.exists():
        print(f"Downloading {URL} ...")
        context = ssl.create_default_context(cafile=args.cafile)
        with urllib.request.urlopen(URL, context=context) as response:
            zip_path.write_bytes(response.read())

    md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    if md5 != EXPECTED_MD5:
        raise SystemExit(f"MD5 mismatch: got {md5}, expected {EXPECTED_MD5}")
    print("MD5 OK")

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW_DIR)
    print(f"Extracted to {RAW_DIR / 'ml-1m'}")


if __name__ == "__main__":
    main()
