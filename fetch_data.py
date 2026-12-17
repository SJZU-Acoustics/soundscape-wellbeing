"""Retrieve and verify the public inputs, without modifying existing files."""

from pathlib import Path
from io import BytesIO
import hashlib
import time
import zipfile

import requests

DATA = Path(__file__).resolve().parent / "data"
ARCHIVE = "https://data.mendeley.com/public-api/zip/wr5hrbpjbs/download/4"
TABLES = (
    "https://raw.githubusercontent.com/SJZU-Acoustics/soundscape-approp-place/"
    "365e2ff68c00c671464de99a1279e7b418969eba/data/"
)
CHINA = "SSID_China_urban_soundscape_survey_2018_2025.xlsx"
HASHES = {
    CHINA: "f422811643d33fd803311127d6c7a561d07336eaee87c8b10790eab6424e31c5",
    "china_scaffold.csv": "641066c350753ce72176af49b50d5fffb8895bcef4a343c998b87bc02c10ce2c",
    "europe_rows.csv": "1fa2862d3e23b861e23a1fab5fd72acc15a074828e71f03f533df6e28428e436",
}


def retrieve(name):
    url = ARCHIVE if name == CHINA else TABLES + name
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=(15, 90))
            response.raise_for_status()
            if name == CHINA:
                with zipfile.ZipFile(BytesIO(response.content)) as archive:
                    (match,) = [
                        member for member in archive.namelist() if Path(member).name == name
                    ]
                    return archive.read(match)
            return response.content
        except (requests.RequestException, zipfile.BadZipFile, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare(offline=False):
    DATA.mkdir(exist_ok=True)
    for name, digest in HASHES.items():
        target = DATA / name
        if not target.is_file() and offline:
            raise FileNotFoundError(f"Place {name} in data/ or omit --offline to download it.")
        content = target.read_bytes() if target.is_file() else retrieve(name)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(
                f"{name} differs from the published input. See README.md for the exact version."
            )
        if not target.exists():
            target.write_bytes(content)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    prepare()
