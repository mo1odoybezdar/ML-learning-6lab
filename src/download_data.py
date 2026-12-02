"""Download the dataset for lab variant V6."""

import argparse
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip"
ARCHIVE_PATH = Path(__file__).resolve().parents[1] / "data" / "banknote+authentication.zip"
DATA_MEMBER = "data_banknote_authentication.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=["V6"])
    parser.parse_args()

    if ARCHIVE_PATH.exists():
        print(f"Архив уже есть: {ARCHIVE_PATH}")
        return

    with urlopen(ARCHIVE_URL, timeout=30) as response:
        archive_bytes = response.read()

    with ZipFile(BytesIO(archive_bytes)) as archive:
        archive.read(DATA_MEMBER)

    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = ARCHIVE_PATH.with_suffix(".zip.part")
    temporary_path.write_bytes(archive_bytes)
    temporary_path.replace(ARCHIVE_PATH)
    print(f"Архив скачан: {ARCHIVE_PATH}")


if __name__ == "__main__":
    main()
