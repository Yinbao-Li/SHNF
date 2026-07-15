#!/usr/bin/env python3
"""Download PoinTr ShapeNet55-34 into data/ (SHNF only)."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)
zip_path = OUT / "ShapeNet55-34.zip"
FILE_ID = "1jUB5yD7DP97-EqqU2A9mmr61JpNwZBVK"

def main():
    if not zip_path.exists() or zip_path.stat().st_size < 8_000_000_000:
        subprocess.check_call([sys.executable, "-m", "gdown", FILE_ID, "-O", str(zip_path)])
    print("OK:", zip_path, "bytes=", zip_path.stat().st_size)

if __name__ == "__main__":
    main()
