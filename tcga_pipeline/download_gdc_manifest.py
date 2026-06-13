#!/usr/bin/env python3
import csv
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


BASE = "https://api.gdc.cancer.gov/data"
ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "tcga_lihc_10_combined_manifest.txt"
OUT_DIR = ROOT / "downloads"
CHUNK = 1024 * 1024


def md5_file(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def rows_from_manifest(path):
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            yield row


def download_one(row):
    file_id = row["id"]
    filename = row["filename"]
    expected_size = int(row["size"])
    expected_md5 = row.get("md5", "")
    out_path = OUT_DIR / filename
    tmp_path = OUT_DIR / f"{filename}.part"

    if out_path.exists() and out_path.stat().st_size == expected_size:
        if not expected_md5 or md5_file(out_path) == expected_md5:
            print(f"SKIP ok: {filename}")
            return True
        print(f"MD5 mismatch, redownloading: {filename}")
        out_path.unlink()

    print(f"DOWNLOAD: {filename} ({expected_size / 1024 / 1024:.2f} MB)")
    req = urllib.request.Request(f"{BASE}/{file_id}", method="GET")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
        done = 0
        last_report = time.time()
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - last_report > 10:
                pct = done / expected_size * 100 if expected_size else 0
                print(f"  {filename}: {done / 1024 / 1024:.1f} MB ({pct:.1f}%)", flush=True)
                last_report = now

    actual_size = tmp_path.stat().st_size
    if actual_size != expected_size:
        print(f"ERROR size mismatch: {filename}: got {actual_size}, expected {expected_size}")
        return False
    if expected_md5:
        actual_md5 = md5_file(tmp_path)
        if actual_md5 != expected_md5:
            print(f"ERROR md5 mismatch: {filename}: got {actual_md5}, expected {expected_md5}")
            return False
    tmp_path.rename(out_path)
    print(f"DONE: {filename}")
    return True


def main():
    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MANIFEST
    OUT_DIR.mkdir(exist_ok=True)
    rows = list(rows_from_manifest(manifest))
    total = sum(int(r["size"]) for r in rows)
    print(f"Manifest: {manifest}")
    print(f"Files: {len(rows)} | Total: {total / 1024 / 1024 / 1024:.2f} GB")
    failures = []
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}]")
        try:
            ok = download_one(row)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"ERROR download failed: {row.get('filename')}: {exc}")
            ok = False
        if not ok:
            failures.append(row.get("filename"))
    if failures:
        print("FAILED FILES:")
        for name in failures:
            print(f"  {name}")
        return 1
    print("All downloads complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
