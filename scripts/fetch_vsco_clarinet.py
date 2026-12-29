"""Download the VSCO 2 Community Edition solo clarinet samples (CC0 1.0).

Source: https://github.com/sgossner/VSCO-2-CE (Woodwinds/Clarinet)
Usage:  python scripts/fetch_vsco_clarinet.py
Saves WAV files into assets/vsco_clarinet/{susLong,stac}/.
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "assets" / "vsco_clarinet"
TREE_URL = "https://api.github.com/repos/sgossner/VSCO-2-CE/git/trees/master?recursive=1"
RAW_URL = "https://raw.githubusercontent.com/sgossner/VSCO-2-CE/master/"


def fetch(url: str, dest: Path, retries: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "clarinet-humanizer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) < 1000:
                raise RuntimeError(f"short file: {len(data)} bytes")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"failed {url}: {last}")


def main() -> None:
    cache = ROOT / "work" / "vsco_tree.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        tree = json.loads(cache.read_text(encoding="utf-8"))
    else:
        req = urllib.request.Request(TREE_URL, headers={"User-Agent": "clarinet-humanizer/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            tree = json.load(r)
        cache.write_text(json.dumps(tree), encoding="utf-8")
    files = [
        t for t in tree["tree"]
        if t["type"] == "blob" and t["path"].startswith("Woodwinds/Clarinet/")
    ]
    print(f"{len(files)} files, {sum(f.get('size', 0) for f in files) / 1e6:.1f} MB")
    jobs = []
    for f in files:
        rel = f["path"][len("Woodwinds/Clarinet/"):]
        url = RAW_URL + urllib.parse.quote(f["path"])
        jobs.append((url, DEST / rel))
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch, u, d): d for u, d in jobs}
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            done += 1
    print(f"done: {done} files in {DEST}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
