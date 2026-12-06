"""Download Pl@ntNet-300K v1.1 (29.5 GB zip, the version used by BioBench) from Zenodo. Resumable: if the download
is interrupted, run the same command again and it continues where it stopped. The zip is read directly by the other
scripts: there is no need to extract it.

Example:  python scripts/01_download.py            (add --verify to check the MD5 checksum at the end)
"""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biofool.cli import parse  # noqa: E402

RECORD = "https://zenodo.org/api/records/5645731"
FALLBACK = "https://zenodo.org/records/5645731/files/plantnet_300K.zip?download=1"


def add_args(p):
    p.add_argument("--verify", action="store_true", help="check the MD5 checksum given by Zenodo")


def file_info():
    try:
        with urllib.request.urlopen(RECORD, timeout=60) as r:
            files = json.load(r)["files"]
        f = next(f for f in files if f["key"].endswith(".zip"))
        return f["links"]["self"], int(f["size"]), f.get("checksum", "").removeprefix("md5:")
    except Exception as e:  # the API changed or is down: use the direct link
        print(f"Zenodo API not available ({e}); using the direct link")
        return FALLBACK, None, ""


def main():
    args, cfg = parse(__doc__, add_args)
    out = Path(cfg.paths.plantnet)
    out.parent.mkdir(parents=True, exist_ok=True)
    url, size, md5 = file_info()
    have = out.stat().st_size if out.exists() else 0
    if size and have == size:
        print(f"{out} already complete ({size / 2**30:.1f} GiB)")
    else:
        print(f"downloading {url}\n-> {out} ({(size or 0) / 2**30:.1f} GiB, resuming at {have / 2**30:.2f} GiB)")
        for attempt in range(20):
            have = out.stat().st_size if out.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            try:
                with urllib.request.urlopen(req, timeout=120) as r, open(out, "ab" if have else "wb") as f:
                    if have and r.status != 206:
                        raise RuntimeError("the server does not support resuming; delete the file and retry")
                    t0, done = time.time(), 0
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if done % (512 << 20) < (1 << 20):
                            speed = done / max(time.time() - t0, 1e-6) / 2**20
                            print(f"  {(have + done) / 2**30:6.2f} GiB  ({speed:.1f} MiB/s)", flush=True)
                break
            except OSError as e:
                print(f"  connection lost ({e}), retrying in 10 s")
                time.sleep(10)
        print("download finished")
    if args.verify and md5:
        h = hashlib.md5()
        with open(out, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        print("MD5 OK" if h.hexdigest() == md5 else f"MD5 MISMATCH: {h.hexdigest()} != {md5} (delete and download again)")


if __name__ == "__main__":
    main()
