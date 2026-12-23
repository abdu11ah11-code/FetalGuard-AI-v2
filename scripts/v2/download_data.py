"""Download the raw datasets into data/external/ (git-ignored).

    python scripts/v2/download_data.py uci    # UCI archive 193 (CTG.xls with exam file names), 0.3 MB
    python scripts/v2/download_data.py ctu    # CTU-UHB from PhysioNet, 40 MB
    python scripts/v2/download_data.py jnu    # JNU-CTG from Zenodo, 157 MB (resumable, MD5-checked)
    python scripts/v2/download_data.py fhrma  # FHRMA expert-annotated training records + reference analyses, ~35 MB (GPL-3.0)
    python scripts/v2/download_data.py all
"""
from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard.data import ctu_uhb, uci  # noqa: E402
from fetalguard.paths import CTU_DIR, UCI_XLS  # noqa: E402


def _fetch(url, dest, expected=None):
    """Resumable download with an HTTP Range request."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected and dest.stat().st_size == expected:
        print(f"Already downloaded: {dest}")
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "fetalguard-ai-downloader"})
    if start:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if start else "wb") as f:
        if start and r.status != 206:
            f.seek(0)
            f.truncate()
        while block := r.read(1 << 20):
            f.write(block)
            print(f"\r  {f.tell() / 1e6:6.1f} MB", end="", flush=True)
    print()
    if expected and part.stat().st_size != expected:
        raise RuntimeError(f"{dest.name}: got {part.stat().st_size} bytes, expected {expected}; rerun to resume")
    part.replace(dest)
    return dest


def get_uci():
    z = _fetch(uci.UCI_ZIP_URL, UCI_XLS.parent / "cardiotocography.zip")
    with zipfile.ZipFile(z) as f:
        f.extract("CTG.xls", UCI_XLS.parent)
    print(f"UCI: {UCI_XLS}")


def get_ctu():
    try:
        _fetch(ctu_uhb.ZIP_URL, CTU_DIR / "ctu-uhb.zip", ctu_uhb.ZIP_BYTES)
        ctu_uhb.extract_zip(CTU_DIR)
    except (urllib.error.URLError, RuntimeError) as e:
        print(f"PhysioNet zip failed ({e}); using PhysioNet's public S3 mirror")
        _ctu_from_s3()
    print(f"CTU-UHB: {ctu_uhb.data_dir()}")


def _ctu_from_s3():
    """Fetch every file named in the mirror's SHA256SUMS.txt and check each one."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    out = CTU_DIR / "ctu-uhb-ctgdb-1.0.0"
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ctu_uhb.S3_URL + "SHA256SUMS.txt", timeout=60) as r:
        wanted = [line.split(maxsplit=1) for line in r.read().decode().splitlines() if line.strip()]

    def one(item):
        digest, name = item[0], item[1].strip()
        dest = out / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            return
        with urllib.request.urlopen(ctu_uhb.S3_URL + name, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"{name}: checksum mismatch")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, wanted))
    print(f"  {len(wanted)} files checked")


def get_jnu():
    sys.path.insert(0, str(ROOT / "ml"))
    import jnu_ctg
    jnu_ctg.download()


def get_fhrma():
    import json as _json
    from fetalguard.data import fhrma
    d = fhrma.FHRMA_DIR
    api = "https://api.github.com/repos/utsb-fmm/FHRMA/contents/FHRMAdataset/traindata"
    try:
        with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "fetalguard-ai-downloader"}), timeout=60) as r:
            names = [x["name"] for x in _json.load(r)]
    except urllib.error.HTTPError as e:  # API rate limit or blocked: sparse git clone instead
        print(f"GitHub API refused ({e.code}); falling back to a sparse git clone")
        import shutil
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                            "https://github.com/utsb-fmm/FHRMA.git", tmp], check=True)
            subprocess.run(["git", "-C", tmp, "sparse-checkout", "set", "FHRMAdataset/traindata",
                            "FHRMAdataset/analyses"], check=True)
            for sub in ("traindata", "analyses"):
                shutil.copytree(Path(tmp) / "FHRMAdataset" / sub, d / sub, dirs_exist_ok=True)
        print(f"FHRMA: {d}")
        return
    files = [f"traindata/{n}" for n in names] + [f"analyses/{n}" for n in
             ("expertAnalyses.mat", "A_std.mat", "W_std.mat", "MD_std.mat", "WMFB_orig.mat")]
    for f in files:
        _fetch(f"{fhrma.RAW_URL}/{f}", d / f)
    print(f"FHRMA: {d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["uci", "ctu", "jnu", "fhrma", "all"])
    a = ap.parse_args()
    for name, fn in (("uci", get_uci), ("ctu", get_ctu), ("jnu", get_jnu), ("fhrma", get_fhrma)):
        if a.which in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
