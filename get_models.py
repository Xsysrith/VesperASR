"""Download the VesperASR model files from the GitHub release and check them.

    python get_models.py [FOLDER]        FOLDER defaults to ./models
    --cpu                                for a machine without an NVIDIA GPU: the smaller, faster CPU encoder instead of the GPU files
    --no-whisper                         skip vespervocalization_int8.pt (the optional whisper head)
    --turnbench                          also fetch the small file turnbench_run.py needs

Sizes, SHA-256 sums and the release that holds the files come from assets/manifest.json. Files that are already present and correct are kept, so the script can be re-run to finish an
interrupted download. Set VESPER_RELEASE_URL to download from a mirror (a folder URL, also file:///...).
"""
import argparse
import hashlib
import http.client
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "Xsysrith/VesperASR"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def is_good(path, info):
    return path.is_file() and path.stat().st_size == info["bytes"] and sha256(path) == info["sha256"]


def download(url, path, info):
    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "get_models.py"}), timeout=60) as r, open(part, "wb") as out:
            done, h = 0, hashlib.sha256()
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                out.write(block); h.update(block); done += len(block)
                if done > info["bytes"]:
                    raise RuntimeError(f"{path.name} is larger than expected; refusing to keep downloading")
                print(f"\r  {path.name}: {done / 1e6:7.1f} / {info['bytes'] / 1e6:.1f} MB", end="", flush=True)
        print()
        if done != info["bytes"] or h.hexdigest() != info["sha256"]:
            raise RuntimeError(f"{path.name} arrived damaged (size or checksum differs); run the script again")
        os.replace(part, path)
    finally:
        if part.exists():
            part.unlink()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download the VesperASR model files and verify them.")
    ap.add_argument("folder", nargs="?", default="models", help="where to put the files (default: models)")
    ap.add_argument("--cpu", action="store_true", help="download the CPU encoder instead of the GPU encoder files")
    ap.add_argument("--no-whisper", action="store_true", help="skip the optional whisper head")
    ap.add_argument("--turnbench", action="store_true", help="also download the file turnbench_run.py needs (the runtime does not)")
    a = ap.parse_args(argv)
    manifest_path = HERE / "assets" / "manifest.json"
    if not manifest_path.is_file():                 # a pip install carries it inside the vesperasr_data package
        import vesperasr_data
        manifest_path = Path(vesperasr_data.__file__).resolve().parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    files = dict(manifest["files"])
    skip = manifest["gpu_only"] if a.cpu else manifest["cpu_only"]
    if not a.turnbench:
        skip = skip + manifest.get("benchmark_only", [])
    files = {name: info for name, info in files.items() if name not in skip}
    if a.no_whisper:
        files.pop("vespervocalization_int8.pt", None)
    base = os.environ.get("VESPER_RELEASE_URL") or f"https://github.com/{REPO}/releases/download/v{manifest.get('release', manifest['version'])}"
    dest = Path(a.folder)
    dest.mkdir(parents=True, exist_ok=True)
    for name, info in files.items():
        path = dest / name
        if is_good(path, info):
            print(f"  {name}: already there")
            continue
        try:
            download(f"{base.rstrip('/')}/{name}", path, info)
        except urllib.error.HTTPError as e:
            sys.exit(f"could not download {name} (HTTP {e.code}). If the release is not public yet, use the GitHub CLI instead:\n"
                     f"  gh release download -R {REPO} -p \"*\" -D {dest}")
        except (urllib.error.URLError, http.client.HTTPException, OSError, RuntimeError, ValueError) as e:        # ValueError: a malformed mirror URL
            sys.exit(f"could not download {name}: {getattr(e, 'reason', e)}")
    print(f"done: {len(files)} files in {dest}. Try: python demo.py {dest}")


if __name__ == "__main__":
    main()
