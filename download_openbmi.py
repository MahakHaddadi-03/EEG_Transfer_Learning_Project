"""Download OpenBMI MI files (EEG_MI.mat) one subject-session at a time.

Layout created:  OUT_DIR/session{N}/s{S}/sess{NN}_subj{NN}_EEG_MI.mat
Existing complete files (same size as the server's) are skipped, so the script
can be stopped (Ctrl+C) and started again. Files are written as .part first and
renamed only when the size matches the server's Content-Length.
Never deletes anything. Needs only the Python standard library.

Example:  python download_openbmi.py --subjects 2 3 4 5 --out-dir data/raw/openbmi
"""
import argparse
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = ("https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/"
            "10.5524/100001_101000/100542")


def fetch(url: str, dest: Path, retries: int = 3) -> str:
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length", -1))
                if total <= 0:
                    return "ERROR: server sent no Content-Length"
                if dest.is_file() and dest.stat().st_size == total:
                    return f"skip (already complete, {total / 1e6:.0f} MB)"
                part = dest.with_suffix(dest.suffix + ".part")
                done, last = 0, time.time()
                with open(part, "wb") as f:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        f.write(block)
                        done += len(block)
                        if time.time() - last > 15:
                            print(f"    {done / total:5.1%} of {total / 1e6:.0f} MB", flush=True)
                            last = time.time()
                if done != total:
                    raise OSError(f"incomplete download: {done} of {total} bytes")
                part.replace(dest)
                return f"downloaded {total / 1e6:.0f} MB"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "ERROR: 404 not found (check the URL)"
            msg = f"HTTP {e.code}"
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            msg = str(e)
        print(f"    attempt {attempt}/{retries} failed: {msg}", flush=True)
        time.sleep(5 * attempt)
    return "ERROR: gave up after retries"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", nargs="+", type=int, required=True)
    p.add_argument("--sessions", nargs="+", type=int, default=[1, 2])
    p.add_argument("--out-dir", type=Path, default=Path("data/raw/openbmi"))
    p.add_argument("--base-url", default=BASE_URL)
    args = p.parse_args()

    free_gb = shutil.disk_usage(args.out_dir.parent if args.out_dir.parent.exists() else Path(".")).free / 1e9
    need_gb = 0.6 * len(args.subjects) * len(args.sessions)
    print(f"Free disk: {free_gb:.0f} GB. Needed (about): {need_gb:.0f} GB.")
    if free_gb < need_gb + 20:
        sys.exit("Not enough free space (keeping a 20 GB reserve). Nothing was downloaded.")

    failed = []
    for subject in args.subjects:
        for session in args.sessions:
            name = f"sess{session:02d}_subj{subject:02d}_EEG_MI.mat"
            url = f"{args.base_url}/session{session}/s{subject}/{name}"
            dest = args.out_dir / f"session{session}" / f"s{subject}" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"[S{subject:02d} session{session}] {name}", flush=True)
            result = fetch(url, dest)
            print("   ", result, flush=True)
            if result.startswith("ERROR"):
                failed.append(name)
    print("\nFinished.", "All files OK." if not failed else f"FAILED: {failed}")


if __name__ == "__main__":
    main()
