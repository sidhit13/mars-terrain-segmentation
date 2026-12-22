"""Download only the Curiosity NavCam part of AI4Mars (about 6 GB of the 16 GB archive).

python scripts/download_data.py        # rerun to resume after an interruption

Fetches the needed byte ranges of the zip into a sparse file, then extracts them.
Every extracted file is verified against the CRC-32 stored in the archive.
"""
import argparse
import subprocess
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://zenodo.org/api/records/15995036/files/ai4mars-dataset-merged-0.6.zip/content"
SIZE = 16_232_481_989
CHUNK = 32 * 2**20
ROOT = "ai4mars-dataset-merged-0.6/"


def fetch(index):
    start, end = index * CHUNK, min((index + 1) * CHUNK, SIZE) - 1
    for attempt in range(6):
        result = subprocess.run(
            ["curl", "-sSL", "--fail", "--speed-limit", "20000", "--speed-time", "30", "-r", f"{start}-{end}", URL],
            capture_output=True)
        if result.returncode == 0 and len(result.stdout) == end - start + 1:
            return index, result.stdout
        time.sleep(5 * 2**attempt)
    raise RuntimeError(f"chunk {index} failed: {result.stderr.decode(errors='replace').strip()}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data")
    p.add_argument("--prefix", nargs="*", default=["msl/ncam/", "info.md"], help="archive paths to fetch")
    p.add_argument("--connections", type=int, default=8)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    archive, state = out / "ai4mars.partial.zip", out / "ai4mars.partial.chunks"
    if not archive.exists():
        state.unlink(missing_ok=True)
        with open(archive, "wb") as f:
            f.truncate(SIZE)
    done = {int(x) for x in state.read_text().split()} if state.exists() else set()

    def download(chunks):
        todo, begin = sorted(set(chunks) - done), time.time()
        with open(archive, "r+b") as f, open(state, "a") as log, ThreadPoolExecutor(args.connections) as pool:
            jobs = [pool.submit(fetch, i) for i in todo]
            try:
                for n, job in enumerate(as_completed(jobs), 1):
                    index, data = job.result()
                    f.seek(index * CHUNK); f.write(data); f.flush()
                    log.write(f"{index}\n"); log.flush()
                    done.add(index)
                    left = (time.time() - begin) / n * (len(todo) - n) / 60
                    print(f"{n}/{len(todo)} chunks, about {left:.0f} min left", flush=True)
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise

    last = (SIZE - 1) // CHUNK
    download(range(last - 1, last + 1))  # the zip's file index is at the end
    with zipfile.ZipFile(archive) as z:
        members = sorted(z.infolist(), key=lambda m: m.header_offset)
        ends = [m.header_offset for m in members[1:]] + [z.start_dir]
        wanted = [(m, end) for m, end in zip(members, ends)
                  if not m.is_dir() and m.filename.startswith(tuple(ROOT + x for x in args.prefix))]
        print(f"{len(wanted)} files, {sum(m.compress_size for m, _ in wanted) / 1e9:.1f} GB")
        download({c for m, end in wanted for c in range(m.header_offset // CHUNK, (end - 1) // CHUNK + 1)})
        print("extracting and verifying")
        for m, _ in wanted:
            target = out / m.filename
            if not (target.exists() and target.stat().st_size == m.file_size and zlib.crc32(target.read_bytes()) == m.CRC):
                z.extract(m, out)  # raises BadZipFile if the CRC doesn't match
    print(f"done: {len(wanted)} files verified in {out / ROOT}")
    print(f"{archive} and {state} can now be deleted")


if __name__ == "__main__":
    main()
