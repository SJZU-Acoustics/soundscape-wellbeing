"""Recreate the study's analyses, figures, supplementary tables and text estimates."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from fetch_data import prepare

ROOT = Path(__file__).resolve().parent


def execute(path):
    command = "Rscript" if path.suffix == ".R" else sys.executable
    print(f"Running {path.relative_to(ROOT)}", flush=True)
    subprocess.run(
        [command, str(path)],
        cwd=ROOT,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Use verified inputs already in data/."
    )
    parser.add_argument("--serial", action="store_true", help="Use a single analysis process.")
    args = parser.parse_args()
    if not shutil.which("Rscript"):
        parser.error("Rscript is required. Install R and its packages as described in README.md.")
    prepare(args.offline)
    (ROOT / "output").mkdir(exist_ok=True)
    jobs = {
        int(p.name[:2]): p
        for p in (ROOT / "analysis").glob("[0-9][0-9]_*")
        if p.suffix in {".py", ".R"}
    }
    if set(jobs) != set(range(1, 23)):
        raise RuntimeError("Missing analysis script")
    # Both resampling procedures use only the prepared survey and component scores.
    execute(jobs[1])
    execute(jobs[8])
    with ThreadPoolExecutor(max_workers=1 if args.serial else 3) as pool:
        futures = [pool.submit(execute, jobs[k]) for k in (15, 18)]
        for k in sorted(set(jobs) - {1, 8, 15, 18}):
            pool.submit(execute, jobs[k]).result()
        for job in futures:
            job.result()
    for name in ("figure_data.py", "tables.py", "estimates.py"):
        execute(ROOT / "display" / name)
    for figure in sorted((ROOT / "display").glob("Figure_*.R")):
        execute(figure)
    print("Reproduced 4 figures, 11 supplementary figures, 20 tables and the estimates in output/.")


if __name__ == "__main__":
    main()
