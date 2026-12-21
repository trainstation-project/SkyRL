"""Build a training task set from TMax v1.1 (TMaxxx/tmax-13k-v1.1-harbor, 13,565 Harbor tasks).

    python prepare_tmax_tasks.py <extracted tasks dir> <metadata parquet> <output dir>

The metadata parquet is in TMaxxx/tmax-13k-v1.1-metadata. A task is kept when
  - a strong model has solved it (`in_filtered_subset`) and its verifier has no known defect, and
  - its image is not one of the author's rebuilt `swerl-tmax-hardened` images: Daytona fails to build most of them
    ("lsetxattr /.singularity.d"), or they lack tmux, which Terminus needs.
That leaves 6,244 tasks.

Each task is copied without `docker-compose.yaml` and `setup.sh`. The compose file only names the platform, and its
presence makes Harbor run Docker inside the sandbox instead of building the task's image directly.

TMax verifiers never write `ctrf.json`, so train with SKYCAP_VERIFIER_RETRIES=0: a retry would treat every failed
task as "the tests did not run".
"""

import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HARDENED_IMAGE = "swerl-tmax-hardened"
LEFT_OUT = shutil.ignore_patterns("docker-compose.yaml", "setup.sh")


def main(tasks_dir: Path, metadata: Path, out_dir: Path) -> None:
    tasks = pd.read_parquet(metadata)
    kept = tasks[tasks.in_filtered_subset & ~tasks.known_verifier_defect.fillna(False).astype(bool)]
    builds = [HARDENED_IMAGE not in (tasks_dir / t / "environment" / "Dockerfile").read_text() for t in kept.task_id]
    kept = kept[builds]

    out_dir.mkdir(parents=True)
    with ThreadPoolExecutor(48) as pool:
        list(pool.map(lambda t: shutil.copytree(tasks_dir / t, out_dir / t, ignore=LEFT_OUT), kept.task_id))
    print(f"{len(tasks)} tasks -> {len(kept)} in {out_dir}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
