"""Automatic (TotalSegmentator) masks of 3D-IRCADb cases, for the evaluation.

Usage (from the project root):

    python -m scripts.segment_ircadb C:/data/3Dircadb1 --cases 1 12

Writes results/evaluation/<case>/auto/<structure>.nii.gz and timing.json. The
dataset and the results of the app are not touched. Masks already there are kept,
so an interrupted run can simply be started again. Each model runs in its own
process, one at a time, so that its memory is given back.

Exit codes: 0 every mask was produced, 1 at least one run failed (see failures.json).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from src.core.structures import missing_runs, plan_runs
from src.io.dicom_io import load_dicom
from src.io.ircadb_masks import find_dataset_folder
from src.io.nifti_io import save_nifti

OUTPUT = Path("results/evaluation")
TASKS = ("total", "liver_vessels")


def _read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _run_one(dataset: Path, name: str, task: str) -> None:
    from src.segmentation_module.segmentation import run_segmentation_task

    folder = OUTPUT / name / "auto"
    folder.mkdir(parents=True, exist_ok=True)
    run = next(r for r in plan_runs(["vessels"]) if r.task == task)
    ct_path = folder / "input_ct.nii.gz"
    save_nifti(load_dicom(str(find_dataset_folder(dataset / name, "PATIENT_DICOM"))), str(ct_path))
    try:
        run_segmentation_task(ct_path, folder, run)
    finally:
        ct_path.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", type=Path, help="folder holding 3Dircadb1.1, 3Dircadb1.2, ...")
    parser.add_argument("--cases", type=int, nargs="+", default=list(range(1, 21)))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.one:
        _run_one(args.dataset, f"3Dircadb1.{args.cases[0]}", args.tasks[0])
        return 0

    failed = False
    for task in args.tasks:
        run = next(r for r in plan_runs(["vessels"]) if r.task == task)
        for number in args.cases:
            name = f"3Dircadb1.{number}"
            folder = OUTPUT / name / "auto"
            folder.mkdir(parents=True, exist_ok=True)
            if not missing_runs([run], folder):
                print(f"{name} {task}: already there", flush=True)
                continue
            started = time.perf_counter()
            with open(folder / f"{task}.log", "w", encoding="utf-8", errors="replace") as log:
                code = subprocess.run(
                    [sys.executable, "-m", "scripts.segment_ircadb", str(args.dataset), "--one",
                     "--cases", str(number), "--tasks", task],
                    stdout=log, stderr=subprocess.STDOUT).returncode
            seconds = round(time.perf_counter() - started)
            target = folder / ("failures.json" if code else "timing.json")
            entry = f"exit code {code}, see {task}.log" if code else seconds
            target.write_text(json.dumps({**_read(target), task: entry}, indent=1), encoding="utf-8")
            if not code and task in (old := _read(folder / "failures.json")):
                old.pop(task)
                (folder / "failures.json").write_text(json.dumps(old, indent=1), encoding="utf-8")
            failed |= bool(code)
            print(f"{name} {task}: {'FAILED' if code else 'done'} in {seconds} s", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
