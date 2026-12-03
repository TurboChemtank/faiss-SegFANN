"""Pair the old and unified search on the same saved indexes and query grid."""
import argparse
import csv
import json
import os
from pathlib import Path
import struct
import subprocess

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
RESULTS = WORKSPACE / "faiss-segfann"
MODES = ("or", "and", "equal")
VARIANTS = ("separate", "unified")
ENV = dict(os.environ, OMP_NUM_THREADS="16", OMP_DYNAMIC="FALSE",
           OMP_PROC_BIND="close", OMP_PLACES="cores", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run(node, name, mode, variant, config, widths, binary):
    data = WORKSPACE / "data" / name
    index = RESULTS / config["seg"]["path"]
    file_stat = index.stat()
    with (data / f"query_{mode}.bin").open("rb") as f:
        count, _ = struct.unpack("<II", f.read(8))
    bounded = config["bounded_queue"][mode]
    dest = ROOT / f"six_{name}_{mode}_{variant}.csv"
    log = dest.with_suffix(".log")
    pending = dest.with_suffix(".pending")
    command = ["numactl", f"--cpunodebind={node}", f"--membind={node}",
               str(binary), "search", str(data), str(index), mode,
               "0", str(bounded), *map(str, widths)]
    print(f"{name} {mode} {variant} starting ({count} queries)", flush=True)
    with pending.open("w") as stdout, log.open("w") as stderr:
        subprocess.run(command, stdout=stdout, stderr=stderr, env=ENV, check=True)
    rows = read(pending)
    latest_stat = index.stat()
    if ([(r["mode"], int(r["efSearch"]), int(r["queries"]), int(r["bounded"]))
         for r in rows] != [(mode, ef, count, bounded) for ef in widths]
        or any(not 0 <= float(r["recall_at_10"]) <= 1 or float(r["qps"]) <= 0 for r in rows)
        or "threads=16 " not in log.read_text()
        or (file_stat.st_ino, file_stat.st_size, file_stat.st_mtime_ns) !=
           (latest_stat.st_ino, latest_stat.st_size, latest_stat.st_mtime_ns)
        or file_stat.st_size != config["seg"]["bytes"]):
        raise RuntimeError(f"Invalid sweep: {pending}")
    pending.replace(dest)
    print(f"{name} {mode} {variant} finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", type=int)
    parser.add_argument("separate", type=Path)
    parser.add_argument("unified", type=Path)
    parser.add_argument("datasets", nargs="+")
    args = parser.parse_args()
    indexes = json.loads((RESULTS / "indexes.json").read_text())
    historical = read(RESULTS / "curve_points.csv")
    for name in args.datasets:
        for mode in MODES:
            widths = sorted({int(row["efSearch"]) for row in historical
                             if row["dataset"] == name and row["mode"] == mode
                             and row["method"] == "seg"})
            if not widths:
                raise RuntimeError(f"Missing efSearch grid for {name}/{mode}")
            if mode == "or" and name != "arxiv":
                widths = sorted(set(widths) | {512, 1024})
            for variant in VARIANTS:
                run(args.node, name, mode, variant, indexes[name],
                    widths, getattr(args, variant).resolve())
