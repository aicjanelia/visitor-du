r"""
Cluster submission driver for imc_interior_stats_multi.py, run once from a login node, that loops over units of
work and submits one bsub job per unit via subprocess.

Same chunking scheme as imc_interior_stats_cluster_submit.py (load-balanced
by estimated bounding-box size, largest-first round-robin), but each chunk's
job now processes ALL organelles in TARGETS for its labels in one pass --
the IMC mask/fill is computed once per label and reused across every
organelle, instead of recomputing it once per organelle per label (i.e.
instead of running the single-target driver 4 separate times). Each chunk
writes one combined CSV with columns for every organelle.

BEFORE RUNNING ON THE CLUSTER:
- Update every path below (IMC_IMS, TARGETS, CSV_PATH, SCRIPT_PATH, OUT_DIR,
  LOG_DIR) to NRS/groups locations 
- Make sure the `python` that `bsub` resolves to on execution hosts has
  h5py, numpy, pandas, tifffile, scipy, and scikit-image installed. If a
  conda env needs activating first, wrap PYTHON_CMD below in a shell
  invocation, e.g. ["bash", "-c", "source activate myenv && python ..."].
- Run this driver itself from a Janelia login node (bsub must be on PATH).

Resource notes: peak memory per label is similar to the single-organelle
script (the IMC arrays plus one organelle's arrays at a time -- organelles
are processed one at a time within a label, not all held in memory at once),
so SLOTS_PER_JOB is unchanged from the single-target driver. Per-label
runtime is somewhat higher than single-organelle (each organelle still needs
its own read + marching_cubes call), but total compute across all organelles
combined is LOWER than running the single-target driver once per organelle,
since the expensive distance_transform_edt-based IMC fill now runs once per
label instead of once per label per organelle.
"""

import os
import subprocess

import pandas as pd

# ---- update these before running on the cluster ----

IMC_IMS = #"path/to/IMC.ims"

# update below with real paths
TARGETS = [
    ("Mitos", "path/to/mitos.ims"),
    ("Nuclei", "path/to/nuclei.ims"),
    ("Rhoptry", "path/to/rhoptry.ims"),
    ("Apicoplast", "path/to/apicoplast.ims"),
]

CSV_PATH = #path to IMC stats CSV
SCRIPT_PATH =#"path/to/imc_interior_stats_multi.py"
OUT_DIR =#"path/to/results_all2" #path to save outputs
LOG_DIR = #"path/to/logs"
PYTHON_CMD = ["python"]  # e.g. ["bash", "-c", "source activate myenv && python"] if a conda env needs activating

MIN_VOLUME = 600000
MAX_VOLUME = 2300000
MAX_RADDIST = 4000

NUM_CHUNKS = 8500      # number of bsub jobs to submit
SLOTS_PER_JOB = 5     # -n; 1 slot = 1 CPU + 15GB memory
WALL_TIME = "2:00"   # -W HH:MM
QUEUE = "local"       # -q; 14-day max, safe against slow/unlucky chunks
# ------------------------------------------------------


def build_chunks(csv_path, min_volume, max_volume, max_raddist, num_chunks):
    df = pd.read_csv(csv_path)
    df = df[(df.Volume > min_volume) & (df.Volume < max_volume) & (df.RadDist < max_raddist)].copy()
    df["boxvox"] = (
        (df.CutoutBox_2 - df.CutoutBox_1)
        * (df.CutoutBox_4 - df.CutoutBox_3)
        * (df.CutoutBox_6 - df.CutoutBox_5)
    )
    # Largest-first round-robin ("longest processing time" heuristic) balances
    # estimated cost across chunks, not just label count.
    df = df.sort_values("boxvox", ascending=False)
    chunks = [[] for _ in range(num_chunks)]
    for i, label_id in enumerate(df.LabelID.tolist()):
        chunks[i % num_chunks].append(int(label_id))
    return chunks


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    chunks = build_chunks(CSV_PATH, MIN_VOLUME, MAX_VOLUME, MAX_RADDIST, NUM_CHUNKS)
    n_labels = sum(len(c) for c in chunks)
    print(f"{n_labels} filtered labels split into {NUM_CHUNKS} chunks (~{n_labels // NUM_CHUNKS} labels/chunk), "
          f"{len(TARGETS)} organelles per label: {', '.join(name for name, _ in TARGETS)}")

    target_args = []
    for name, path in TARGETS:
        target_args += ["--target", f"{name}={path}"]

    for i, label_ids in enumerate(chunks):
        if not label_ids:
            continue
        out_csv = os.path.join(OUT_DIR, f"AllOrganelles_chunk{i}.csv")
        log_file = os.path.join(LOG_DIR, f"AllOrganelles_chunk{i}-%J.log")

        cmd = [
            "bsub", "-n", str(SLOTS_PER_JOB), "-W", WALL_TIME, "-q", QUEUE,
            "-o", log_file,
            *PYTHON_CMD, SCRIPT_PATH,
            "--imc-ims", IMC_IMS,
            *target_args,
            "--csv", CSV_PATH,
            "--label-ids", ",".join(str(l) for l in label_ids),
            "--out", out_csv,
        ]
        subprocess.run(cmd)


if __name__ == "__main__":
    main()
