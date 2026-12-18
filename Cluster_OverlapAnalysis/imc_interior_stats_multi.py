r"""
Per-label stats for MULTIPLE organelles-within-IMC in a single pass, sharing
one IMC mask/fill computation across all of them instead of recomputing it
once per organelle (as running imc_interior_stats.py separately per organelle
would do). Each organelle still lives in its own Imaris (.ims) file, same as
Mitos does in imc_interior_stats.py -- e.g. Nuclei, Rhoptry, and Apicoplast
each get their own --target.

Reuses the axis-permutation / cutout-extraction / IMC-fill logic from
imc_interior_stats.py unchanged (see that module for how DEFAULT_AXIS_PERM
was derived and verified) -- this script only adds the "loop over several
target organelles per label, computing the IMC fill once" behavior on top.

Usage:
    python imc_interior_stats_multi.py \
      --imc-ims IMC=IMC.ims \
      --target Mitos=/path/mito.ims \
      --target Nuclei=/path/nuclei.ims \
      --target Rhoptry=/path/rhoptry.ims \
      --target Apicoplast=/path/apicoplast.ims \
      --csv IMCStats2.csv --out AllOrganelles_withinIMC.csv

Output is a single table, one row per LabelID, with shared IMC columns
(IMCVolume, IMCVoxelCount, IMCFilledVolume) plus <Name>_Volume,
<Name>_SurfaceArea, <Name>_InstanceCount per --target given.

Cluster use (Janelia LSF cluster: bsub, not SLURM)
---------------------------------------------------
Same --label-ids / --shard-index+--num-shards / --workers cluster hooks as
imc_interior_stats.py -- see that module's docstring for LSF resource-sizing
guidance (memory-bound, not CPU-bound; ~2-3 slots per concurrently-processed
label). imc_interior_stats_multi_cluster_submit.py is the bsub driver for
this script, in the same subprocess-loop style as cellpose_batch.py.
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tifffile

from imc_interior_stats import (
    DEFAULT_AXIS_PERM,
    DEFAULT_DATASET_PATH,
    fill_imc_interior,
    load_filtered_table,
    read_cutout,
    select_labels,
    surface_area,
    to_tif_order,
)

log = logging.getLogger("imc_interior_stats_multi")


def parse_targets(target_args):
    """--target values are 'Name=Path'; returns an ordered list of (name, path)."""
    targets = []
    for t in target_args:
        if "=" not in t:
            raise ValueError(f"--target must be NAME=PATH, got: {t!r}")
        name, path = t.split("=", 1)
        targets.append((name, path))
    return targets


def process_one_label_multi(label_id, row, imc_ds, target_dss, close_radius,
                             save_tifs=False, tif_dir=None, voxel_size=(1.0, 1.0, 1.0),
                             imc_exact_label=True, volume_check_tol=0.05, axis_perm=DEFAULT_AXIS_PERM):
    """target_dss: dict of {organelle_name: open h5py Dataset}. The IMC mask
    and its filled interior are computed ONCE per label here and reused for
    every organelle in target_dss -- the whole point of this script versus
    running imc_interior_stats.py once per organelle."""
    result = {
        "LabelID": label_id,
        "IMCVolume": row.Volume,
        "IMCVoxelCount": np.nan,
        "IMCFilledVolume": np.nan,
    }
    for name in target_dss:
        result[f"{name}_Volume"] = np.nan
        result[f"{name}_SurfaceArea"] = np.nan
        result[f"{name}_InstanceCount"] = np.nan

    try:
        imc_raw = read_cutout(imc_ds, row, axis_perm)
        imc_allobjects = imc_raw > 0
        imc_mask = (imc_raw == label_id) if imc_exact_label else imc_allobjects

        imc_voxel_count = int(np.count_nonzero(imc_mask))
        result["IMCVoxelCount"] = imc_voxel_count
        if row.Volume and abs(imc_voxel_count - row.Volume) / row.Volume > volume_check_tol:
            log.warning(
                "Label %s: IMC mask voxel count (%d) differs from CSV Volume (%d) by >%.0f%% -- "
                "the stats table's CutoutBox/LabelID likely doesn't match this .ims file.",
                label_id, imc_voxel_count, row.Volume, volume_check_tol * 100,
            )

        imc_filled = fill_imc_interior(imc_mask, close_radius)
        result["IMCFilledVolume"] = int(np.count_nonzero(imc_filled))

        folder = None
        if save_tifs:
            folder = Path(tif_dir) / f"Label_{label_id}"
            folder.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(folder / f"IMC_Label_{label_id}.tif", to_tif_order(imc_mask.astype(np.uint8) * 255))
            tifffile.imwrite(folder / f"IMC_allobjects_Label_{label_id}.tif", to_tif_order(imc_allobjects.astype(np.uint8) * 255))
            tifffile.imwrite(folder / f"IMCfilled_Label_{label_id}.tif", to_tif_order(imc_filled.astype(np.uint8) * 255))

        for name, target_ds in target_dss.items():
            try:
                target_raw = read_cutout(target_ds, row, axis_perm)
                target_cutout = target_raw > 0
                within_imc = target_cutout & imc_filled

                result[f"{name}_Volume"] = int(np.count_nonzero(within_imc))
                result[f"{name}_SurfaceArea"] = surface_area(within_imc, voxel_size)
                # Distinct target-organelle instance IDs intersecting the filled
                # IMC interior (e.g. 2 separate Mitos objects both touching this
                # IMC -> InstanceCount=2). Only meaningful if the target channel
                # is itself instance-labeled; against a plain binary mask this
                # just collapses to 0 or 1.
                target_ids_in_imc = np.unique(target_raw[within_imc])
                result[f"{name}_InstanceCount"] = int(np.count_nonzero(target_ids_in_imc))

                if save_tifs:
                    tifffile.imwrite(folder / f"{name}_Label_{label_id}.tif", to_tif_order(target_cutout.astype(np.uint8) * 255))
                    tifffile.imwrite(folder / f"{name}_withinIMC_Label_{label_id}.tif", to_tif_order(within_imc.astype(np.uint8) * 255))
            except Exception as exc:
                log.warning("Label %s, organelle %s failed: %s", label_id, name, exc)
    except Exception as exc:  # IMC-level failure -- skip this label entirely, same as the MATLAB try/catch
        log.warning("Label %s failed: %s", label_id, exc)

    return result


# --------------------------------------------------------------------------
# Local multiprocessing (each worker opens its own h5py.File handles for the
# IMC file and every target file; File handles aren't shared across
# processes, which also matches how a cluster job would run)
# --------------------------------------------------------------------------

_WORKER = {}


def _init_worker(imc_ims, targets, dataset_path):
    _WORKER["imc_ds"] = h5py.File(imc_ims, "r")[dataset_path]
    _WORKER["target_dss"] = {name: h5py.File(path, "r")[dataset_path] for name, path in targets}


def _worker_task(args):
    label_id, row, close_radius, save_tifs, tif_dir, voxel_size, imc_exact_label, axis_perm = args
    return process_one_label_multi(
        label_id, row, _WORKER["imc_ds"], _WORKER["target_dss"], close_radius,
        save_tifs, tif_dir, voxel_size, imc_exact_label, axis_perm=axis_perm,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imc-ims", default="IMCProofread_06182026.ims", help="Imaris file with the IMC segmentation")
    p.add_argument("--target", action="append", default=[], metavar="NAME=PATH",
                    help="Organelle name and its Imaris file, e.g. --target Mitos=/path/mito.ims. "
                         "Repeat for each organelle (Mitos, Nuclei, Rhoptry, Apicoplast, ...).")
    p.add_argument("--dataset-path", default=DEFAULT_DATASET_PATH)
    p.add_argument("--csv", default="IMCStats2.csv",
                    help="Per-IMC-label stats CSV with Volume/RadDist/CutoutBox_1..6 columns")
    p.add_argument("--min-volume", type=float, default=600000)
    p.add_argument("--max-volume", type=float, default=2300000)
    p.add_argument("--max-raddist", type=float, default=4000)
    p.add_argument("--close-radius", type=int, default=20)
    p.add_argument("--imc-binary", action="store_true",
                    help="Treat the IMC channel as a plain 0/foreground mask instead of an instance "
                         "label map (default: isolate imc_raw == LabelID before filling)")
    p.add_argument("--axis-perm", default=",".join(map(str, DEFAULT_AXIS_PERM)),
                    help="Comma-separated permutation mapping CutoutBox (dim1,dim2,dim3) onto this "
                         ".ims file's native HDF5 axis order -- see imc_interior_stats.py's "
                         "DEFAULT_AXIS_PERM docstring for how to re-derive this for a differently-"
                         f"converted .ims file. Default {DEFAULT_AXIS_PERM} is verified for "
                         "IMCProofread_06182026.ims / 7118mito_proofread_masked.ims only.")
    p.add_argument("--voxel-size", type=float, nargs=3, default=(1.0, 1.0, 1.0), metavar=("DIM1", "DIM2", "DIM3"),
                    help="Physical voxel size for SurfaceArea, in the same axis order as CutoutBox; default is raw voxel units")
    p.add_argument("--out", default="AllOrganelles_withinIMC.csv", help="Output CSV path")
    p.add_argument("--save-tifs", action="store_true", help="Also write per-label QC TIFFs (raw + filled + masked, per organelle)")
    p.add_argument("--tif-dir", default=None, help="Directory for --save-tifs output (default: alongside --out)")
    p.add_argument("--label-ids", default=None, help="Comma-separated LabelIDs to process, overriding sharding/all")
    p.add_argument("--shard-index", type=int, default=None, help="0-based shard index for cluster job arrays")
    p.add_argument("--num-shards", type=int, default=None, help="Total number of shards for cluster job arrays")
    p.add_argument("--workers", type=int, default=1, help="Local worker processes within this shard/run")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                         format="%(asctime)s %(levelname)s %(message)s")

    if not args.target:
        p.error("at least one --target NAME=PATH is required, e.g. --target Mitos=/path/mito.ims")
    targets = parse_targets(args.target)

    if (args.shard_index is None) != (args.num_shards is None):
        p.error("--shard-index and --num-shards must be given together")

    out_path = Path(args.out)
    tif_dir = args.tif_dir or (out_path.parent / "AllOrganelles_QC_tifs")
    label_ids = [int(x) for x in args.label_ids.split(",")] if args.label_ids else None

    empty_columns = ["LabelID", "IMCVolume", "IMCVoxelCount", "IMCFilledVolume"]
    for name, _ in targets:
        empty_columns += [f"{name}_Volume", f"{name}_SurfaceArea", f"{name}_InstanceCount"]

    table = load_filtered_table(args.csv, args.min_volume, args.max_volume, args.max_raddist)
    selected = select_labels(table, label_ids, args.shard_index, args.num_shards)
    log.info("Processing %d of %d filtered labels across %d organelles", len(selected), len(table), len(targets))
    if not selected:
        log.warning("No labels selected -- nothing to do.")
        pd.DataFrame(columns=empty_columns).to_csv(out_path, index=False)
        return

    voxel_size = tuple(args.voxel_size)
    imc_exact_label = not args.imc_binary
    axis_perm = tuple(int(x) for x in args.axis_perm.split(","))
    results = []

    if args.workers > 1:
        tasks = [
            (lid, table.loc[lid], args.close_radius, args.save_tifs, str(tif_dir), voxel_size, imc_exact_label, axis_perm)
            for lid in selected
        ]
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.imc_ims, targets, args.dataset_path),
        ) as pool:
            for result in pool.map(_worker_task, tasks):
                results.append(result)
    else:
        with ExitStack() as stack:
            imc_f = stack.enter_context(h5py.File(args.imc_ims, "r"))
            imc_ds = imc_f[args.dataset_path]
            target_dss = {}
            for name, path in targets:
                f = stack.enter_context(h5py.File(path, "r"))
                target_dss[name] = f[args.dataset_path]

            for lid in selected:
                results.append(
                    process_one_label_multi(
                        lid, table.loc[lid], imc_ds, target_dss, args.close_radius,
                        args.save_tifs, tif_dir, voxel_size, imc_exact_label, axis_perm=axis_perm,
                    )
                )

    out_df = pd.DataFrame(results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".xlsx":
        out_df.to_excel(out_path, index=False)
    else:
        out_df.to_csv(out_path, index=False)
    log.info("Wrote %s (%d rows)", out_path, len(out_df))


if __name__ == "__main__":
    main()
