r"""
Per-label organelle-within-IMC stats, pulling cutouts directly from Imaris (.ims) files.

Python port of oneatatime_EsrahAnalysis.m, with the cutout-extraction logic of
IMScutout_v3.m inlined so cutouts come straight out of the .ims HDF5 datasets
instead of pre-extracted TIFFs. CutoutBox coordinates come from the stats CSV
(e.g. IMCStats2.csv) rather than per-label ShapeProperties.mat files -- MATLAB
`table` objects saved in v7.3 .mat files are not reliably readable from Python,
and the CSV already has the same CutoutBox_1..6 / Volume / RadDist columns.

Processes ONE target organelle per run (e.g. Mitos-within-IMC). To do Nuclei
next, rerun with --target-name Nuclei --target-ims <nuclei .ims path>.

Cluster use (Janelia LSF cluster: bsub, not SLURM)
---------------------------------------------------
Each invocation processes either the full filtered label set, an explicit
--label-ids list, or one contiguous shard of the filtered set via
--shard-index/--num-shards. That maps directly onto an LSF job array, one
task per shard, using $LSB_JOBINDEX (1-based) as the shard index:

    bsub -n 3 -J "MitosWithinIMC[1-200]%50" -o logs/mitos_%I.out \
      "python imc_interior_stats.py --target-name Mitos \
         --target-ims /nrs/path/MaskedMito.ims \
         --shard-index \$((LSB_JOBINDEX - 1)) --num-shards 200 \
         --out results/Mitos_shard\$LSB_JOBINDEX.csv"

then concatenate the per-shard CSVs afterward (e.g. `pd.concat` over
results/Mitos_shard*.csv). `%50` throttles to 50 concurrent tasks. --workers
adds local multiprocessing within a single shard/task (needs proportionally
more -n slots) and composes fine with sharding.

Resource sizing: each LSF slot (-n) is 1 CPU + 15GB memory. The morphological
fill (distance_transform_edt x4 + per-slice hole fill) and marching_cubes are
single-threaded per label and memory-hungry -- one large label's bounding box
was observed using ~19GB RSS, so request at least 2-3 slots per worker (i.e.
per concurrent label) rather than sizing off CPU count alone. Bounding-box
voxel counts vary enormously by label (spot-checked distribution: median
~4e8 voxels, 99th pct ~1e9, max ~1.3e9 in this dataset), so per-label runtime
is also highly variable (seconds to ~10+ minutes) -- use the "local" queue
(14-day max, default) rather than "short" (1hr) unless shards are small
enough that a worst-case cluster of large labels in one shard still finishes
within an hour. The .ims files themselves should stay on /nrs or /groups
(h5py only reads the small hyperslab per label, not the whole file) --
they're far too large to copy to per-node /scratch (~20GB/slot).
"""

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.measure import marching_cubes, mesh_surface_area

DEFAULT_DATASET_PATH = "/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data"

# Maps the CutoutBox's (dim1,dim2,dim3) axis order onto this dataset's native
# HDF5 axis order. This is NOT universal across .ims files -- it depends on
# the conversion pipeline/version that wrote the file. (2,0,1) -- i.e. HDF5
# axis order is (dim3,dim1,dim2), which via the Imaris-confirmed COM axis
# order (dim1=Y, dim2=X, dim3=Z) means the file stores data as (Z,Y,X) -- was
# verified against IMCProofread_06182026.ims and 7118mito_proofread_masked.ims
# by checking that count(cutout==LabelID) exactly equals the CSV's Volume for
# several labels. It was found by comparing the dataset's padded (chunk-
# aligned) shape against the true, unpadded extents in the file's
# DataSetInfo/Core Metadata (SizeX/SizeY/SizeZ attributes): match each
# attribute to the axis whose padded size equals ceil(attr / chunk) * chunk
# for that axis's chunk size. If you point this at a differently-converted
# .ims file, re-derive/re-verify this permutation before trusting results --
# do not assume it carries over (see --axis-perm).
DEFAULT_AXIS_PERM = (2, 0, 1)

log = logging.getLogger("imc_interior_stats")


def inverse_perm(perm):
    inv = [0, 0, 0]
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


# --------------------------------------------------------------------------
# Filtered label table (replaces Tfilt in oneatatime_EsrahAnalysis.m)
# --------------------------------------------------------------------------

def load_filtered_table(csv_path, min_volume, max_volume, max_raddist):
    df = pd.read_csv(csv_path)
    df = df[(df.Volume > min_volume) & (df.Volume < max_volume) & (df.RadDist < max_raddist)]
    return df.set_index("LabelID", drop=False)


# --------------------------------------------------------------------------
# Cutout extraction straight from the .ims HDF5 dataset (IMScutout_v3.m logic)
# --------------------------------------------------------------------------

def cutout_box(row):
    """(2,3) [start;end] x [dim1,dim2,dim3], in the same axis order as the
    CutoutBox_1..6 CSV/table columns (pre axis-swap)."""
    return np.array(
        [
            [row.CutoutBox_1, row.CutoutBox_3, row.CutoutBox_5],
            [row.CutoutBox_2, row.CutoutBox_4, row.CutoutBox_6],
        ]
    )


def read_cutout(dataset, row, axis_perm=DEFAULT_AXIS_PERM):
    """Read one label's bounding box out of an open h5py Dataset.

    `axis_perm` reorders the CutoutBox's (dim1,dim2,dim3) columns onto this
    dataset's native HDF5 axis order before slicing, then the result is
    permuted back so the returned array is always in (dim1,dim2,dim3) order
    -- the same convention as props.CutoutBox in the .mat/CSV. See
    DEFAULT_AXIS_PERM above for how that permutation is derived/verified;
    it is per-file, not universal, so re-verify for a new .ims source.
    """
    box = cutout_box(row)
    swapped = box[:, list(axis_perm)]
    start = (swapped[0] - 1).astype(int)  # CutoutBox is 1-based (MATLAB)
    count = (swapped[1] - swapped[0]).astype(int)
    sl = tuple(slice(int(s), int(s + c)) for s, c in zip(start, count))
    raw = dataset[sl]
    return np.transpose(raw, inverse_perm(axis_perm))


def to_tif_order(cutout):
    """(dim1,dim2,dim3) natural order -> (slices,rows,cols) for tifffile,
    matching what saveastiff/tiffreadVolume produce in the MATLAB scripts."""
    return np.transpose(cutout, (2, 0, 1))


# --------------------------------------------------------------------------
# IMC interior fill (bwdist-based close/fill/close from oneatatime_EsrahAnalysis.m)
# --------------------------------------------------------------------------

def bwdist(mask):
    """MATLAB bwdist(BW): distance to nearest True voxel. scipy's EDT gives
    distance to nearest zero of its input, so run it on the complement."""
    return distance_transform_edt(~mask)


def dilate(mask, radius):
    return bwdist(mask) <= radius


def erode(mask, radius):
    return bwdist(~mask) > radius


def fill_imc_interior(imc_binary, close_radius):
    """close -> per-slice 2D hole fill -> close, replicating the bwdist-based
    sequence in oneatatime_EsrahAnalysis.m (imclose/imfill directly were too
    slow at this volume size)."""
    closed = dilate(imc_binary, close_radius)
    closed = erode(closed, close_radius)

    filled = np.empty_like(closed)
    for z in range(closed.shape[2]):
        filled[:, :, z] = binary_fill_holes(closed[:, :, z])

    filled = dilate(filled, close_radius)
    filled = erode(filled, close_radius)
    return filled


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------

def surface_area(mask, voxel_size=(1.0, 1.0, 1.0)):
    if not mask.any():
        return 0.0
    padded = np.pad(mask, 1)  # avoid open-boundary mesh artifacts
    try:
        verts, faces, _, _ = marching_cubes(padded.astype(np.uint8), level=0.5, spacing=voxel_size)
    except (RuntimeError, ValueError):
        return 0.0
    return float(mesh_surface_area(verts, faces))


def process_one_label(label_id, row, imc_ds, target_ds, close_radius, target_name,
                       save_tifs=False, tif_dir=None, voxel_size=(1.0, 1.0, 1.0),
                       imc_exact_label=True, volume_check_tol=0.05, axis_perm=DEFAULT_AXIS_PERM):
    """imc_exact_label=True isolates this label's own voxels (imc_raw ==
    label_id) before filling -- correct when the IMC channel is an instance
    label map with multiple objects per bounding box. Set False if the IMC
    channel is a plain binary mask (background/foreground only)."""
    result = {
        "LabelID": label_id,
        "Volume": np.nan,
        "SurfaceArea": np.nan,
        "IMCVolume": row.Volume,
        "IMCVoxelCount": np.nan,
        "IMCFilledVolume": np.nan,
        "TargetInstanceCount": np.nan,
    }
    try:
        imc_raw = read_cutout(imc_ds, row, axis_perm)
        imc_allobjects = imc_raw > 0
        imc_mask = (imc_raw == label_id) if imc_exact_label else imc_allobjects
        target_raw = read_cutout(target_ds, row, axis_perm)
        target_cutout = target_raw > 0

        imc_voxel_count = int(np.count_nonzero(imc_mask))
        result["IMCVoxelCount"] = imc_voxel_count
        if row.Volume and abs(imc_voxel_count - row.Volume) / row.Volume > volume_check_tol:
            log.warning(
                "Label %s: IMC mask voxel count (%d) differs from CSV Volume (%d) by >%.0f%% -- "
                "the stats table's CutoutBox/LabelID likely doesn't match this .ims file.",
                label_id, imc_voxel_count, row.Volume, volume_check_tol * 100,
            )

        imc_filled = fill_imc_interior(imc_mask, close_radius)
        within_imc = target_cutout & imc_filled

        result["Volume"] = int(np.count_nonzero(within_imc))
        result["SurfaceArea"] = surface_area(within_imc, voxel_size)
        result["IMCFilledVolume"] = int(np.count_nonzero(imc_filled))
        # Distinct target-organelle instance IDs intersecting the filled IMC
        # interior (e.g. 2 separate Mitos objects both touching this IMC ->
        # TargetInstanceCount=2). Only meaningful if the target channel is
        # itself instance-labeled (unique integer per object), like this
        # dataset's Mitos channel; against a plain binary mask this just
        # collapses to 0 or 1.
        target_ids_in_imc = np.unique(target_raw[within_imc])
        result["TargetInstanceCount"] = int(np.count_nonzero(target_ids_in_imc))

        if save_tifs:
            folder = Path(tif_dir) / f"Label_{label_id}"
            folder.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(folder / f"IMC_Label_{label_id}.tif", to_tif_order(imc_mask.astype(np.uint8) * 255))
            tifffile.imwrite(folder / f"IMC_allobjects_Label_{label_id}.tif", to_tif_order(imc_allobjects.astype(np.uint8) * 255))
            tifffile.imwrite(folder / f"{target_name}_Label_{label_id}.tif", to_tif_order(target_cutout.astype(np.uint8) * 255))
            tifffile.imwrite(folder / f"IMCfilled_Label_{label_id}.tif", to_tif_order(imc_filled.astype(np.uint8) * 255))
            tifffile.imwrite(folder / f"{target_name}_withinIMC_Label_{label_id}.tif", to_tif_order(within_imc.astype(np.uint8) * 255))
    except Exception as exc:  # keep going on a bad label, same as the MATLAB try/catch
        log.warning("Label %s failed: %s", label_id, exc)

    return result


# --------------------------------------------------------------------------
# Local multiprocessing (each worker opens its own h5py.File; File handles
# aren't shared across processes, which also matches how a cluster job would
# run -- one process, its own file handles, no shared state)
# --------------------------------------------------------------------------

_WORKER = {}


def _init_worker(imc_ims, target_ims, dataset_path):
    _WORKER["imc_ds"] = h5py.File(imc_ims, "r")[dataset_path]
    _WORKER["target_ds"] = h5py.File(target_ims, "r")[dataset_path]


def _worker_task(args):
    label_id, row, close_radius, target_name, save_tifs, tif_dir, voxel_size, imc_exact_label, axis_perm = args
    return process_one_label(
        label_id, row, _WORKER["imc_ds"], _WORKER["target_ds"], close_radius,
        target_name, save_tifs, tif_dir, voxel_size, imc_exact_label, axis_perm=axis_perm,
    )


def select_labels(table, label_ids, shard_index, num_shards):
    all_ids = table.index.to_numpy()
    if label_ids:
        return [lid for lid in label_ids if lid in table.index]
    if num_shards:
        return list(np.array_split(all_ids, num_shards)[shard_index])
    return list(all_ids)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imc-ims", default="IMCProofread_06182026.ims", help="Imaris file with the IMC segmentation")
    p.add_argument("--target-ims", default="7118mito_proofread_masked.ims", help="Imaris file with the target organelle segmentation")
    p.add_argument("--target-name", default="Mitos", help="Name of the organelle being measured this run")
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
                         ".ims file's native HDF5 axis order -- see DEFAULT_AXIS_PERM's docstring for "
                         "how to re-derive this for a differently-converted .ims file. "
                         f"Default {DEFAULT_AXIS_PERM} is verified for IMCProofread_06182026.ims / "
                         "7118mito_proofread_masked.ims only.")
    p.add_argument("--voxel-size", type=float, nargs=3, default=(1.0, 1.0, 1.0), metavar=("DIM1", "DIM2", "DIM3"),
                    help="Physical voxel size for SurfaceArea, in the same axis order as CutoutBox; default is raw voxel units")
    p.add_argument("--out", default=None, help="Output CSV path (default: <target-name>_withinIMC.csv)")
    p.add_argument("--save-tifs", action="store_true", help="Also write per-label QC TIFFs (raw + filled + masked)")
    p.add_argument("--tif-dir", default=None, help="Directory for --save-tifs output (default: alongside --out)")
    p.add_argument("--label-ids", default=None, help="Comma-separated LabelIDs to process, overriding sharding/all")
    p.add_argument("--shard-index", type=int, default=None, help="0-based shard index for cluster job arrays")
    p.add_argument("--num-shards", type=int, default=None, help="Total number of shards for cluster job arrays")
    p.add_argument("--workers", type=int, default=1, help="Local worker processes within this shard/run")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                         format="%(asctime)s %(levelname)s %(message)s")

    if (args.shard_index is None) != (args.num_shards is None):
        p.error("--shard-index and --num-shards must be given together")

    out_path = Path(args.out) if args.out else Path(f"{args.target_name}_withinIMC.csv")
    tif_dir = args.tif_dir or (out_path.parent / f"{args.target_name}_QC_tifs")
    label_ids = [int(x) for x in args.label_ids.split(",")] if args.label_ids else None

    table = load_filtered_table(args.csv, args.min_volume, args.max_volume, args.max_raddist)
    selected = select_labels(table, label_ids, args.shard_index, args.num_shards)
    log.info("Processing %d of %d filtered labels", len(selected), len(table))
    if not selected:
        log.warning("No labels selected -- nothing to do.")
        pd.DataFrame(columns=["LabelID", "Volume", "SurfaceArea", "IMCVolume", "IMCVoxelCount", "IMCFilledVolume", "TargetInstanceCount"]).to_csv(out_path, index=False)
        return

    voxel_size = tuple(args.voxel_size)
    results = []

    imc_exact_label = not args.imc_binary
    axis_perm = tuple(int(x) for x in args.axis_perm.split(","))

    if args.workers > 1:
        tasks = [
            (lid, table.loc[lid], args.close_radius, args.target_name, args.save_tifs, str(tif_dir), voxel_size, imc_exact_label, axis_perm)
            for lid in selected
        ]
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.imc_ims, args.target_ims, args.dataset_path),
        ) as pool:
            for result in pool.map(_worker_task, tasks):
                results.append(result)
    else:
        with h5py.File(args.imc_ims, "r") as imc_f, h5py.File(args.target_ims, "r") as target_f:
            imc_ds = imc_f[args.dataset_path]
            target_ds = target_f[args.dataset_path]
            for lid in selected:
                results.append(
                    process_one_label(
                        lid, table.loc[lid], imc_ds, target_ds, args.close_radius,
                        args.target_name, args.save_tifs, tif_dir, voxel_size, imc_exact_label,
                        axis_perm=axis_perm,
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
