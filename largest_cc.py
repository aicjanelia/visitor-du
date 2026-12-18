"""Keep the largest 3D connected component of a TIFF-series segmentation.

Exact slab-wise connected components (cc3d, 26-connectivity) with a union-find
merge across the shared face of adjacent slabs. Memory use is bounded by the
slab size, not the volume size.

Stages: bbox -> label slabs -> merge -> write cleaned series.
Usage example:
  python largest_cc.py path\to\sporoblasttifseries path\to\outputlargestcc
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cc3d
import numpy as np
import tifffile
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CONN = 26


def read_slice(path):
    return tifffile.imread(path)


def scan_bbox(path):
    a = read_slice(path)
    ys = np.flatnonzero(a.any(axis=1))
    if ys.size == 0:
        return None
    xs = np.flatnonzero(a.any(axis=0))
    return int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1


def load_slab(files, bbox):
    y0, y1, x0, x1 = bbox
    vol = np.empty((len(files), y1 - y0, x1 - x0), dtype=np.uint8)
    for i, f in enumerate(files):
        vol[i] = read_slice(f)[y0:y1, x0:x1]
    return vol


def label_slab(args):
    """Pass 1: per-slab labels -> (counts per local label, first plane, last plane)."""
    k, files, bbox = args
    t = time.time()
    vol = load_slab(files, bbox)
    t_read = time.time() - t
    t = time.time()
    lab, n = cc3d.connected_components(vol > 0, connectivity=CONN, return_N=True)
    del vol
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    first, last = lab[0].copy(), lab[-1].copy()
    return k, n, counts, first, last, t_read, time.time() - t


def face_pairs(plane_a, plane_b, off_a, off_b):
    """Global-id pairs of touching foreground voxels across a face (26-conn)."""
    h, w = plane_a.shape
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            a = plane_a[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            b = plane_b[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
            m = (a > 0) & (b > 0)
            if m.any():
                # 1-D int64 keys dedupe far faster than np.unique(axis=0)
                key = a[m].astype(np.int64) * (1 << 31) + b[m].astype(np.int64)
                out.append(np.unique(key))
    if not out:
        return np.empty((0, 2), np.int64)
    key = np.unique(np.concatenate(out))
    return np.stack([(key >> 31) + off_a, (key & ((1 << 31) - 1)) + off_b], axis=1)


def write_slab(args):
    """Pass 2: recompute labels, keep winning component, write full-size slices."""
    k, files, bbox, keep, out_dir, shape = args
    vol = load_slab(files, bbox)
    lab = cc3d.connected_components(vol > 0, connectivity=CONN)
    mask = keep[lab]  # keep[0] is False
    del lab
    vol *= mask
    y0, y1, x0, x1 = bbox
    for i, f in enumerate(files):
        full = np.zeros(shape, np.uint8)
        full[y0:y1, x0:x1] = vol[i]
        tifffile.imwrite(Path(out_dir) / Path(f).name, full, compression="zlib")
    return k, int(mask.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--slab", type=int, default=128, help="slices per slab")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start", type=int, default=0, help="first slice index (testing)")
    ap.add_argument("--stop", type=int, default=None, help="last slice index, exclusive")
    ap.add_argument("--no-write", action="store_true", help="only compute the stats")
    ap.add_argument("--verify", action="store_true",
                    help="testing: compare with in-RAM cc3d on the same sub-stack")
    a = ap.parse_args()

    files = sorted(Path(a.in_dir).glob("*.tif"))[a.start:a.stop]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = read_slice(files[0]).shape
    print(f"{len(files)} slices, slice shape {shape}", flush=True)
    t0 = time.time()

    with ProcessPoolExecutor(a.workers) as ex:
        # Pass 0: bounding box of all foreground
        bbs = [b for b in ex.map(scan_bbox, files, chunksize=8) if b is not None]
        if not bbs:
            sys.exit("no foreground found")
        bb = np.array(bbs)
        bbox = (int(bb[:, 0].min()), int(bb[:, 1].max()), int(bb[:, 2].min()), int(bb[:, 3].max()))
        print(f"bbox y0,y1,x0,x1 = {bbox}  ({time.time() - t0:.0f}s)", flush=True)

        # Pass 1: per-slab labels
        slabs = [files[i:i + a.slab] for i in range(0, len(files), a.slab)]
        res = {}
        for r in ex.map(label_slab, [(k, s, bbox) for k, s in enumerate(slabs)]):
            res[r[0]] = r
            print(f"slab {r[0] + 1}/{len(slabs)}: {r[1]} comps, read {r[5]:.0f}s, cc {r[6]:.0f}s", flush=True)

        # Merge across slab faces
        offs = np.concatenate([[0], np.cumsum([res[k][1] for k in range(len(slabs))])])
        total = int(offs[-1]) + 1  # id 0 = background, global id = local + offs[k]
        pairs = [face_pairs(res[k][4], res[k + 1][3], offs[k], offs[k + 1]) for k in range(len(slabs) - 1)]
        pairs = np.concatenate(pairs) if pairs else np.empty((0, 2), np.int64)
        g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(total, total))
        ncomp, root = connected_components(g, directed=False)
        sizes = np.zeros(total, np.int64)
        for k in range(len(slabs)):
            c = res[k][2]
            np.add.at(sizes, root[offs[k] + np.arange(1, len(c))], c[1:])
        sizes[root[0]] = 0  # node 0 is background, isolated: its component id has no foreground
        win = int(np.argmax(sizes))
        fg = int(sizes.sum())
        stats = {"n_components": int((sizes > 0).sum()), "largest_voxels": int(sizes[win]),
                 "total_foreground_voxels": fg, "largest_fraction": float(sizes[win] / fg),
                 "second_largest_voxels": int(np.sort(sizes)[-2]), "bbox": bbox,
                 "slices": [str(files[0].name), str(files[-1].name)]}
        print(json.dumps(stats, indent=1), flush=True)
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=1))
        print(f"merge done ({time.time() - t0:.0f}s)", flush=True)

        # Pass 2: write cleaned series
        kept = 0
        if not a.no_write:
            jobs = []
            for k, s in enumerate(slabs):
                lut = np.zeros(res[k][1] + 1, bool)
                # sizes is indexed by component id, so win is a component id (not a node)
                lut[1:] = root[offs[k] + np.arange(1, res[k][1] + 1)] == win
                jobs.append((k, s, bbox, lut, str(out_dir), shape))
            for k, n in ex.map(write_slab, jobs):
                kept += n
                print(f"wrote slab {k + 1}/{len(slabs)}", flush=True)
            assert kept == stats["largest_voxels"], (kept, stats["largest_voxels"])

    if a.verify:
        vol = np.stack([read_slice(f) for f in files]) > 0
        lab, n = cc3d.connected_components(vol, connectivity=CONN, return_N=True)
        cnt = np.sort(np.bincount(lab.ravel())[1:])[::-1]
        ok = n == stats["n_components"] and cnt[0] == stats["largest_voxels"]
        print(f"VERIFY in-RAM: comps={n} largest={cnt[0]} -> {'MATCH' if ok else 'MISMATCH'}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
