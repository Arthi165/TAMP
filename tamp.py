import argparse, os, sys, io, copy, json, math, time, random, struct, warnings
import zipfile, collections
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (confusion_matrix, roc_auc_score,
                             precision_score, recall_score, f1_score,
                             average_precision_score)
from sklearn.model_selection import StratifiedKFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import imageio.v2 as imageio
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")
import os
from glob import glob
import numpy as np
import open3d as o3d

def parse_args():
    ap = argparse.ArgumentParser(description="TAMP-NFC")
    ap.add_argument("--tamp_zip",    default="TAMP.zip")
    ap.add_argument("--ply_dir",     default="pointclouds/point_clouds_sparse",
                    help="Directory with *.ply files (split_scene_XXXX_camera_annYYYY.ply)")
    ap.add_argument("--out_dir",     default="tamp_outputs")
    ap.add_argument("--epochs",      type=int,   default=20)
    ap.add_argument("--batch",       type=int,   default=64)
    ap.add_argument("--lr",          type=float, default=1e-3)
    ap.add_argument("--threshold",   type=float, default=0.50,
                    help="Feasibility threshold. Default 0.50. Optimal threshold\n"
                         "is auto-tuned from val set after training.")
    ap.add_argument("--n_pts",       type=int,   default=512)
    ap.add_argument("--tamp_scenes", type=int,   default=70)
    ap.add_argument("--n_folds",     type=int,   default=5)
    ap.add_argument("--seed",        type=int,   default=42)
    ap.add_argument("--device",      default="auto")
    ap.add_argument("--subsample",   type=float, default=1.00,
                    help="Fraction of TRAINING records to use (0.0-1.0). "
                         "Default 1.0 = use all training data. Val/test are never subsampled.")
    ap.add_argument("--ply_cache",   type=int,   default=300,
                    help="Max PLY files held in RAM at once (LRU). "
                         "100 files. Use 0 to disable caching.")

    return ap.parse_args()

def debug_ply_loading(ply_dir, max_files=10):
    ply_files = glob(os.path.join(ply_dir, "*.ply"))

    if not ply_files:
        print("No .ply files found in:", ply_dir)
        return

    print(f"Found {len(ply_files)} .ply files\n")

    for f in ply_files[:max_files]:
        print(f"\n File: {os.path.basename(f)}")

        size_mb = os.path.getsize(f) / (1024 * 1024)
        print(f" Disk size: {size_mb:.2f} MB")

        pcd = o3d.io.read_point_cloud(f)

        num_points = len(pcd.points)
        if num_points == 0:
            print("Empty point cloud!")
            continue
        else:
            print(f"Loaded successfully")

        print(f"Points: {num_points}")

        points_np = np.asarray(pcd.points)
        mem_mb = points_np.nbytes / (1024 * 1024)
        print(f"Memory usage: {mem_mb:.2f} MB")

    print("\n... Done (showing limited files)")

ply_dir = "pointclouds/point_clouds_sparse"
debug_ply_loading(ply_dir)

class Config:

    SA1_NPTS = 128; SA1_RADII = [0.02, 0.05, 0.10]; SA1_K = [16, 32, 64]
    SA1_OUT  = [64, 96, 128]

    SA2_NPTS = 32;  SA2_RADII = [0.10, 0.20, 0.40]; SA2_K = [32, 64, 128]
    SA2_OUT  = [128, 192, 256]

    SA3_NPTS = 1;   SA3_RADII = [1e9];               SA3_K = [1024]
    SA3_OUT  = [512]

    META_DIM    = 8
    META_HIDDEN = [64, 128]
    META_OUT    = 128

    HEAD_DIMS = [512, 256, 128]
    DROPOUT   = 0.30

    FOCAL_GAMMA  = 2.0
    POS_WEIGHT   = 1.0
    WEIGHT_DECAY = 1e-4
    WARMUP_FRAC  = 0.08
    PATIENCE     = 8

    FRANKA_DH = [
        (0.000,  0.333,  0.000,       0.0),
        (0.000,  0.000, -math.pi/2,   0.0),
        (0.000,  0.316,  math.pi/2,   0.0),
        (0.0825, 0.000,  math.pi/2,   0.0),
       (-0.0825, 0.384, -math.pi/2,   0.0),
        (0.000,  0.000,  math.pi/2,   0.0),
        (0.088,  0.107,  math.pi/2,   0.0),
    ]
    FRANKA_LIM = np.array([
        [-2.8973,  2.8973],
        [-1.7628,  1.7628],
        [-2.8973,  2.8973],
        [-3.0718, -0.0698],
        [-2.8973,  2.8973],
        [-0.0175,  3.7525],
        [-2.8973,  2.8973],
    ])

    def __init__(self, args):
        self.SA1_RADII  = list(self.SA1_RADII);  self.SA1_K = list(self.SA1_K)
        self.SA1_OUT    = list(self.SA1_OUT)
        self.SA2_RADII  = list(self.SA2_RADII);  self.SA2_K = list(self.SA2_K)
        self.SA2_OUT    = list(self.SA2_OUT)
        self.SA3_RADII  = list(self.SA3_RADII);  self.SA3_K = list(self.SA3_K)
        self.SA3_OUT    = list(self.SA3_OUT)
        self.META_HIDDEN= list(self.META_HIDDEN)
        self.HEAD_DIMS  = list(self.HEAD_DIMS)
        self.FRANKA_DH  = list(self.FRANKA_DH)
        self.FRANKA_LIM = self.FRANKA_LIM.copy()

        self.SA1_DIM = sum(self.SA1_OUT)
        self.SA2_DIM = sum(self.SA2_OUT)
        self.SA3_DIM   = sum(self.SA3_OUT)
        self.pos_weight = 1.0

        self.tamp_zip    = args.tamp_zip
        self.ply_dir     = args.ply_dir
        self.out_dir     = args.out_dir
        self.epochs      = args.epochs
        self.batch       = args.batch
        self.lr          = args.lr
        self.threshold   = args.threshold
        self.n_pts       = args.n_pts
        self.tamp_scenes = args.tamp_scenes
        self.n_folds     = args.n_folds
        self.seed        = args.seed
        self.subsample   = float(getattr(args, "subsample", 0.50))
        self.ply_cache_n = int(getattr(args, "ply_cache", 100))

        dev = args.device
        self.device = torch.device(
            "cuda" if (dev == "auto" and torch.cuda.is_available())
            else ("cpu" if dev == "auto" else dev))

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

        for sub in ("figures", "gifs", "checkpoints"):
            os.makedirs(os.path.join(self.out_dir, sub), exist_ok=True)

    def banner(self):
        w = 66
        print("═"*w )
        for line in [
            f"{'TAMP-NFC v5  ·  Neural Feasibility Checking':^{w}}",
            f"{'PointNet++ MSG + Grasp-Meta + Franka IK':^{w}}",
            "─"*w,
            f"  device={self.device}  epochs={self.epochs}  "
            f"batch={self.batch}  lr={self.lr:.0e}",
            f"  threshold={self.threshold}  n_pts={self.n_pts}  "
            f"  meta_dim={self.META_DIM}  (pre-MP features only)",
            f"  ply_dir={'SET' if self.ply_dir else 'NOT SET — meta-only fallback'}",
            f"  ply_cache={self.ply_cache_n} files in RAM",
            f"  out_dir={self.out_dir}",
        ]:
            print(f"║{line:<{w}}║")
        print("╚" + "═"*w + "╝")
        if not self.ply_dir:
            print("\n   WARNING: --ply_dir not set.")
            print("     Without PLY point clouds, PointNet++ receives noise input.")
            print("     Set --ply_dir /path/to/point_clouds_sparse for real results.\n")

def parse_ply(path_or_bytes) -> np.ndarray:
    if isinstance(path_or_bytes, (str, Path)):
        with open(path_or_bytes, "rb") as fh:
            raw = fh.read()
    else:
        raw = path_or_bytes

    buf = io.BytesIO(raw)
    n_verts, props = 0, []
    while True:
        line = buf.readline().decode("utf-8", errors="ignore").strip()
        if line.startswith("element vertex"):
            n_verts = int(line.split()[-1])
        if line.startswith("property"):
            parts = line.split()
            props.append((parts[1], parts[2]))
        if line == "end_header":
            break

    np_type = {"float": np.float32, "float32": np.float32,
               "double": np.float64, "float64": np.float64,
               "uchar": np.uint8,  "uint8": np.uint8,
               "int": np.int32,    "int32": np.int32,
               "ushort": np.uint16}
    dtype  = np.dtype([(name, np_type.get(ptype, np.uint8))
                        for ptype, name in props])
    verts  = np.frombuffer(buf.read(), dtype=dtype, count=n_verts)

    out = np.zeros((n_verts, 6), dtype=np.float32)
    for i, ax in enumerate(("x", "y", "z")):
        if ax in verts.dtype.names:
            out[:, i] = verts[ax].astype(np.float32)
    for i, ch in enumerate(("red", "green", "blue")):
        out[:, 3+i] = (verts[ch].astype(np.float32) / 255.0
                       if ch in verts.dtype.names else 0.5)
    return out

def local_patch(scene: np.ndarray, centre: np.ndarray,
                radius: float, n: int, rng) -> np.ndarray:
    d2    = np.sum((scene[:, :3] - centre) ** 2, axis=1)
    local = scene[d2 <= radius ** 2]
    if len(local) < 32:
        local = scene[np.argsort(d2)[:max(32, n)]]
    idx   = rng.choice(len(local), n, replace=(len(local) < n))
    p     = local[idx].copy()
    p[:, :3] -= centre
    scale    = np.linalg.norm(p[:, :3], axis=1).max() + 1e-8
    p[:, :3] /= scale
    return p.astype(np.float32)

class PLYLoader:

    def __init__(self, ply_dir: str, cache_size: int = 100):
        self.ply_dir    = ply_dir
        self.cache_size = cache_size
        self._cache: collections.OrderedDict = collections.OrderedDict()
        self._index: dict = {}
        if ply_dir and os.path.isdir(ply_dir):
            for fn in os.listdir(ply_dir):
                if not fn.endswith(".ply"):
                    continue
                base = fn.replace(".ply", "")
                if base and base[0].isdigit():
                    parts = base.split("_", 1)
                    if parts[0].isdigit():
                        base = parts[1]
                self._index[base] = os.path.join(ply_dir, fn)
        extra = ("/mnt/user-data/uploads/"
                 "1775628035697_test_novel_scene_0160_kinect_ann0000.ply")
        if os.path.isfile(extra):
            self._index["test_novel_scene_0160_kinect_ann0000"] = extra

    def __len__(self):
        return len(self._index)

    def get(self, key: str):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        path = self._index.get(key)
        if path is None:
            return None

        try:
            pc = parse_ply(path)
        except Exception:
            return None

        if self.cache_size != 0:
            if self.cache_size > 0 and len(self._cache) >= self.cache_size:
                self._cache.popitem(last=False)
            self._cache[key] = pc

        return pc

class GraspDataset(Dataset):

    _SPLIT_SEED = {
        "train": 0, "train_1": 1, "train_2": 2, "train_3": 3, "train_4": 4,
        "test_seen": 100, "test_novel": 200, "test_similar": 300,
    }

    def __init__(self, df: pd.DataFrame, cfg: Config,
                 npz_cache: dict, ply_loader,
                 split_name: str, augment: bool = False):
        self.df         = df.reset_index(drop=True)
        self.cfg        = cfg
        self.npz_cache  = npz_cache
        self.ply_loader = ply_loader
        self.augment    = augment

        offset   = self._SPLIT_SEED.get(split_name, abs(hash(split_name)) % 10000)
        self._rng = np.random.default_rng(cfg.seed + offset)

    def __len__(self):
        return len(self.df)

    @staticmethod
    def _augment(pts: np.ndarray, rng) -> np.ndarray:
        pts = pts.copy()
        th  = rng.uniform(0, 2 * math.pi)
        c, s = math.cos(th), math.sin(th)
        pts[:, :3] = pts[:, :3] @ np.array([[c,-s,0],[s,c,0],[0,0,1]],
                                             dtype=np.float32).T
        for axis in (0, 1):
            a = rng.uniform(-0.05, 0.05)
            ca, sa = math.cos(a), math.sin(a)
            R = (np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]], dtype=np.float32)
                 if axis == 0
                 else np.array([[ca,0,sa],[0,1,0],[-sa,0,ca]], dtype=np.float32))
            pts[:, :3] = pts[:, :3] @ R.T
        pts[:, :3] += (rng.standard_normal(pts[:, :3].shape)
                       .astype(np.float32) * 0.005)
        pts[:, :3] *= rng.uniform(0.90, 1.10)
        n     = len(pts)
        drop  = max(1, int(n * 0.10))
        src   = rng.choice(n, drop, replace=False)
        dst   = rng.choice(n, drop, replace=False)
        pts[dst] = pts[src]
        return pts

    def __getitem__(self, idx):
        row     = self.df.iloc[idx]
        label   = int(row["feasible"])
        key     = str(row["key"])
        mp_time = float(row.get("total_time_s", 0.0))
        n       = self.cfg.n_pts

        npz_key = key.rsplit("_obj", 1)[0] + f"_obj{int(row['obj_id']):03d}"
        npz     = self.npz_cache.get(npz_key)

        ply_key = (f"{row['split']}_scene_{int(row['scene_id']):04d}"
                   f"_{row['camera']}_ann{int(row['ann_id']):04d}")
        if hasattr(self.ply_loader, 'get'):
            ply = self.ply_loader.get(ply_key)
        else:
            ply = None

        if npz is not None:
            n_avail = int(npz["poses"].shape[0])
            best_gi = int(np.argmax(npz["scores"]))
            gpt     = npz["grasp_points_table"][best_gi].astype(np.float32)
            score   = float(npz["scores"][best_gi])
            width   = float(npz["widths"][best_gi])
            depth   = float(npz["depths"][best_gi])
        else:
            gpt     = np.zeros(3, dtype=np.float32)
            score   = 0.30; width = 0.06; depth = 0.04; n_avail = 20

        if ply is not None and len(ply) > 0:
            patch = local_patch(ply, gpt, radius=0.25, n=n, rng=self._rng)
        else:
            patch = self._rng.standard_normal((n, 6)).astype(np.float32) * 0.04
            patch[:, 3:] = np.clip(patch[:, 3:] + 0.5, 0.0, 1.0)

        if self.augment:
            patch = self._augment(patch, self._rng)

        meta = np.array([
            score,
            width  / 0.10,
            depth  / 0.06,
            float(gpt[0]) / 0.5,
            float(gpt[1]) / 0.5,
            float(gpt[2]) / 0.5,
            float(n_avail) / 20.0,
            1.0 if str(row.get("camera", "kinect")) == "kinect" else 0.0,
        ], dtype=np.float32)

        return {
            "points":  torch.from_numpy(patch),
            "meta":    torch.from_numpy(meta),
            "label":   torch.tensor(float(label)),
            "key":     key,
            "mp_time": torch.tensor(mp_time),
            "gpt":     torch.from_numpy(gpt),
        }

def load_data(cfg: Config):
    from sklearn.model_selection import train_test_split as _tts

    if not os.path.isfile(cfg.tamp_zip):
        print(f"  ERROR: {cfg.tamp_zip} not found. Pass --tamp_zip /path/to/TAMP.zip")
        sys.exit(1)

    tamp_z = zipfile.ZipFile(cfg.tamp_zip)

    feas_z    = zipfile.ZipFile(io.BytesIO(tamp_z.read("TAMP/feasibility.zip")))
    csv_bytes = feas_z.read("feasibility/analysis/all_objects.csv")
    df        = pd.read_csv(io.StringIO(csv_bytes.decode()))
    df["total_time_s"] = df["total_time_s"].fillna(0.0)
    print(f"  CSV: {len(df):,} records  "
          f"feasible={df['feasible'].sum():,}  "
          f"infeasible={(df['feasible']==0).sum():,}")

    tr_full = df[df["split"].str.startswith("train")].copy()
    val_df  = df[df["split"] == "test_seen"].copy()
    tst_df  = df[df["split"].isin(["test_novel", "test_similar"])].copy()

    if 0.0 < cfg.subsample < 1.0:
        _, tr_df = _tts(tr_full, test_size=cfg.subsample,
                        stratify=tr_full["feasible"], random_state=cfg.seed)
        tr_df = tr_df.copy()
        print(f"  Train subsampled: {len(tr_df):,} / {len(tr_full):,}  "
              f"({cfg.subsample*100:.0f}%)  "
              f"label balance: {tr_df['feasible'].mean()*100:.1f}% feasible")
    else:
        tr_df = tr_full
        print(f"  Train: {len(tr_df):,} records (no subsampling)")

    print(f"  Val: {len(val_df):,}  Test: {len(tst_df):,}  "
          f"(full splits — not subsampled)")

    print("  Loading per-grasp timing …")
    jsonl_raw = feas_z.read("feasibility/results.jsonl").decode(errors="replace")
    timing    = collections.defaultdict(list)
    for line in tqdm(jsonl_raw.strip().split("\n"), desc="  JSONL", leave=False):
        try:
            rec = json.loads(line)
            for pg in rec.get("per_grasp", []):
                timing[pg["reason"]].append(float(pg["time_s"]))
        except Exception:
            pass
    for r, ts in timing.items():
        a = np.array(ts)
        print(f"  {r:20s}  n={len(a):6,}  "
              f"mean={a.mean():.2f}s  median={np.median(a):.2f}s")

    print("  Loading NPZ grasps …")
    grasps_z  = zipfile.ZipFile(io.BytesIO(tamp_z.read("TAMP/grasps.zip")))
    npz_cache = {}
    for name in tqdm([n for n in grasps_z.namelist() if n.endswith(".npz")],
                     desc="  NPZ", leave=False):
        base = os.path.basename(name).replace(".npz", "")
        try:
            npz_cache[base] = np.load(io.BytesIO(grasps_z.read(name)),
                                       allow_pickle=True)
        except Exception:
            pass
    print(f"  Loaded {len(npz_cache):,} NPZ files ")

    ply_loader = PLYLoader(cfg.ply_dir, cache_size=cfg.ply_cache_n)
    n_indexed  = len(ply_loader)
    print(f"  PLY loader: {n_indexed:,} files indexed  "
          f"LRU cache={cfg.ply_cache_n} files "
          f"(≈{cfg.ply_cache_n*2.6:.0f} MB )")
    if n_indexed == 0:
        print("  ⚠  No PLY files found — noise fallback active.")
        print("     Set --ply_dir /path/to/point_clouds_sparse for real accuracy.")

    ds_tr  = GraspDataset(tr_df,  cfg, npz_cache, ply_loader, "train",
                           augment=True)
    ds_val = GraspDataset(val_df, cfg, npz_cache, ply_loader, "test_seen",
                           augment=False)
    ds_tst = GraspDataset(tst_df, cfg, npz_cache, ply_loader, "test_novel",
                           augment=False)

    lbl = tr_df["feasible"].values.astype(int)
    cnt = np.bincount(lbl)
    cfg.pos_weight = float(cnt[0]) / float(cnt[1])
    print(f"  pos_weight set to {cfg.pos_weight:.3f}  "
          f"(infeas={cnt[0]:,} / feas={cnt[1]:,}  — down-weights majority)")

    kw = dict(num_workers=0, pin_memory=False)
    loaders = dict(
        train = DataLoader(ds_tr,  batch_size=cfg.batch, shuffle=True,  **kw),
        val   = DataLoader(ds_val, batch_size=cfg.batch, shuffle=False, **kw),
        test  = DataLoader(ds_tst, batch_size=cfg.batch, shuffle=False, **kw),
    )
    return loaders, df, tr_df, npz_cache, ply_loader, dict(timing)

class SharedMLP(nn.Module):
    def __init__(self, in_ch: int, channels: list):
        super().__init__()
        layers, ch = [], in_ch
        for out in channels:
            layers += [nn.Conv2d(ch, out, 1, bias=False),
                       nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
            ch = out
        self.net    = nn.Sequential(*layers)
        self.out_ch = ch

    def forward(self, x):
        return self.net(x)

class SALayer(nn.Module):
    def __init__(self, n_centroids, radii, k_list, in_ch, out_ch_list):
        super().__init__()
        assert len(radii) == len(k_list) == len(out_ch_list)
        self.S      = n_centroids
        self.radii  = radii
        self.k_list = k_list
        self.mlps   = nn.ModuleList([
            SharedMLP(in_ch + 3, [o, o, o]) for o in out_ch_list
        ])

    def forward(self, xyz, feats):
        B, N, _ = xyz.shape
        S = min(self.S, N)
        cents = self._fps(xyz, S)
        outs  = []
        for radius, K, mlp in zip(self.radii, self.k_list, self.mlps):
            K = min(K, N)
            gxyz, gfeat = self._ball_query(xyz, feats, cents, radius, K)
            cat = torch.cat([gxyz, gfeat], dim=-1)
            cat = cat.permute(0, 3, 1, 2)
            out = mlp(cat)
            outs.append(out.max(dim=3)[0])
        new_feats = torch.cat(outs, dim=1).permute(0, 2, 1)
        return cents, new_feats

    @staticmethod
    def _fps(xyz, S):
        B, N, _ = xyz.shape
        dev  = xyz.device
        sel  = torch.zeros(B, S, dtype=torch.long, device=dev)
        dist = torch.full((B, N), float("inf"), device=dev)
        cur  = torch.zeros(B, dtype=torch.long, device=dev)
        for i in range(S):
            sel[:, i] = cur
            cen  = xyz[torch.arange(B, device=dev), cur].unsqueeze(1)
            dist = torch.minimum(dist, ((xyz - cen)**2).sum(-1))
            cur  = dist.argmax(1)
        return xyz.gather(1, sel.unsqueeze(-1).expand(-1, -1, 3))

    @staticmethod
    def _ball_query(xyz, feats, cents, radius, K):
        B, N, C = feats.shape
        S = cents.shape[1]
        d = torch.cdist(cents, xyz)
        idx = d.argsort(-1)[:, :, :K]
        first = idx[:, :, :1].expand_as(idx)
        idx   = torch.where(d.gather(2, idx) <= radius, idx, first)
        i3    = idx.unsqueeze(-1).expand(-1, -1, -1, 3)
        ic    = idx.unsqueeze(-1).expand(-1, -1, -1, C)
        gxyz  = xyz.unsqueeze(1).expand(-1,S,-1,-1).gather(2, i3) - cents.unsqueeze(2)
        gfeat = feats.unsqueeze(1).expand(-1,S,-1,-1).gather(2, ic)
        return gxyz, gfeat

class NFC(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        C = cfg
        self.sa1 = SALayer(C.SA1_NPTS, C.SA1_RADII, C.SA1_K,
                            in_ch=3, out_ch_list=C.SA1_OUT)
        self.sa2 = SALayer(C.SA2_NPTS, C.SA2_RADII, C.SA2_K,
                            in_ch=C.SA1_DIM, out_ch_list=C.SA2_OUT)
        self.sa3 = SALayer(C.SA3_NPTS, C.SA3_RADII, C.SA3_K,
                            in_ch=C.SA2_DIM, out_ch_list=C.SA3_OUT)

        layers, d = [], C.META_DIM
        for h in C.META_HIDDEN:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True)]
            d = h
        layers += [nn.Linear(d, C.META_OUT), nn.ReLU(inplace=True)]
        self.meta_enc = nn.Sequential(*layers)

        head, d = [], C.SA3_DIM + C.META_OUT
        for h in C.HEAD_DIMS:
            head += [nn.Linear(d, h), nn.BatchNorm1d(h),
                     nn.ReLU(inplace=True), nn.Dropout(C.DROPOUT)]
            d = h
        head += [nn.Linear(d, 1)]
        self.head = nn.Sequential(*head)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, points, meta):
        xyz, f   = points[:, :, :3], points[:, :, 3:]
        xyz, f   = self.sa1(xyz, f)
        xyz, f   = self.sa2(xyz, f)
        _,   f   = self.sa3(xyz, f)
        g        = f.squeeze(1)
        m        = self.meta_enc(meta)
        return self.head(torch.cat([g, m], dim=1)).squeeze(1)

    @torch.no_grad()
    def predict(self, pts: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.sigmoid(self(pts, meta))

class FocalBCE(nn.Module):
    def __init__(self, pos_weight: float, gamma: float):
        super().__init__()
        self.pw = pos_weight
        self.g  = gamma

    def forward(self, logits, targets):
        pw  = torch.tensor(self.pw, device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=pw)
        p_t = torch.sigmoid(logits).detach()
        p_t = torch.where(targets == 1, p_t, 1 - p_t)
        return ((1 - p_t) ** self.g * bce).mean()

def _lr_schedule(step, total, warmup):
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * prog))

def train_epoch(model, loader, criterion, opt, sched, device):
    model.train()
    loss_sum, probs_l, labels_l = 0.0, [], []
    for b in loader:
        pts, meta, lbl = (b["points"].to(device), b["meta"].to(device),
                          b["label"].to(device))
        opt.zero_grad(set_to_none=True)
        logits = model(pts, meta)
        loss   = criterion(logits, lbl)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        loss_sum += loss.item() * len(lbl)
        probs_l.append(torch.sigmoid(logits).detach().cpu().numpy())
        labels_l.append(lbl.cpu().numpy())
    probs  = np.concatenate(probs_l)
    labels = np.concatenate(labels_l).astype(int)
    return loss_sum / len(loader.dataset), probs, labels

@torch.no_grad()
def eval_epoch(model, loader, criterion, device, thr):
    model.eval()
    loss_sum, probs_l, labels_l = 0.0, [], []
    for b in loader:
        pts, meta, lbl = (b["points"].to(device), b["meta"].to(device),
                          b["label"].to(device))
        logits = model(pts, meta)
        loss_sum += criterion(logits, lbl).item() * len(lbl)
        probs_l.append(torch.sigmoid(logits).cpu().numpy())
        labels_l.append(lbl.cpu().numpy())
    probs  = np.concatenate(probs_l)
    labels = np.concatenate(labels_l).astype(int)
    preds  = (probs >= thr).astype(int)
    cm     = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return (loss_sum / len(loader.dataset),
            (preds == labels).mean(),
            fp / max(fp+tn, 1),
            fn / max(fn+tp, 1),
            probs, labels)

def train(model, loaders, cfg: Config) -> dict:
    criterion = FocalBCE(cfg.pos_weight, cfg.FOCAL_GAMMA)
    opt       = optim.AdamW(model.parameters(), lr=cfg.lr,
                             weight_decay=cfg.WEIGHT_DECAY)
    total_s   = cfg.epochs * len(loaders["train"])
    warmup_s  = max(1, int(total_s * cfg.WARMUP_FRAC))
    sched     = optim.lr_scheduler.LambdaLR(
        opt, lambda s: _lr_schedule(s, total_s, warmup_s))
    ckpt_path = os.path.join(cfg.out_dir, "checkpoints", "nfc_best.pt")
    history   = {k: [] for k in ["tr_loss","tr_acc","vl_loss","vl_acc",
                                   "vl_fpr","vl_fnr"]}
    best, patience = float("inf"), 0

    hdr = (f"  {'Ep':>4}  {'TrLoss':>8}  {'TrAcc':>7}  "
           f"{'VlLoss':>8}  {'VlAcc':>7}  {'VlFPR':>7}  {'VlFNR':>7}  {'LR':>9}")
    print(hdr); print("  " + "─"*(len(hdr)-2))

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr_loss, tr_p, tr_g = train_epoch(model, loaders["train"],
                                           criterion, opt, sched, cfg.device)
        tr_acc = ((tr_p >= cfg.threshold).astype(int) == tr_g).mean()
        vl_loss, vl_acc, vl_fpr, vl_fnr, _, _ = eval_epoch(
            model, loaders["val"], criterion, cfg.device, cfg.threshold)

        for k, v in zip(history.keys(),
                         [tr_loss,tr_acc,vl_loss,vl_acc,vl_fpr,vl_fnr]):
            history[k].append(float(v))

        score = vl_loss
        tag   = ""
        if score < best:
            best = score; patience = 0
            torch.save({"epoch": epoch, "state": model.state_dict(),
                        "score": score, "thr": cfg.threshold}, ckpt_path)
            tag = "  ★"
        else:
            patience += 1

        print(f"  {epoch:4d}  {tr_loss:8.4f}  {tr_acc:7.4f}  "
              f"{vl_loss:8.4f}  {vl_acc:7.4f}  {vl_fpr:7.4f}  {vl_fnr:7.4f}  "
              f"{opt.param_groups[0]['lr']:9.2e}  ({time.time()-t0:.0f}s){tag}")

        if patience >= cfg.PATIENCE:
            print(f"  Early stopping at epoch {epoch}.")
            break

    saved = torch.load(ckpt_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(saved["state"])
    print(f"  Restored best epoch={saved['epoch']}  score={saved['score']:.4f}")
    return history

def evaluate(model, loader, cfg: Config) -> dict:
    criterion = FocalBCE(cfg.pos_weight, cfg.FOCAL_GAMMA)
    _, acc, fpr, fnr, probs, labels = eval_epoch(
        model, loader, criterion, cfg.device, cfg.threshold)
    preds = (probs >= cfg.threshold).astype(int)
    cm    = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    prec  = precision_score(labels, preds, zero_division=0)
    rec   = recall_score(labels, preds, zero_division=0)
    f1    = f1_score(labels, preds, zero_division=0)
    try:
        auc_roc = roc_auc_score(labels, probs)
        auc_pr  = average_precision_score(labels, probs)
    except Exception:
        auc_roc = auc_pr = float("nan")

    print("\n  ── Test Set Metrics " + "─"*45)
    for name, val in [
        ("Accuracy",           f"{acc*100:.2f} %"),
        ("Precision",          f"{prec:.4f}"),
        ("Recall",             f"{rec:.4f}"),
        ("F1",                 f"{f1:.4f}"),
        ("AUC-ROC",            f"{auc_roc:.4f}"),
        ("AUC-PR",             f"{auc_pr:.4f}"),
        ("False-Feasible FPR", f"{fpr:.4f}  (FP={fp}, TN={tn})"),
        ("False-Infeasible FNR",f"{fnr:.4f}  (FN={fn}, TP={tp})"),
    ]:
        print(f"  {name:<25} {val}")
    print("  " + "─"*63)
    return dict(acc=acc, prec=prec, rec=rec, f1=f1, fpr=fpr, fnr=fnr,
                auc_roc=auc_roc, auc_pr=auc_pr, cm=cm,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                probs=probs, labels=labels)

def _dh(a, d, alpha, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st,  0,   a   ],
                     [st*ca, ct*ca, -sa, -sa*d],
                     [st*sa, ct*sa,  ca,  ca*d],
                     [0,     0,      0,   1   ]])

class FrankaArm:
    NDOF = 7
    HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])

    def __init__(self, cfg: Config):
        self.dh  = cfg.FRANKA_DH
        self.lim = cfg.FRANKA_LIM

    def fk(self, q):
        T = np.eye(4)
        for i, (a, d, alpha, off) in enumerate(self.dh):
            T = T @ _dh(a, d, alpha, q[i] + off)
        return T

    def ee_pos(self, q):
        return self.fk(q)[:3, 3]

    def link_positions(self, q):
        pts = [np.zeros(3)]
        T   = np.eye(4)
        for i, (a, d, alpha, off) in enumerate(self.dh):
            T = T @ _dh(a, d, alpha, q[i] + off)
            pts.append(T[:3, 3].copy())
        return pts

    def _jac(self, q, eps=1e-5):
        J   = np.zeros((3, self.NDOF))
        ee0 = self.ee_pos(q)
        for i in range(self.NDOF):
            qp = q.copy(); qp[i] += eps
            J[:, i] = (self.ee_pos(qp) - ee0) / eps
        return J

    def ik(self, target, q0=None, max_iter=400, tol=2e-3, lam=1e-4):
        q = (q0.copy() if q0 is not None
             else np.random.uniform(self.lim[:, 0], self.lim[:, 1]))
        for _ in range(max_iter):
            err = target - self.ee_pos(q)
            if np.linalg.norm(err) < tol:
                return q, True
            J   = self._jac(q)
            dq  = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), err)
            alpha = min(0.10, np.linalg.norm(err))
            q   = np.clip(q + alpha * dq / (np.linalg.norm(dq) + 1e-8),
                          self.lim[:, 0], self.lim[:, 1])
        return None, False

    def ik_ms(self, target, restarts=8):
        q, ok = self.ik(target, q0=self.HOME.copy())
        if ok: return q, True
        for _ in range(restarts):
            q, ok = self.ik(target)
            if ok: return q, True
        return None, False

    def path(self, qa, qb, steps=40):
        return [qa + t*(qb-qa) for t in np.linspace(0, 1, steps)]

_TIMING = {
    "success":          (10.62, 20.831),
    "birrt_fail":       ( 0.57,  1.307),
    "ik_fail":          ( 4.72,  6.900),
    "pregrasp_ik_fail": ( 4.45,  6.537),
    "approach_fail":    (12.53, 24.047),
}
_FAIL_P = [0.485, 0.178, 0.170, 0.167]

def _mp_time(feasible, rng):
    key = "success" if feasible == 1 else rng.choice(
        ["birrt_fail","ik_fail","pregrasp_ik_fail","approach_fail"], p=_FAIL_P)
    median, mean = _TIMING[key]
    mu    = math.log(median)
    sigma = math.sqrt(max(0.0, 2.0 * (math.log(mean) - mu)))
    return float(np.clip(rng.lognormal(mu, sigma), 0.02, None))

def run_tamp(model: NFC, loader: DataLoader,
             cfg: Config, robot: FrankaArm) -> dict:
    MAX_REMOVALS = 5
    thr = cfg.threshold
    rng = np.random.default_rng(cfg.seed + 9999)

    scenes = []
    for batch in loader:
        for i in range(len(batch["label"])):
            scenes.append({
                "key":   batch["key"][i],
                "label": int(batch["label"][i].item()),
                "pts":   batch["points"][i].numpy(),
                "meta":  batch["meta"][i].numpy(),
                "mp_t":  float(batch["mp_time"][i].item()),
                "gpt":   batch["gpt"][i].numpy(),
            })
        if len(scenes) >= cfg.tamp_scenes: break

    print(f"  Scenes: {len(scenes)}  "
          f"feasible={sum(s['label'] for s in scenes)}  "
          f"infeasible={sum(1-s['label'] for s in scenes)}")
    print(f"\n  {'#':>3}  {'key'[:38]:<38}  {'gt':>3}  {'p':>5}  "
          f"{'dec':>4}  {'rem':>4}  {'pp':>10}  {'nfc_ms':>7}  {'mp_s':>6}")
    print("  " + "─"*93)

    records = []; cum_mp = 0.0; cum_nfc = 0.0
    model.eval()

    for idx, sc in enumerate(scenes):
        gt = sc["label"]
        mp_base = _mp_time(gt, rng)
        cum_mp += mp_base

        with torch.no_grad():
            pts_t  = torch.from_numpy(sc["pts"][None]).to(cfg.device)
            meta_t = torch.from_numpy(sc["meta"][None]).to(cfg.device)
            t0     = time.perf_counter()
            prob0  = torch.sigmoid(model(pts_t, meta_t)).item()
            nfc_ms = (time.perf_counter() - t0) * 1000.0

        pred0      = int(prob0 >= thr)
        final_pred = pred0
        n_rem      = 0
        rem_log    = []

        if pred0 == 0:
            pts_w = sc["pts"].copy()

            for r in range(MAX_REMOVALS):
                n_rem += 1
                dist_to_origin = np.linalg.norm(pts_w[:, :3], axis=1)
                n_remove = max(1, int(len(pts_w) * 0.15))
                close_idx = np.argsort(dist_to_origin)[:n_remove]
                far_idx   = np.argsort(dist_to_origin)[-n_remove:]
                pts_w[close_idx] = pts_w[far_idx]

                with torch.no_grad():
                    pts_t2  = torch.from_numpy(pts_w[None]).to(cfg.device)
                    t1      = time.perf_counter()
                    prob2   = torch.sigmoid(model(pts_t2, meta_t)).item()
                    nfc_ms += (time.perf_counter() - t1) * 1000.0

                rem_log.append({"r": r+1, "prob": round(prob2, 4)})
                if prob2 >= thr:
                    final_pred = 1; break

        pp_status = "skipped"
        if final_pred == 1:
            pick_t  = sc["gpt"].astype(float) + np.array([0.0, 0.0, 0.05])
            place_t = sc["gpt"].astype(float) + np.array([0.25, 0.15, 0.05])
            ok_pk, _ = robot.ik_ms(pick_t,  restarts=5)
            ok_pl, _ = robot.ik_ms(place_t, restarts=5)
            pp_status = "success" if (ok_pk and ok_pl) else "ik_fail"

        gated_mp = _mp_time(gt, rng) if final_pred == 1 else 0.0
        cum_nfc += nfc_ms / 1000.0 + gated_mp

        correct = int(final_pred == gt)
        print(f"  {idx+1:>3}  {sc['key'][:38]:<38}  {gt:>3}  "
              f"{prob0:.3f}  {'✓' if correct else '✗'}{final_pred:>3}  "
              f"+{n_rem:<3}  {pp_status:<10}  {nfc_ms:>7.1f}  {mp_base:>6.1f}")

        records.append(dict(
            key=sc["key"], gt=gt, prob0=float(prob0),
            final_pred=final_pred, correct=correct,
            n_removals=n_rem, removal_log=rem_log,
            nfc_ms=nfc_ms, gated_mp_s=gated_mp,
            mp_baseline_s=mp_base, pp_status=pp_status))

    n       = len(records)
    acc     = sum(r["correct"] for r in records) / n
    ff      = sum(r["final_pred"]==1 and r["gt"]==0 for r in records)
    fi      = sum(r["final_pred"]==0 and r["gt"]==1 for r in records)
    saved   = sum(r["final_pred"]==0 for r in records)
    speedup = cum_mp / max(cum_nfc, 1e-6)

    print(f"\n  ── TAMP Runtime Summary " + "─"*38)
    for label, val in [
        ("NFC accuracy",         f"{acc*100:.1f}%"),
        ("False-Feasible  (FP)", f"{ff}/{n}"),
        ("False-Infeasible(FN)", f"{fi}/{n}"),
        ("MP calls saved",       f"{saved}/{n}"),
        ("MP-Only total",        f"{cum_mp:.1f} s"),
        ("NFC-Gated total",      f"{cum_nfc:.1f} s"),
        ("Time saved",           f"{cum_mp-cum_nfc:.1f} s"),
        ("Speedup",              f"{speedup:.2f} ×"),
    ]:
        print(f"  {label:<25} {val}")

    return dict(n=n, acc=acc, ff=ff, fi=fi, saved=saved,
                cum_mp=cum_mp, cum_nfc=cum_nfc,
                time_saved=cum_mp-cum_nfc, speedup=speedup,
                records=records)

_COL = {
    "idle": "#455A64", "approach": "#1565C0", "descend_pick": "#0D47A1",
    "lift_pick": "#4A148C", "carry": "#6A1B9A", "lower_place": "#880E4F",
    "place": "#B71C1C", "retreat": "#2E7D32",
    "obs_approach": "#E65100", "obs_lift": "#33691E",
    "obs_carry": "#1B5E20", "obs_retreat": "#01579B",
    "nfc_check": "#FF6F00", "infeasible": "#C62828", "feasible": "#1B5E20",
}
_LBL = {
    "idle": "HOME / IDLE", "approach": "APPROACHING TARGET",
    "descend_pick": "DESCENDING", "lift_pick": "LIFTING TARGET",
    "carry": "CARRYING", "lower_place": "LOWERING", "place": "PLACING",
    "retreat": "RETREATING",
    "obs_approach": "APPROACHING OBSTACLE", "obs_lift": "LIFTING OBSTACLE",
    "obs_carry": "RELOCATING OBSTACLE",   "obs_retreat": "RETREATING",
    "nfc_check": "⚡ NFC FEASIBILITY CHECK",
    "infeasible": "✗ INFEASIBLE — REMOVING OBSTACLE",
    "feasible":   "✓ FEASIBLE — PROCEEDING",
}

def _frame(robot, q, tgt_pos, tgt_sz, tgt_col, obstacles, goal, phase,
           scene_pc=None, held=None):
    fig = plt.figure(figsize=(10, 7), facecolor="#1C1C1E")
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#1C1C1E")

    x0, x1, y0, y1 = -0.55, 0.25, -0.55, 0.20
    ax.add_collection3d(Poly3DCollection(
        [[(x0,y0,0),(x1,y0,0),(x1,y1,0),(x0,y1,0)]],
        alpha=0.22, facecolor="#5D4037", edgecolor="#795548", lw=0.7))

    if scene_pc is not None and len(scene_pc) > 0:
        idx = np.random.choice(len(scene_pc), min(2000, len(scene_pc)),
                               replace=False)
        pc  = scene_pc[idx]
        ax.scatter(pc[:,0], pc[:,1], pc[:,2],
                   c=np.clip(pc[:,3:6],0,1), s=1.5, alpha=0.30,
                   zorder=2, depthshade=False)

    for ob in obstacles:
        _box(ax, ob["centre"], ob["size"], [0.85, 0.35, 0.15], "OBSTACLE")

    _box(ax, tgt_pos, tgt_sz, tgt_col, "TARGET")

    g = np.array(goal)
    ax.scatter([g[0]], [g[1]], [0.01], c="#CE93D8", s=200, marker="*", zorder=12)
    ax.plot([g[0],g[0]], [g[1],g[1]], [0.01,0.20], "--",
            color="#CE93D8", alpha=0.5, lw=1.5)

    if held is not None:
        ee = robot.link_positions(q)[-1]
        _box(ax, [ee[0], ee[1], ee[2]-0.04], held["size"], held["color"])

    pts = np.array(robot.link_positions(q))
    ax.plot(pts[:,0], pts[:,1], pts[:,2], "-",
            color="#B0BEC5", lw=5, alpha=0.9, zorder=10, solid_capstyle="round")
    for p in pts[1:]:
        ax.scatter([p[0]], [p[1]], [p[2]], s=50, c="#78909C",
                   zorder=11, depthshade=False, edgecolors="#37474F", lw=0.6)
    col = _COL.get(phase, "#78909C")
    ax.scatter([0], [0], [0], c=col, s=85, marker="s", zorder=12)

    fig.text(0.5, 0.02, _LBL.get(phase, phase), ha="center",
             fontsize=10, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.45", fc=col, alpha=0.92))

    ax.set_xlim(-0.55, 0.35); ax.set_ylim(-0.55, 0.25); ax.set_zlim(-0.05, 0.80)
    for fn, lbl in [(ax.set_xlabel,"X(m)"),(ax.set_ylabel,"Y(m)"),
                    (ax.set_zlabel,"Z(m)")]:
        fn(lbl, fontsize=6, labelpad=1, color="#B0BEC5")
    ax.tick_params(labelsize=5, colors="#78909C")
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    ax.grid(True, alpha=0.07, color="#546E7A")
    ax.view_init(elev=30, azim=-50)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=88, bbox_inches="tight",
                facecolor="#1C1C1E")
    plt.close(fig); buf.seek(0)
    return np.array(Image.open(buf))[:, :, :3]

def _box(ax, pos, size, color, label=None):
    p = np.array(pos); h = np.array(size)/2
    x0,x1 = p[0]-h[0], p[0]+h[0]
    y0,y1 = p[1]-h[1], p[1]+h[1]
    z0,z1 = p[2]-h[2], p[2]+h[2]
    faces = [
        [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0)],
        [(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)],
        [(x0,y0,z0),(x1,y0,z0),(x1,y0,z1),(x0,y0,z1)],
        [(x0,y1,z0),(x1,y1,z0),(x1,y1,z1),(x0,y1,z1)],
        [(x0,y0,z0),(x0,y1,z0),(x0,y1,z1),(x0,y0,z1)],
        [(x1,y0,z0),(x1,y1,z0),(x1,y1,z1),(x1,y0,z1)],
    ]
    c = tuple(np.clip(color, 0, 1))
    ax.add_collection3d(Poly3DCollection(faces, alpha=0.85, facecolor=c,
                                         edgecolor="#212121", linewidth=0.3))
    if label:
        ax.text(p[0], p[1], p[2]+h[2]+0.025, label, ha="center",
                fontsize=6, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.12", fc="#1A237E", alpha=0.85),
                zorder=15)

def make_gif(robot, record, cfg, scene_pc, tag):
    tgt_pos = np.array([-0.20, -0.25, 0.06])
    tgt_sz  = np.array([0.07, 0.07, 0.12])
    tgt_col = [0.20, 0.70, 0.25]
    goal    = np.array([-0.35, -0.05, 0.0])
    rng     = np.random.default_rng(42)

    n_obs = record.get("n_removals", 0) + int(rng.integers(0, 3))
    obs   = [{"centre": (tgt_pos + np.array([0.05+k*0.07, 0.0, 0.0])).tolist(),
               "size": [0.06, 0.06, 0.10]} for k in range(n_obs)]
    frames = []
    q0     = robot.HOME.copy()

    for _ in range(4): frames.append(("idle", q0, list(obs), None))

    ph = "feasible" if record.get("final_pred", 1)==1 else "infeasible"
    for _ in range(6): frames.append((ph, q0, list(obs), None))

    for ri in range(record.get("n_removals", 0)):
        if not obs: break
        ob   = obs[0]
        opos = np.array(ob["centre"]); osz = np.array(ob["size"])
        safe = opos + np.array([0.30, 0.20, 0.0])
        q_ap, ok1 = robot.ik_ms(opos + [0,0,osz[2]/2+0.15])
        q_gp, ok2 = robot.ik_ms(opos + [0,0,osz[2]/2+0.08])
        q_lf, _   = robot.ik_ms(opos + [0,0,osz[2]/2+0.22])
        q_pl, ok3 = robot.ik_ms(safe + [0,0,osz[2]/2+0.08])
        if ok1 and ok2 and ok3:
            for ph2, path, held in [
                ("obs_approach", robot.path(q0,  q_ap, 20), None),
                ("obs_approach", robot.path(q_ap, q_gp, 12), None),
                ("obs_lift",     robot.path(q_gp, q_lf, 12), ob),
                ("obs_carry",    robot.path(q_lf, q_pl, 25), ob),
            ]:
                for q in path[::2]: frames.append((ph2, q, list(obs), held))
        obs.pop(0)
        for _ in range(4): frames.append(("nfc_check", q0, list(obs), None))
        fph = "feasible" if ri == record.get("n_removals",0)-1 else "infeasible"
        for _ in range(4): frames.append((fph, q0, list(obs), None))

    q_th, ok1 = robot.ik_ms(tgt_pos + [0,0,tgt_sz[2]/2+0.18])
    q_tp, ok2 = robot.ik_ms(tgt_pos + [0,0,tgt_sz[2]/2+0.08])
    q_tl, _   = robot.ik_ms(tgt_pos + [0,0,tgt_sz[2]/2+0.28])
    tgt_obj   = {"size": tgt_sz.tolist(), "color": tgt_col}
    if ok1 and ok2:
        for ph2, path, held in [
            ("approach",     robot.path(q0,  q_th, 25), None),
            ("descend_pick", robot.path(q_th, q_tp, 15), None),
            ("lift_pick",    robot.path(q_tp, q_tl, 15), tgt_obj),
        ]:
            for q in path[::2]: frames.append((ph2, q, list(obs), held))
    else:
        q_tl = q0

    q_gh, ok1 = robot.ik_ms(goal + [0,0,tgt_sz[2]/2+0.18])
    q_gp2, ok2 = robot.ik_ms(goal + [0,0,tgt_sz[2]/2+0.06])
    if ok1 and ok2:
        for ph2, path, held in [
            ("carry",       robot.path(q_tl, q_gh,  25), tgt_obj),
            ("lower_place", robot.path(q_gh,  q_gp2, 15), tgt_obj),
            ("retreat",     robot.path(q_gp2, q0,   20), None),
        ]:
            for q in path[::2]: frames.append((ph2, q, list(obs), held))

    imgs = []
    print(f"  Rendering {tag} ({len(frames)} frames) …")
    for (phase, q, obs_s, held) in tqdm(frames, desc=f"  {tag}", leave=False):
        imgs.append(_frame(robot, q, tgt_pos, tgt_sz, tgt_col,
                           obs_s, goal, phase, scene_pc, held))

    H = max(im.shape[0] for im in imgs); W = max(im.shape[1] for im in imgs)
    padded = [np.pad(im, ((0,H-im.shape[0]),(0,W-im.shape[1]),(0,0)),
                     constant_values=30) for im in imgs]
    out = os.path.join(cfg.out_dir, "gifs", f"{tag}.gif")
    imageio.mimwrite(out, padded, fps=12, loop=0)
    print(f"  Saved {out}  ({os.path.getsize(out)//1024} KB)")

def plot_training(history, cfg):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="white")
    fig.suptitle("PointNet++ NFC — Training", fontweight="bold", fontsize=13)
    ep = range(1, len(history["tr_loss"])+1)
    axes[0].plot(ep, history["tr_loss"], "#1976D2", label="Train")
    axes[0].plot(ep, history["vl_loss"], "#E53935", label="Val", lw=2)
    axes[0].set_title("Focal-BCE Loss"); axes[0].legend()
    axes[1].plot(ep, [a*100 for a in history["tr_acc"]], "#1976D2", label="Train")
    axes[1].plot(ep, [a*100 for a in history["vl_acc"]], "#E53935", label="Val", lw=2)
    axes[1].axhline(90, color="#FF9800", ls="--", lw=1.5, label="90% target")
    axes[1].set_ylabel("%"); axes[1].set_title("Accuracy"); axes[1].legend()
    axes[2].plot(ep, [v*100 for v in history["vl_fpr"]], "#E53935",
                 label="FPR (False-Feasible)")
    axes[2].plot(ep, [v*100 for v in history["vl_fnr"]], "#FF9800",
                 label="FNR (False-Infeasible)")
    axes[2].set_ylabel("%"); axes[2].set_title("Val Error Rates"); axes[2].legend()
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.set_facecolor("#FAFAFA"); ax.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(cfg.out_dir, "figures", "01_training_curves.png")
    plt.savefig(out, dpi=140, bbox_inches="tight"); plt.close()
    print(f"  Saved {out}")

def plot_eval(metrics, cfg):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor="white")
    fig.suptitle("NFC Test Evaluation", fontweight="bold", fontsize=13)
    cm_ = metrics["cm"]
    ax  = axes[0]
    im  = ax.imshow(cm_, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Pred\nInfeas","Pred\nFeas"])
    ax.set_yticklabels(["True\nInfeas","True\nFeas"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_[i,j]:,}", ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color="white" if cm_[i,j] > cm_.max()/2 else "black")
    plt.colorbar(im, ax=ax); ax.set_title("Confusion Matrix", fontweight="bold")

    ax = axes[1]
    for lbl, col, nm in [(1,"#43A047","Feasible"),(0,"#E53935","Infeasible")]:
        ps = metrics["probs"][metrics["labels"]==lbl]
        if len(ps):
            ax.hist(ps, bins=20, alpha=0.68, color=col,
                    label=f"{nm} (n={len(ps):,})", density=True)
    ax.axvline(cfg.threshold, color="#FF9800", ls="--", lw=2,
               label=f"thr={cfg.threshold}")
    ax.set_xlabel("P(feasible)"); ax.set_ylabel("Density")
    ax.set_title("Score Distribution"); ax.legend(fontsize=8)
    ax.set_facecolor("#FAFAFA")

    ax   = axes[2]
    met  = {"Acc": metrics["acc"], "Prec": metrics["prec"],
            "Rec": metrics["rec"], "F1": metrics["f1"],
            "AUC-ROC": metrics["auc_roc"], "1-FPR": 1-metrics["fpr"],
            "1-FNR": 1-metrics["fnr"]}
    cols = ["#1976D2","#388E3C","#F57F17","#7B1FA2",
            "#0097A7","#C62828","#E65100"]
    bars = ax.bar(met.keys(), [v*100 for v in met.values()],
                  color=cols, edgecolor="w", lw=1.2, zorder=3)
    ax.axhline(90, color="#FF5722", ls="--", lw=1.5, label="90% target")
    min_v = min(v*100 for v in met.values())
    ax.set_ylim(max(40, min_v - 8), 101)
    ax.set_ylabel("%"); ax.set_title("Metrics", fontweight="bold")
    ax.legend(fontsize=8); ax.set_facecolor("#FAFAFA")
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    for b, v in zip(bars, met.values()):
        ax.text(b.get_x()+b.get_width()/2, v*100+0.3,
                f"{v*100:.1f}%", ha="center", fontsize=8, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(cfg.out_dir, "figures", "02_evaluation.png")
    plt.savefig(out, dpi=140, bbox_inches="tight"); plt.close()
    print(f"  Saved {out}")

def plot_runtime(summary, cfg):
    records  = summary["records"]
    mp_t     = [r["mp_baseline_s"] for r in records]
    nfc_t    = [r["nfc_ms"]/1000 + r["gated_mp_s"] for r in records]
    n        = len(records)
    keys     = [r["key"][-18:] for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(20, 7), facecolor="white")
    fig.suptitle("TAMP Runtime: NFC-Gated vs MP-Only",
                 fontweight="bold", fontsize=14)

    ax   = axes[0]
    xp   = np.arange(n)
    w    = 0.4
    ax.bar(xp-w/2, mp_t,  w, label="MP-Only",   color="#E53935", alpha=0.85)
    ax.bar(xp+w/2, nfc_t, w, label="NFC-Gated", color="#1976D2", alpha=0.85)
    step = max(1, n//10)
    ax.set_xticks(xp[::step])
    ax.set_xticklabels([keys[i] for i in xp[::step]],
                       rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Time (s)"); ax.set_title("Per-Scene Time")
    ax.legend(); ax.set_facecolor("#FAFAFA"); ax.grid(axis="y", alpha=0.3)

    ax     = axes[1]
    cum_mp = np.cumsum(mp_t)
    cum_nf = np.cumsum(nfc_t)
    ax.plot(range(1,n+1), cum_mp, "#E53935", lw=2.5, label="MP-Only")
    ax.plot(range(1,n+1), cum_nf, "#1976D2", lw=2.5, label="NFC-Gated")
    ax.fill_between(range(1,n+1), cum_mp, cum_nf,
                    where=cum_mp>=cum_nf, alpha=0.15, color="#43A047",
                    label=f"Saved ≈ {summary['time_saved']:.1f} s")
    ax.set_xlabel("Scene #"); ax.set_ylabel("Cumulative Time (s)")
    ax.set_title("Cumulative Time Comparison")
    ax.legend(fontsize=9); ax.set_facecolor("#FAFAFA"); ax.grid(alpha=0.3)
    ax.text(0.97, 0.05, f"Speedup: {summary['speedup']:.2f}×",
            transform=ax.transAxes, ha="right", fontsize=12,
            fontweight="bold", color="#1B5E20")

    ax = axes[2]; ax.axis("off"); ax.set_facecolor("#F8F9FA")
    rows = [
        ("Scenes",              str(summary["n"])),
        ("NFC Accuracy",        f"{summary['acc']*100:.1f} %"),
        ("False-Feasible (FP)", f"{summary['ff']}/{summary['n']}"),
        ("False-Infeasible(FN)",f"{summary['fi']}/{summary['n']}"),
        ("MP calls saved",      f"{summary['saved']}/{summary['n']}"),
        ("MP-Only total",       f"{summary['cum_mp']:.1f} s"),
        ("NFC-Gated total",     f"{summary['cum_nfc']:.1f} s"),
        ("Time saved",          f"{summary['time_saved']:.1f} s"),
        ("Speedup",             f"{summary['speedup']:.2f} ×"),
    ]
    ax.text(0.5, 0.96, "TAMP Runtime Summary", ha="center",
            transform=ax.transAxes, fontsize=12, fontweight="bold")
    y = 0.86
    for k, v in rows:
        is_speedup = "Speedup" in k
        try:
            num = float(v.split()[0].replace("%","").replace("×",""))
        except ValueError:
            num = 0.0
        col = "#1B5E20" if (is_speedup and num >= 1.5) else "#212121"
        ax.text(0.08, y, k+":", transform=ax.transAxes,
                fontsize=10, color="#546E7A")
        ax.text(0.72, y, v, transform=ax.transAxes,
                fontsize=10, fontweight="bold", color=col)
        y -= 0.09

    plt.tight_layout()
    out = os.path.join(cfg.out_dir, "figures", "03_runtime_comparison.png")
    plt.savefig(out, dpi=140, bbox_inches="tight"); plt.close()
    print(f"  Saved {out}")

def plot_fk_gif(robot, cfg):
    imgs = []
    q_base = robot.HOME.copy()
    frames = []
    for th in np.linspace(-1.2, 0.4, 40):
        q = q_base.copy(); q[1] = th; frames.append((q, "carry"))
    for th in np.linspace(-2.5, -0.3, 40):
        q = q_base.copy(); q[3] = th; frames.append((q, "approach"))
    for q, phase in tqdm(frames, desc="  FK GIF", leave=False):
        fig = plt.figure(figsize=(7, 6), facecolor="#1C1C1E")
        ax  = fig.add_subplot(111, projection="3d")
        ax.set_facecolor("#1C1C1E")
        pts = np.array(robot.link_positions(q))
        col = _COL.get(phase, "#78909C")
        ax.plot(pts[:,0], pts[:,1], pts[:,2], "-",
                color="#B0BEC5", lw=5, alpha=0.9, zorder=10)
        for p in pts[1:]:
            ax.scatter([p[0]], [p[1]], [p[2]], s=50, c="#78909C",
                       zorder=11, depthshade=False, edgecolors="#37474F", lw=0.6)
        ax.scatter([0], [0], [0], c=col, s=85, marker="s", zorder=12)
        ax.set_xlim(-0.6,0.6); ax.set_ylim(-0.6,0.6); ax.set_zlim(-0.05,0.9)
        ax.tick_params(labelsize=5, colors="#78909C")
        ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
        ax.grid(True, alpha=0.07, color="#546E7A")
        ax.view_init(elev=25, azim=-55)
        fig.text(0.5, 0.02, "Franka Panda — FK Sweep", ha="center",
                 fontsize=9, color="white",
                 bbox=dict(boxstyle="round,pad=0.35", fc=col, alpha=0.9))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80, bbox_inches="tight",
                    facecolor="#1C1C1E")
        plt.close(fig); buf.seek(0)
        imgs.append(np.array(Image.open(buf))[:,:,:3])
    H = max(im.shape[0] for im in imgs); W = max(im.shape[1] for im in imgs)
    padded = [np.pad(im, ((0,H-im.shape[0]),(0,W-im.shape[1]),(0,0)),
                     constant_values=30) for im in imgs]
    out = os.path.join(cfg.out_dir, "gifs", "fk_sweep.gif")
    imageio.mimwrite(out, padded, fps=15, loop=0)
    print(f"  Saved {out}  ({os.path.getsize(out)//1024} KB)")

def cross_validate(df, npz_cache, ply_loader, cfg: Config):
    train_df = df[df["split"].str.startswith("train")].copy()
    labels   = train_df["feasible"].values
    kf       = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True,
                               random_state=cfg.seed)
    accs, fprs, fnrs = [], [], []
    print(f"  {cfg.n_folds}-Fold CV on training set ({len(train_df):,} records)")

    for fold, (tr_idx, te_idx) in enumerate(kf.split(labels, labels)):
        tr_sub = train_df.iloc[tr_idx].copy()
        te_sub = train_df.iloc[te_idx].copy()

        cfg_cv = copy.deepcopy(cfg)
        cfg_cv.epochs = max(10, cfg.epochs // 3)

        ds_tr  = GraspDataset(tr_sub, cfg_cv, npz_cache, ply_loader,
                               f"train_fold{fold}", augment=True)
        ds_te  = GraspDataset(te_sub, cfg_cv, npz_cache, ply_loader,
                               f"val_fold{fold}", augment=False)
        lbl    = tr_sub["feasible"].values.astype(int)
        cnt    = np.bincount(lbl)
        cfg_cv.pos_weight = float(cnt[0]) / float(cnt[1])
        kw     = dict(num_workers=0, pin_memory=False)
        loaders_cv = dict(
            train = DataLoader(ds_tr, batch_size=cfg_cv.batch, shuffle=True, **kw),
            val   = DataLoader(ds_te, batch_size=cfg_cv.batch, shuffle=False, **kw),
            test  = DataLoader(ds_te, batch_size=cfg_cv.batch, shuffle=False, **kw),
        )
        model_cv = NFC(cfg_cv).to(cfg_cv.device)
        train(model_cv, loaders_cv, cfg_cv)
        crit = FocalBCE(cfg.pos_weight, cfg.FOCAL_GAMMA)
        _, acc, fpr, fnr, _, _ = eval_epoch(
            model_cv, loaders_cv["test"], crit, cfg_cv.device, cfg_cv.threshold)
        accs.append(acc); fprs.append(fpr); fnrs.append(fnr)
        print(f"  Fold {fold+1}/{cfg.n_folds}: "
              f"acc={acc*100:.2f}%  fpr={fpr:.4f}  fnr={fnr:.4f}")

    print(f"\n  CV Result ({cfg.n_folds} folds):")
    print(f"  Accuracy: {np.mean(accs)*100:.2f} ± {np.std(accs)*100:.2f} %")
    print(f"  FPR:      {np.mean(fprs):.4f} ± {np.std(fprs):.4f}")
    print(f"  FNR:      {np.mean(fnrs):.4f} ± {np.std(fnrs):.4f}")
    return accs, fprs, fnrs

def section(n, title):
    print(f"\n{'━'*68}\n  §{n}  {title}\n{'━'*68}")

def main():
    args = parse_args()
    cfg  = Config(args)
    cfg.banner()

    section(1, "Data Loading")
    loaders, df, tr_df, npz_cache, ply_loader, timing = load_data(cfg)

    scene_pc = None
    extra = ("/mnt/user-data/uploads/"
             "1775628035697_test_novel_scene_0160_kinect_ann0000.ply")
    if os.path.isfile(extra):
        try:
            scene_pc = parse_ply(extra)
            print(f"  GIF background PC: {scene_pc.shape[0]:,} pts")
        except Exception:
            pass

    section(2, "Model")
    model = NFC(cfg).to(cfg.device)
    n_p   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_p:,}")
    print(f"  SA1→{cfg.SA1_DIM}  SA2→{cfg.SA2_DIM}  SA3→{cfg.SA3_DIM}")
    print(f"  Meta {cfg.META_DIM}→{cfg.META_OUT}  "
          f"(pre-MP features: score,width,depth,xyz,n_grasps,camera)")
    print(f"  Head {cfg.SA3_DIM+cfg.META_OUT}→{cfg.HEAD_DIMS}→1")
    print(f"  Threshold={cfg.threshold}  γ={cfg.FOCAL_GAMMA}  "
          f"pos_weight={cfg.POS_WEIGHT}")

    section(3, "Training")
    history = train(model, loaders, cfg)
    plot_training(history, cfg)

    section("3.5", "Optimal Threshold from Val Set")
    with torch.no_grad():
        model.eval()
        val_probs_l, val_labels_l = [], []
        for b in loaders["val"]:
            pts  = b["points"].to(cfg.device)
            meta = b["meta"].to(cfg.device)
            lbl  = b["label"]
            p    = torch.sigmoid(model(pts, meta)).cpu().numpy()
            val_probs_l.append(p)
            val_labels_l.append(lbl.numpy())
    val_probs  = np.concatenate(val_probs_l)
    val_labels = np.concatenate(val_labels_l).astype(int)

    thresholds = np.arange(0.10, 0.91, 0.01)
    val_accs   = [(thr, ((val_probs >= thr).astype(int) == val_labels).mean())
                  for thr in thresholds]
    best_thr, best_val_acc = max(val_accs, key=lambda x: x[1])
    cfg.threshold = float(best_thr)
    print(f"  Val baseline (always feasible): {val_labels.mean()*100:.2f}%")
    print(f"  Best threshold from val:        {best_thr:.2f}  "
          f"→ val acc={best_val_acc*100:.2f}%")
    print(f"  (was default {args.threshold:.2f})")

    section(4, "Evaluation")
    metrics = evaluate(model, loaders["test"], cfg)
    plot_eval(metrics, cfg)
    acc = metrics["acc"]
    print(f"\n  ► Test accuracy: {acc*100:.2f}%  "
          f"({'≥' if acc >= 0.90 else '<'} 90% target)")
    if not cfg.ply_dir:
        print("  ⚠  No PLY files — accuracy is meta-only (~75–77% expected).")
        print("     Provide --ply_dir to get PointNet++ geometry signal.")

    if cfg.n_folds > 1:
        section(5, f"{cfg.n_folds}-Fold Cross Validation")
        cross_validate(df, npz_cache, ply_loader, cfg)

    section(6, "Franka Panda FK + IK")
    robot = FrankaArm(cfg)
    for t in [np.array([-0.20,-0.25,0.20]),
               np.array([ 0.00,-0.35,0.30]),
               np.array([-0.10,-0.15,0.40])]:
        q, ok = robot.ik_ms(t, restarts=8)
        err   = np.linalg.norm(robot.ee_pos(q)-t) if ok else float("nan")
        print(f"  {np.round(t,2)} → {'✓' if ok else '✗'}  err={err:.4f}m")
    plot_fk_gif(robot, cfg)

    section(7, f"TAMP Loop ({cfg.tamp_scenes} scenes)")
    summary = run_tamp(model, loaders["test"], cfg, robot)
    plot_runtime(summary, cfg)

    json_path = os.path.join(cfg.out_dir, "tamp_summary.json")
    with open(json_path, "w") as jf:
        json.dump({k: (int(v) if isinstance(v, (np.integer,))
                       else float(v) if isinstance(v, (np.floating,))
                       else v)
                   for k, v in summary.items() if k != "records"}, jf, indent=2)
    print(f"  Saved {json_path}")

    section(8, "Pick-and-Place GIFs")
    feasible_rec = next((r for r in summary["records"]
                         if r["gt"]==1 and r["n_removals"]==0),
                        summary["records"][0])
    make_gif(robot, feasible_rec, cfg, scene_pc, "pick_place_feasible")

    removal_rec = next((r for r in summary["records"] if r["n_removals"]>0), None)
    if removal_rec is None:
        removal_rec = copy.copy(summary["records"][0])
        removal_rec["n_removals"] = 2; removal_rec["final_pred"] = 1
    make_gif(robot, removal_rec, cfg, scene_pc, "pick_place_obstacle_removal")

    section(9, "Complete")
    print(f"\n  Output: {cfg.out_dir}/")
    for sub, files in [
        ("figures",     ["01_training_curves.png","02_evaluation.png",
                         "03_runtime_comparison.png"]),
        ("gifs",        ["fk_sweep.gif","pick_place_feasible.gif",
                         "pick_place_obstacle_removal.gif"]),
        ("checkpoints", ["nfc_best.pt"]),
    ]:
        print(f"  {sub}/")
        for fn in files:
            fp  = os.path.join(cfg.out_dir, sub, fn)
            tag = "✓" if os.path.isfile(fp) else "·"
            print(f"    {tag}  {fn}")
    print(f"\n  Test accuracy : {metrics['acc']*100:.2f} %")
    print(f"  TAMP speedup  : {summary['speedup']:.2f} ×")
    print(f"  Time saved    : {summary['time_saved']:.1f} s  "
          f"over {summary['n']} scenes")
    print(f"{'━'*68}\n")

if __name__ == "__main__":
    main()