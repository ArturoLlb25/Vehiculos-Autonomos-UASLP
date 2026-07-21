"""
dataset_finetune.py
====================
Dataset de PyTorch puro (sin NVIDIA DALI ni my_interp) que reproduce, a partir
de las anotaciones de scripts/annotate_lanes.py, exactamente lo que
utils.common.get_train_loader() + data/dali_data.py::TrainCollect generarian
para entrenar UFLD v2 (labels_row, labels_col, labels_row_float,
labels_col_float), pero calculado en CPU con numpy/OpenCV.

Solo se anotan 2 lineas (izquierda=carril 1, derecha=carril 2, siguiendo la
convencion CULane de 4 carriles: 0=extrema-izq, 1=ego-izq, 2=ego-der,
3=extrema-der). Los carriles 0 y 3 quedan siempre "ausentes" (-1), que es
correcto: nuestra pista no tiene esas lineas.
"""
import json
import os

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

LANE_INDEX = {"left": 1, "right": 2}


def load_dataset_entries(annotations_path):
    with open(annotations_path, "r") as f:
        data = json.load(f)
    usable = [fn for fn, e in data.items() if not e.get("skipped")
              and (len(e["lanes"].get("left", [])) >= 2 or len(e["lanes"].get("right", [])) >= 2)]
    return data, sorted(usable)


def split_train_val(filenames, val_fraction=0.15, seed=0):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(filenames))
    rng.shuffle(idx)
    n_val = max(1, int(len(filenames) * val_fraction))
    val_idx = set(idx[:n_val].tolist())
    train = [f for i, f in enumerate(filenames) if i not in val_idx]
    val = [f for i, f in enumerate(filenames) if i in val_idx]
    return train, val


def _interp_axis(points, anchors_abs, mode):
    """points: lista de [x,y] (>=2). mode='row' -> anchors_abs son Y absolutos,
    interpola X. mode='col' -> anchors_abs son X absolutos, interpola Y.
    Devuelve un array float, con np.nan donde el anchor cae fuera del rango
    cubierto por los puntos anotados (equivalente a "carril no visible ahi")."""
    pts = np.asarray(points, dtype=np.float64)
    a = 1 if mode == "row" else 0
    b = 0 if mode == "row" else 1
    order = np.argsort(pts[:, a])
    coord_a, coord_b = pts[order, a], pts[order, b]
    coord_a, uniq_idx = np.unique(coord_a, return_index=True)
    coord_b = coord_b[uniq_idx]
    if len(coord_a) < 2:
        return np.full(len(anchors_abs), np.nan)
    return np.interp(anchors_abs, coord_a, coord_b, left=np.nan, right=np.nan)


def random_affine_matrix(w, h, rng, max_rotation_deg=5, scale_range=(0.9, 1.1), max_translate_frac=0.03):
    cx, cy = w / 2.0, h / 2.0
    scale = rng.uniform(*scale_range)
    angle = rng.uniform(-max_rotation_deg, max_rotation_deg)
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[0, 2] += rng.uniform(-max_translate_frac, max_translate_frac) * w
    M[1, 2] += rng.uniform(-max_translate_frac, max_translate_frac) * h
    return M


def apply_affine_points(points, M):
    if len(points) == 0:
        return points
    pts = np.asarray(points, dtype=np.float64)
    ones = np.ones((pts.shape[0], 1))
    pts_h = np.hstack([pts, ones])
    return (pts_h @ M.T).tolist()


class LaneFinetuneDataset(torch.utils.data.Dataset):
    def __init__(self, images_dir, annotations, filenames, cfg, augment=True, seed=0):
        self.images_dir = images_dir
        self.annotations = annotations
        self.filenames = filenames
        self.cfg = cfg
        self.augment = augment
        self.rng = np.random.RandomState(seed)
        self.img_transforms = transforms.Compose([
            transforms.Resize((int(cfg.train_height / cfg.crop_ratio), cfg.train_width)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.crop_size = cfg.train_height

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fn = self.filenames[idx]
        entry = self.annotations[fn]
        img_bgr = cv2.imread(os.path.join(self.images_dir, fn))
        h, w = img_bgr.shape[:2]

        lanes_px = {0: [], 1: [], 2: [], 3: []}
        lanes_px[LANE_INDEX["left"]] = list(entry["lanes"].get("left", []))
        lanes_px[LANE_INDEX["right"]] = list(entry["lanes"].get("right", []))

        if self.augment:
            M = random_affine_matrix(w, h, self.rng)
            img_bgr = cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            lanes_px = {k: apply_affine_points(v, M) for k, v in lanes_px.items()}

        num_row, num_col, num_lanes = self.cfg.num_row, self.cfg.num_col, self.cfg.num_lanes
        row_anchor_abs = np.asarray(self.cfg.row_anchor) * h
        col_anchor_abs = np.asarray(self.cfg.col_anchor) * w

        labels_row = np.full((num_row, num_lanes), -1, dtype=np.int64)
        labels_col = np.full((num_col, num_lanes), -1, dtype=np.int64)
        labels_row_float = np.full((num_row, num_lanes), -1.0, dtype=np.float32)
        labels_col_float = np.full((num_col, num_lanes), -1.0, dtype=np.float32)

        for lane_idx, pts in lanes_px.items():
            if len(pts) < 2:
                continue

            xs = _interp_axis(pts, row_anchor_abs, mode="row")
            valid = ~np.isnan(xs) & (xs >= 0) & (xs <= w)
            frac = np.where(valid, xs / w, -1.0)
            labels_row_float[valid, lane_idx] = frac[valid]
            bins = np.round(frac * (self.cfg.num_cell_row - 1))
            bins_valid = valid & (bins >= 0) & (bins <= self.cfg.num_cell_row - 1)
            labels_row[bins_valid, lane_idx] = bins[bins_valid].astype(np.int64)

            ys = _interp_axis(pts, col_anchor_abs, mode="col")
            validc = ~np.isnan(ys) & (ys >= 0) & (ys <= h)
            fracc = np.where(validc, ys / h, -1.0)
            labels_col_float[validc, lane_idx] = fracc[validc]
            binsc = np.round(fracc * (self.cfg.num_cell_col - 1))
            binsc_valid = validc & (binsc >= 0) & (binsc <= self.cfg.num_cell_col - 1)
            labels_col[binsc_valid, lane_idx] = binsc[binsc_valid].astype(np.int64)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        x = self.img_transforms(pil_img)
        x = x[:, -self.crop_size:, :]

        return {
            "images": x,
            "labels_row": torch.from_numpy(labels_row),
            "labels_col": torch.from_numpy(labels_col),
            "labels_row_float": torch.from_numpy(labels_row_float),
            "labels_col_float": torch.from_numpy(labels_col_float),
        }
