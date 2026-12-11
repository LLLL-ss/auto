"""Stereo datasets with a precomputed monocular (Metric3D) prior.

Every sample yields, on one pixel grid:
  left, right : float32 (3,H,W) RGB 0..255
  disp        : float32 (1,H,W) ground-truth disparity in px (x_right = x_left - d), 0 = no GT
  valid       : bool    (1,H,W)
  prior       : float32 (1,H,W) mono-prior disparity in px, 0 = no prior

Dataset conventions (checked by tools/stereo/check_data.py with a photometric warp test):
  KITTI 2015 : training/image_2|image_3/%06d_10.png, disp_occ_0 uint16/256 (0 = invalid);
               fx, B from calib_cam_to_cam P_rect_02 / P_rect_03.
  KITTI 2012 : training/colored_0|colored_1/%06d_10.png, disp_occ uint16/256; calib P2 / P3.
  VKITTI2    : Camera_0 = left, Camera_1 = right (extrinsic t_x differs by -0.532725 m);
               depth PNG uint16 in cm -> d = fx*B/Z, fx = 725.0087 (intrinsic.txt).
  SceneFlow Driving : finalpass PNG + PFM disparity; fx 1050 (35mm) / 450 (15mm).

Mono prior: Metric3D v2 Small depth (metres, optical axis), computed with the runtime
settings by tools/stereo/precompute_prior.py and stored as float16 at half resolution
(NaN = invalid). Prior disparity = fx*B/Z. SceneFlow has no metric scale, so there the
prior is median-aligned to the GT disparity per image before the random scale
perturbation (documented deviation; real stereo rigs have metric fx and B).
"""
from __future__ import annotations

import glob
import os
import re

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)

VKITTI_FX = 725.0087
VKITTI_B = 0.532725
KITTI2015_VAL_EVERY = 5  # val split = image indices divisible by 5 (40 of 200)


# ----------------------------------------------------------------------------- readers
def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return img[:, :, ::-1].astype(np.float32)


def read_pfm(path):
    with open(path, "rb") as f:
        header = f.readline().rstrip()
        if header not in (b"Pf", b"PF"):
            raise IOError(f"not a PFM file: {path}")
        channels = 3 if header == b"PF" else 1
        w, h = map(int, re.findall(rb"\d+", f.readline()))
        scale = float(f.readline().rstrip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, endian + "f")
    data = data.reshape(h, w, channels) if channels == 3 else data.reshape(h, w)
    return np.ascontiguousarray(np.flipud(data)).astype(np.float32)


def read_kitti_disp(path):
    raw = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
    if raw is None:
        raise IOError(f"cannot read {path}")
    return raw.astype(np.float32) / 256.0  # 0 stays 0 = invalid


def read_vkitti_depth_m(path):
    raw = cv2.imread(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if raw is None:
        raise IOError(f"cannot read {path}")
    return raw.astype(np.float32) / 100.0


def parse_kitti_calib(path, left_key, right_key):
    rows = {}
    with open(path) as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                try:
                    rows[k.strip()] = np.array([float(x) for x in v.split()])
                except ValueError:
                    pass
    p2, p3 = rows[left_key].reshape(3, 4), rows[right_key].reshape(3, 4)
    fx = float(p2[0, 0])
    baseline = float((p2[0, 3] - p3[0, 3]) / fx)
    return fx, baseline


# ----------------------------------------------------------------------------- indexes
def kitti2015(root, split="all"):
    base = os.path.join(root, "kitti_stereo", "kitti2015", "training")
    out = []
    for i in range(200):
        if split == "train" and i % KITTI2015_VAL_EVERY == 0:
            continue
        if split == "val" and i % KITTI2015_VAL_EVERY != 0:
            continue
        fx, b = parse_kitti_calib(os.path.join(base, "calib_cam_to_cam", "%06d.txt" % i),
                                  "P_rect_02", "P_rect_03")
        out.append(dict(dataset="kitti2015", name="kitti2015/%06d_10" % i,
                        left=os.path.join(base, "image_2", "%06d_10.png" % i),
                        right=os.path.join(base, "image_3", "%06d_10.png" % i),
                        gt=os.path.join(base, "disp_occ_0", "%06d_10.png" % i),
                        gt_kind="kitti_png", fx=fx, baseline=b, sparse=True))
    return out


def kitti2012(root):
    base = os.path.join(root, "kitti_stereo", "kitti2012", "training")
    out = []
    for i in range(194):
        fx, b = parse_kitti_calib(os.path.join(base, "calib", "%06d.txt" % i), "P2", "P3")
        out.append(dict(dataset="kitti2012", name="kitti2012/%06d_10" % i,
                        left=os.path.join(base, "colored_0", "%06d_10.png" % i),
                        right=os.path.join(base, "colored_1", "%06d_10.png" % i),
                        gt=os.path.join(base, "disp_occ", "%06d_10.png" % i),
                        gt_kind="kitti_png", fx=fx, baseline=b, sparse=True))
    return out


def vkitti2(root):
    base = os.path.join(root, "vkitti2", "data")
    out = []
    lefts = sorted(glob.glob(os.path.join(base, "Scene*", "*", "frames", "rgb", "Camera_0", "rgb_*.jpg")))
    for left in lefts:
        right = left.replace(os.sep + "Camera_0" + os.sep, os.sep + "Camera_1" + os.sep)
        depth = left.replace(os.sep + "rgb" + os.sep, os.sep + "depth" + os.sep) \
                    .replace("rgb_", "depth_").replace(".jpg", ".png")
        rel = os.path.relpath(left, base)
        out.append(dict(dataset="vkitti2", name="vkitti2/" + rel.replace(os.sep, "/"),
                        left=left, right=right, gt=depth, gt_kind="vkitti_depth",
                        fx=VKITTI_FX, baseline=VKITTI_B, sparse=False))
    return out


def sceneflow_driving(root):
    base = os.path.join(root, "sceneflow_driving")
    out = []
    lefts = sorted(glob.glob(os.path.join(base, "frames_finalpass", "*", "*", "*", "left", "*.png")))
    for left in lefts:
        rel = os.path.relpath(left, os.path.join(base, "frames_finalpass"))
        right = left.replace(os.sep + "left" + os.sep, os.sep + "right" + os.sep)
        disp = os.path.join(base, "disparity", rel).replace(".png", ".pfm")
        fx = 450.0 if rel.startswith("15mm") else 1050.0
        out.append(dict(dataset="sceneflow_driving", name="sceneflow_driving/" + rel.replace(os.sep, "/"),
                        left=left, right=right, gt=disp, gt_kind="pfm", fx=fx, baseline=None,
                        sparse=False))
    return out


def prior_path(prior_root, sample):
    return os.path.join(prior_root, sample["name"].replace("/", os.sep) + ".npy")


# ----------------------------------------------------------------------------- loading
def load_gt_disp(sample):
    kind = sample["gt_kind"]
    if kind == "kitti_png":
        d = read_kitti_disp(sample["gt"])
    elif kind == "pfm":
        d = np.abs(read_pfm(sample["gt"]))  # SceneFlow left disparities are positive
    elif kind == "vkitti_depth":
        z = read_vkitti_depth_m(sample["gt"])
        d = np.where(z > 0, sample["fx"] * sample["baseline"] / np.maximum(z, 1e-6), 0.0)
    else:
        raise ValueError(kind)
    d = d.astype(np.float32)
    d[~np.isfinite(d)] = 0
    return d


def load_prior_depth(prior_root, sample, shape):
    """Metric3D depth (m) upsampled to `shape`; NaN where invalid."""
    z = np.load(prior_path(prior_root, sample)).astype(np.float32)
    h, w = shape
    if z.shape != (h, w):
        valid = np.isfinite(z).astype(np.float32)
        z0 = np.where(np.isfinite(z), z, 0).astype(np.float32)
        zs = cv2.resize(z0, (w, h), interpolation=cv2.INTER_LINEAR)
        vs = cv2.resize(valid, (w, h), interpolation=cv2.INTER_LINEAR)
        z = np.where(vs > 0.99, zs / np.maximum(vs, 1e-6), np.nan).astype(np.float32)
    return z


def prior_disparity(sample, z_mono, gt_disp=None):
    ok = np.isfinite(z_mono) & (z_mono > 0.1)
    if sample["baseline"] is not None:
        p = np.where(ok, sample["fx"] * sample["baseline"] / np.where(ok, z_mono, 1.0), 0.0)
    else:  # SceneFlow: unit baseline, then median scale alignment to GT
        p = np.where(ok, sample["fx"] / np.where(ok, z_mono, 1.0), 0.0)
        if gt_disp is not None:
            m = ok & (gt_disp > 0)
            if m.sum() > 100:
                p = p * float(np.median(gt_disp[m] / p[m]))
    return p.astype(np.float32)


# ----------------------------------------------------------------------------- augmentation
class Augment:
    def __init__(self, crop=(320, 736), log2_scale=(-0.2, 0.4), color=True, eraser_p=0.5,
                 prior_drop=0.2, prior_log_scale=0.25, prior_scale_p=0.8):
        self.crop = crop
        self.log2_scale = log2_scale
        self.color = color
        self.eraser_p = eraser_p
        self.prior_drop = prior_drop
        self.prior_log_scale = prior_log_scale
        self.prior_scale_p = prior_scale_p

    @staticmethod
    def _jitter(img, rng, params):
        b, c, s, g = params
        img = img * b
        mean = img.mean()
        img = (img - mean) * c + mean
        gray = img.mean(axis=2, keepdims=True)
        img = (img - gray) * s + gray
        img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** g
        return img.astype(np.float32)

    def __call__(self, left, right, disp, prior, sparse, rng):
        if self.color:
            draw = lambda: (rng.uniform(0.6, 1.4), rng.uniform(0.6, 1.4),
                            rng.uniform(0.6, 1.4), rng.uniform(0.8, 1.2))
            p1 = draw()
            p2 = draw() if rng.random() < 0.2 else p1  # asymmetric 20 %
            left, right = self._jitter(left, rng, p1), self._jitter(right, rng, p2)
        if rng.random() < self.eraser_p:  # occlusion augmentation on the right image
            right = right.copy()
            mean = right.reshape(-1, 3).mean(0)
            for _ in range(rng.integers(1, 3)):
                h, w = right.shape[:2]
                x0, y0 = rng.integers(0, w), rng.integers(0, h)
                dx, dy = rng.integers(50, 100), rng.integers(50, 100)
                right[y0:y0 + dy, x0:x0 + dx] = mean

        h, w = left.shape[:2]
        ch, cw = self.crop
        min_s = max((ch + 8) / h, (cw + 8) / w)
        s = max(2 ** rng.uniform(*self.log2_scale), min_s)
        if abs(s - 1) > 1e-3:
            nw, nh = int(round(w * s)), int(round(h * s))
            sx = nw / w
            left = cv2.resize(left, (nw, nh), interpolation=cv2.INTER_LINEAR)
            right = cv2.resize(right, (nw, nh), interpolation=cv2.INTER_LINEAR)
            interp = cv2.INTER_NEAREST if sparse else cv2.INTER_LINEAR
            disp = cv2.resize(disp, (nw, nh), interpolation=interp) * sx
            prior = cv2.resize(prior, (nw, nh), interpolation=cv2.INTER_LINEAR) * sx
            h, w = nh, nw
        y0 = rng.integers(0, h - ch + 1)
        x0 = rng.integers(0, w - cw + 1)
        sl = (slice(y0, y0 + ch), slice(x0, x0 + cw))
        left, right, disp, prior = left[sl], right[sl], disp[sl], prior[sl]

        if rng.random() < self.prior_drop:
            prior = np.zeros_like(prior)
        elif rng.random() < self.prior_scale_p:
            prior = prior * float(np.exp(rng.uniform(-self.prior_log_scale, self.prior_log_scale)))
        return left, right, disp, prior


class StereoDataset(Dataset):
    def __init__(self, samples, prior_root, augment=None, seed=0):
        self.samples = samples
        self.prior_root = prior_root
        self.augment = augment
        self.seed = seed
        self._rng = None  # created lazily per worker process, then advanced (never reseeded)

    def __len__(self):
        return len(self.samples)

    @property
    def prior_roots(self):
        return list(self.prior_root) if isinstance(self.prior_root, (list, tuple)) else [self.prior_root]

    def load(self, i, prior_root=None):
        """prior_root: which prior directory to read (default: the first one)."""
        s = self.samples[i]
        left, right = read_rgb(s["left"]), read_rgb(s["right"])
        disp = load_gt_disp(s)
        z = load_prior_depth(prior_root or self.prior_roots[0], s, left.shape[:2])
        prior = prior_disparity(s, z, disp)
        return s, left, right, disp, prior, z

    def __getitem__(self, i):
        roots = self.prior_roots
        if self.augment is not None and self._rng is None:
            self._rng = np.random.default_rng((self.seed, torch.initial_seed() % (2 ** 32)))
        # training: each sample draws one of the prior variants (e.g. runtime 392x700 vs 616x1064)
        root = roots[int(self._rng.integers(len(roots)))] if (self.augment is not None and len(roots) > 1) else roots[0]
        s, left, right, disp, prior, _ = self.load(i, root)
        if self.augment is not None:
            left, right, disp, prior = self.augment(left, right, disp, prior, s["sparse"], self._rng)
        valid = disp > 0
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return (t(left.transpose(2, 0, 1)), t(right.transpose(2, 0, 1)), t(disp[None]),
                t(valid[None]), t(prior[None]))
