"""从道路概率图提取本车所在路面，逐行求左右边界和中点（图像坐标）。"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class RowScan:
    ok: bool
    reason: str = ""
    rows_v: np.ndarray = field(default_factory=lambda: np.zeros(0))   # 原图像素
    left_u: np.ndarray = field(default_factory=lambda: np.zeros(0))
    right_u: np.ndarray = field(default_factory=lambda: np.zeros(0))
    left_ok: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    right_ok: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    mid_u: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weight: np.ndarray = field(default_factory=lambda: np.zeros(0))
    seg_prob: float = 0.0
    both_frac: float = 0.0
    n_rows: int = 0
    mask: np.ndarray | None = None
    prob_map: np.ndarray | None = None    # 当前帧观测证据；用于限制输出曲线的可见范围
    width_zero_v: float | None = None     # 本帧路宽线性模型的零点行（原图像素），平直路面上即消失线
    width_fit_rel_rms: float | None = None
    width_fit_n: int = 0


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """填补完全被路面包围的空洞（车道线、路面上的车辆、阴影误分）。"""
    # Padding connects every border component to a single exterior seed.
    # Flood fill preserves the same 4-connectivity without an int32 label map.
    exterior = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(exterior, None, (0, 0), 2, flags=4)
    hole = exterior[1:-1, 1:-1] == 0
    out = mask.copy()
    out[hole] = 1
    return out


class RoadExtractor:
    def __init__(self, cfg: dict, img_w: int, img_h: int, work_w: int, work_h: int):
        r = cfg["road"]
        self.thr = float(cfg["segmentation"]["prob_threshold"])
        self.W, self.H = work_w, work_h
        self.sx, self.sy = img_w / work_w, img_h / work_h
        k = int(r["morph_kernel"])
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.roi_bottom = float(r["roi_bottom_ratio"])
        self.margin = float(r["horizon_margin_ratio"])
        self.n_rows = int(r["scan_rows"])
        self.seed_band = float(r["seed_band_ratio"])
        self.edge = int(r["edge_margin_px"])
        self.gap = float(r["merge_gap_ratio"])
        self.tol = float(r["width_tolerance"])
        self.fill_boxes = bool(r.get("fill_vehicle_boxes", True))
        self.width_fit_limit = float(r.get("width_fit_max_rel_rms", 0.12))
        self.seed_search = float(r.get("seed_search_top_ratio", 0.65))
        self.reset_frames = int(r.get("history_reset_frames", 8))
        self.ignore = [(a * work_w, b * work_h, c * work_w, d * work_h) for a, b, c, d in r.get("ignore_regions") or []]
        self.reset()

    def reset(self) -> None:
        self.wmodel: np.ndarray | None = None   # 路宽模型 (a, b)：W(v) = a·v + b，工作分辨率
        self.prev_u: float | None = None        # 上一帧最低有效行的中点
        self.prev_edges = None
        self.occlusions = []
        self.occlusion_mask = None
        self.missed = 0

    def _failed(self, reason, mask):
        self.missed += 1
        if self.missed >= self.reset_frames:
            self.reset()
        return RowScan(False, reason, mask=mask, prob_map=getattr(self, "current_prob", None))

    def _ignored(self, u: float, v: float) -> bool:
        masked = (self.occlusion_mask is not None and np.isfinite(u) and np.isfinite(v)
                  and 0 <= int(v) < self.H and 0 <= int(u) < self.W
                  and self.occlusion_mask[int(v), int(u)])
        return bool(masked) or any(a <= u <= c and b <= v <= d for a, b, c, d in self.ignore + self.occlusions)

    def _fill_vehicles(self, mask: np.ndarray, boxes) -> None:
        """只填补“压在路面中间”的车辆：框底下方、左侧、右侧都是路面时，才把框的下半部分记为路面。
        路边停放的车辆不填补（它确实占据了路面边缘）。"""
        for x1, y1, x2, y2 in boxes:
            x1, x2 = int(x1 / self.sx), int(x2 / self.sx)
            y1, y2 = int(y1 / self.sy), int(y2 / self.sy)
            if y2 >= self.H - 3 or x2 - x1 < 3 or x1 < 3 or x2 > self.W - 4:
                continue
            bw = max(4, (x2 - x1) // 4)
            yb0 = max(0, y2 - max(2, (y2 - y1) // 6))
            below = mask[y2 + 1:min(self.H, y2 + 5), x1:x2]
            left = mask[yb0:y2 + 1, max(0, x1 - bw):x1]
            right = mask[yb0:y2 + 1, x2:min(self.W, x2 + bw)]
            if all(a.size and a.mean() > 0.5 for a in (below, left, right)):
                mask[y1 + (y2 - y1) // 2:y2 + 1, x1:x2] = 1

    def _road_components(self, mask):
        """Join current road fragments only through a short, known blade.

        The temporary links establish component identity; they are removed
        before row scanning and never become observed pavement or verges.
        Unlike filling the entire blade band, overlapping columns cannot
        attach an unrelated roadside patch through the horizontal blade.
        """
        hidden = self.occlusion_mask
        if hidden is None:
            n, labels = cv2.connectedComponents(mask, connectivity=4)
            return n, labels, mask
        visible = mask.copy()
        visible[hidden] = 0
        topology = visible.copy()
        transitions = np.diff(np.pad(hidden.astype(np.int8), ((1, 1), (0, 0))), axis=0)
        starts_v, starts_u = np.nonzero(transitions == 1)
        ends_v, ends_u = np.nonzero(transitions == -1)
        # Sort by column then row to pair each run's two endpoints.
        start_order = np.lexsort((starts_v, starts_u))
        end_order = np.lexsort((ends_v, ends_u))
        limit = max(2, int(.18 * self.H))
        for a, b in zip(start_order, end_order):
            v0, u = int(starts_v[a]), int(starts_u[a])
            v1 = int(ends_v[b])
            if (u == ends_u[b] and 0 < v0 < v1 < self.H and v1-v0 <= limit
                    and visible[v0-1, u] and visible[v1, u]):
                topology[v0:v1, u] = 1
        n, labels = cv2.connectedComponents(topology, connectivity=4)
        return n, labels, visible

    def extract(self, prob: np.ndarray, horizon_v_img: float, vehicle_boxes=None, occlusion_mask=None) -> RowScan:
        H, W = prob.shape
        if (H, W) != (self.H, self.W):
            raise ValueError(f"路面概率图尺寸 {(H, W)} 与工作尺寸 {(self.H, self.W)} 不符")
        # Keep an independent snapshot, but avoid three full-frame replacement
        # masks when the segmenter has returned ordinary finite probabilities.
        prob = (prob.copy(order="K") if prob.dtype.kind == "f" and np.isfinite(prob).all()
                else np.nan_to_num(prob, nan=0.0, posinf=1.0, neginf=0.0))
        self.current_prob = prob
        self.occlusion_mask = (cv2.resize((occlusion_mask > 0).astype(np.uint8), (W, H),
                                         interpolation=cv2.INTER_NEAREST).astype(bool)
                               if occlusion_mask is not None and np.any(occlusion_mask) else None)
        # 车辆轮廓是遮挡边缘，不是道路边缘；不能据此把中线拉到前车一侧。
        self.occlusions = [(a / self.sx - 3, b / self.sy - 3, c / self.sx + 3, d / self.sy + 3)
                           for a, b, c, d in (vehicle_boxes or [])]
        mask = (prob >= self.thr).astype(np.uint8)
        if self.fill_boxes and vehicle_boxes:
            self._fill_vehicles(mask, vehicle_boxes)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        mask = fill_holes(mask)
        vh = horizon_v_img / self.sy
        v_top, v_bot = int(max(1, vh + self.margin * H)), int(self.roi_bottom * H) - 1
        if v_bot - v_top < 10:
            return self._failed("地平线位置异常，无法扫描路面", mask)
        n, lab, mask = self._road_components(mask)
        refs = [W / 2] if self.prev_u is None else [self.prev_u, W / 2]
        found = False
        # 前车可能挡住最低种子带。逐带上移寻找真实路面，不把整幅车辆框直接涂成路面。
        band_h = max(2, int(self.seed_band * H))
        for bottom in range(v_bot, max(v_top + band_h, int(self.seed_search * H)) - 1, -max(1, band_h // 2)):
            band = lab[max(v_top, bottom - band_h):bottom + 1]
            if self.occlusion_mask is not None:
                observed = mask[max(v_top, bottom - band_h):bottom + 1] > 0
                band = np.where(observed, band, 0)
            area = np.bincount(band.ravel(), minlength=n).astype(float)
            xs = np.bincount(band.ravel(), weights=np.tile(np.arange(W), band.shape[0]), minlength=n)
            area[0] = 0
            cx = xs / np.maximum(area, 1)
            for ref in refs:
                score = area * np.exp(-((cx - ref) / (0.35 * W)) ** 2)
                best = int(np.argmax(score))
                if score[best] >= 0.02 * W * band.shape[0]:
                    found = True
                    break
            if found:
                break
        if not found:
            self.prev_u = None                 # 不让异常的历史位置“卡住”后续帧
            return self._failed("画面下方未检测到路面", mask)
        # A nonzero component already implies pavement, except for the short
        # temporary links across a known occlusion in _road_components.
        road = (lab == best).astype(np.uint8)
        if self.occlusion_mask is not None:
            road[self.occlusion_mask] = 0
        return self._scan_rows(road, prob, vh, v_top, v_bot, ref)

    def _scan_rows(self, road, prob, vh, v_top, v_bot, ref) -> RowScan:
        W = self.W
        rows = np.unique(np.linspace(v_top, v_bot, self.n_rows).round().astype(int))[::-1]
        n = len(rows)
        L, R = np.full(n, np.nan), np.full(n, np.nan)
        # Extract all horizontal runs in one pass. The scan order remains
        # bottom-up because disjoint runs depend on the last two midpoints.
        lines = road[rows]
        padded = np.zeros((n, W + 2), np.int8)
        padded[:, 1:-1] = lines
        row_ids, boundaries = np.nonzero(np.diff(padded, axis=1))
        offsets = np.searchsorted(row_ids, np.arange(n + 1))
        center, miss = ref, 0
        centers = []
        for i, v in enumerate(rows):
            start, stop = offsets[i], offsets[i + 1]
            if start == stop:
                # A known blade is missing evidence, not the end of the
                # road. Its short topological link above already required
                # current pavement immediately on both sides.
                if (self.occlusion_mask is not None and np.isfinite(center)
                        and self.occlusion_mask[v, int(np.clip(round(center), 0, W-1))]):
                    continue
                miss += 1
                if miss > 3 and len(centers) > 3:
                    break
                continue
            miss = 0
            if stop - start == 2:
                # A single contiguous interval has no competing edge.
                L[i], R[i] = boundaries[start], boundaries[start + 1] - 1
                center = 0.5 * (L[i] + R[i])
                centers.append((v, center))
                continue
            st, en = boundaries[start:stop:2], boundaries[start + 1:stop:2] - 1
            # Continue the local boundary direction through a bend instead of
            # repeatedly snapping to the interval nearest the last midpoint.
            if len(centers) >= 2:
                av, au = centers[-2]
                pv, pu = centers[-1]
                center = pu + np.clip((pu-au)*(v-pv)/(pv-av), -.10*W, .10*W)
            dist = np.where((st <= center) & (en >= center), 0, np.minimum(np.abs(st - center), np.abs(en - center)))
            k = int(np.argmin(dist))
            lft, rgt = st[k], en[k]
            gmax = self.gap * max(rgt - lft, 1)
            j = k - 1
            while j >= 0 and lft - en[j] <= gmax:
                lft, j = st[j], j - 1
            j = k + 1
            while j < len(st) and st[j] - rgt <= gmax:
                rgt, j = en[j], j + 1
            L[i], R[i] = lft, rgt
            center = 0.5 * (lft + rgt)
            centers.append((v, center))
        lok = np.isfinite(L) & (L > self.edge)
        rok = np.isfinite(R) & (R < W - 1 - self.edge)
        for a, b, c, d in self.ignore + self.occlusions:
            row_inside = (rows >= b) & (rows <= d)
            lok &= ~(row_inside & (L >= a) & (L <= c))
            rok &= ~(row_inside & (R >= a) & (R <= c))
        if self.occlusion_mask is not None:
            for values, observed in ((L, lok), (R, rok)):
                ids = np.flatnonzero(np.isfinite(values))
                xs = np.clip(np.rint(values[ids]).astype(int), 0, W-1)
                observed[ids] &= ~self.occlusion_mask[rows[ids], xs]
        return self._reconstruct(rows, L, R, lok, rok, road, prob, vh, v_top, v_bot)

    def _reconstruct(self, rows, L, R, lok, rok, road, prob, vh, v_top, v_bot) -> RowScan:
        """用路宽模型补全被截断的一侧；路宽异常的行（路口、分叉、遮挡）只保留与上一行连续的一侧。

        路宽模型 W(v) = a·v + b（工作分辨率）。平直路面上 W 与 (v − 地平线行) 成正比，
        因此 W 的零点即道路消失线所在行；用两参数拟合可以吸收名义地平线的误差。"""
        both = lok & rok & np.isfinite(L)
        # A straight-road width law is not a measurement of the horizontal
        # width on a bend. Preserve coherent bilateral observations even when
        # their width differs from that historical model.
        coherent = np.zeros(len(rows), bool)
        ids = np.flatnonzero(both)
        if len(ids) >= 4:
            a, b, c = ids[:-2], ids[1:-1], ids[2:]
            ratio = (rows[b] - rows[a]) / (rows[c] - rows[a])
            lp = L[a] + ratio * (L[c] - L[a])
            rp = R[a] + ratio * (R[c] - R[a])
            scale = np.maximum(R[b] - L[b], 12.)
            residual = np.maximum(np.abs(L[b] - lp), np.abs(R[b] - rp))
            coherent[b] = (c - a <= 4) & (residual < .09 * scale + 2.)
            if coherent[ids[1]]:
                coherent[ids[0]] = True
            if coherent[ids[-2]]:
                coherent[ids[-1]] = True
        fit = None
        if both.sum() >= 4 and np.ptp(rows[both]) > 0.12 * self.H:
            vb, wb = rows[both].astype(float), (R[both] - L[both]).astype(float)
            # 先用历史模型剔除路口突然变宽、遮挡收窄的行，避免先污染模型再检测异常。
            train = np.ones(len(vb), bool)
            if self.wmodel is not None:
                expected = np.polyval(self.wmodel, vb)
                consistent = (expected > 2) & (np.abs(wb - expected) <= self.tol * expected)
                if consistent.sum() >= 6 and np.ptp(vb[consistent]) > 0.12 * self.H:
                    train = consistent
            p = np.polyfit(vb[train], wb[train], 1)
            res = wb - np.polyval(p, vb)
            keep = train & (np.abs(res) <= 2.5 * 1.4826 * np.median(np.abs(res[train])) + 1.0)
            if keep.sum() >= 4:
                p = np.polyfit(vb[keep], wb[keep], 1)
                res = wb[keep] - np.polyval(p, vb[keep])
            rel_rms = float(np.sqrt(np.mean(res ** 2)) / max(wb[train].mean(), 1.0))
            if (p[0] > 0 and -0.5 * self.H < -p[1] / p[0] < 0.9 * self.H
                    and keep.sum() >= 4 and np.ptp(vb[keep]) > 0.12 * self.H
                    and rel_rms <= self.width_fit_limit):
                fit = (float(p[0]), float(p[1]), rel_rms, int(keep.sum()))
                ab = np.array(p[:2], float)
                self.wmodel = ab if self.wmodel is None else 0.7 * self.wmodel + 0.3 * ab
        elif both.sum() >= 2 and self.wmodel is None:
            s = float(np.median((R[both] - L[both]) / np.maximum(rows[both] - vh, 1.0)))
            if s > 0:
                self.wmodel = np.array([s, -s * vh])
        n = len(rows)
        Lf, Rf, w, mid = L.copy(), R.copy(), np.zeros(n), np.full(n, np.nan)
        lobs, robs = lok.copy(), rok.copy()
        w[both] = 1.
        # With both verges out of view, keep the full visible width. The
        # historical midpoint is only a weak near-field constraint.
        # Match scalar promotion at thresholds such as 0.7, which cannot be
        # represented exactly by a float32 probability map.
        dtype = np.result_type(prob.dtype.type(0), self.thr)
        confidence = prob[rows, self.W//2].astype(dtype, copy=False)
        wide = (~lok & ~rok & np.isfinite(L) & (L <= self.edge) & (R >= self.W-1-self.edge)
                & (confidence >= self.thr))
        if wide.any():
            w[wide] = .25
            if self.prev_edges is None:
                mid[wide] = .5 * self.W
            else:
                vr, el, er = self.prev_edges
                prior = .5 * (np.interp(rows[wide], vr, el) + np.interp(rows[wide], vr, er))
                mid[wide] = np.clip(prior, .35*self.W, .65*self.W)
        if self.wmodel is not None:
            expected = self.wmodel[0] * rows + self.wmodel[1]
            known = (expected > 2.) & (expected < 3.*self.W) & np.isfinite(L)
            left_only, right_only = known & lok & ~rok, known & rok & ~lok
            Rf[left_only] = L[left_only] + expected[left_only]
            Lf[right_only] = R[right_only] - expected[right_only]
            w[left_only | right_only] = .5
            # Only inconsistent bilateral widths depend on earlier decisions.
            # Resolve them bottom-up with the same last two trusted rows.
            unusual = known & both & ~coherent & (np.abs(R-L-expected) > self.tol*expected)
            for i in np.flatnonzero(unusual):
                history = np.flatnonzero(w[:i] > 0)
                if history.size:
                    p = history[-1]
                    pl, pr = Lf[p], Rf[p]
                    if len(history) >= 2:
                        a = history[-2]
                        step = (rows[i] - rows[p]) / (rows[p] - rows[a])
                        pl += np.clip((pl - Lf[a]) * step, -.15*self.W, .15*self.W)
                        pr += np.clip((pr - Rf[a]) * step, -.15*self.W, .15*self.W)
                elif self.prev_edges is not None:
                    vr, el, er = self.prev_edges
                    pl, pr = np.interp(rows[i], vr, el), np.interp(rows[i], vr, er)
                else:
                    w[i] = 0.
                    continue
                if abs(L[i] - pl) <= abs(R[i] - pr):
                    Rf[i], robs[i] = L[i] + expected[i], False
                else:
                    Lf[i], lobs[i] = R[i] - expected[i], False
                w[i] = .4
        centered = (w > 0) & ~np.isfinite(mid)
        mid[centered] = .5 * (Lf[centered] + Rf[centered])
        if self.occlusion_mask is not None:
            ids = np.flatnonzero(np.isfinite(mid))
            xs = np.clip(np.rint(mid[ids]).astype(int), 0, self.W-1)
            w[ids[self.occlusion_mask[rows[ids], xs]]] = 0.
        used = w > 0
        if used.sum() < 4 or np.sum(w>=.4)<4:
            return self._failed("有效扫描行过少（路面被遮挡或识别不完整）", road)
        band = road[v_top:v_bot + 1].astype(bool)
        seg_prob = float(prob[v_top:v_bot + 1][band].mean()) if band.any() else 0.0
        self.prev_u = float(np.clip(mid[np.flatnonzero(used)[0]], 0, self.W - 1))
        self.prev_edges = (rows[used][::-1], Lf[used][::-1], Rf[used][::-1])
        self.missed = 0

        def to_img_u(a):
            return (a + 0.5) * self.sx - 0.5

        return RowScan(
            ok=True, rows_v=(rows + 0.5) * self.sy - 0.5, left_u=to_img_u(Lf), right_u=to_img_u(Rf),
            left_ok=lobs, right_ok=robs, mid_u=to_img_u(mid), weight=w, seg_prob=seg_prob,
            both_frac=float((w >= 1.0).sum() / used.sum()), n_rows=int(used.sum()), mask=road, prob_map=prob,
            width_zero_v=None if fit is None else ((-fit[1] / fit[0]) + 0.5) * self.sy - 0.5,
            width_fit_rel_rms=None if fit is None else fit[2], width_fit_n=0 if fit is None else fit[3])
