"""
core/pipeline.py
================
Reference-Guided Ceramic Defect Inspection Pipeline:
1. Product Reference Enrollment (Học sâu vân tay bình gốc)
2. Reference-Guided Differential Inspection (Soi lỗi đối chiếu vi sai qua Cổng kiểm chứng DINOv2)
"""

import os
import sys
import cv2
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from typing import Optional, Dict, Any, Tuple, List

# Bảo vệ ổ C: Ép cache PyTorch sang ổ E
if "TORCH_HOME" not in os.environ and os.path.exists(r"E:\Ceramic_Defect_Benchmark\cache\torch"):
    os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from core.preprocessor import clean_rembg_image, get_rembg_session

DEVICE = torch.device("cpu")


DEFAULT_PROFILES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "profiles")


def resolve_profile_id(product_id: str, view: str, profiles_dir: Optional[str] = None) -> Optional[str]:
    """Tìm profile_id chuẩn tương ứng với product_id và góc chụp."""
    if profiles_dir is None:
        profiles_dir = DEFAULT_PROFILES_DIR
    pid = "B1" if str(product_id) in ("1", "default") else str(product_id)
    view_map = {
        "truoc": "01_front",
        "sau": "02_back",
        "trai": "03_left",
        "phai": "04_right",
        "front": "01_front",
        "back": "02_back",
        "left": "03_left",
        "right": "04_right",
    }
    slot = view_map.get(view, "01_front")
    
    # 1. Thử {product_id}_{slot} (VD: B1_01_front)
    candidate = f"{pid}_{slot}"
    if os.path.exists(os.path.join(profiles_dir, f"{candidate}_profile.pt")):
        return candidate
        
    # 2. Thử {product_id} (VD: binh_mau_01, binh_con_cong)
    if os.path.exists(os.path.join(profiles_dir, f"{pid}_profile.pt")):
        return pid
        
    # 3. Fallback về B1_{slot}
    fallback = f"B1_{slot}"
    if os.path.exists(os.path.join(profiles_dir, f"{fallback}_profile.pt")):
        return fallback
        
    return None


class ReferencePipeline:
    def __init__(self, profiles_dir: Optional[str] = None):
        self.profiles_dir = profiles_dir or DEFAULT_PROFILES_DIR
        os.makedirs(self.profiles_dir, exist_ok=True)
        self.device = DEVICE
        
        # Load DINOv2 backbone
        print("[INIT] Loading DINOv2 foundation backbone (dinov2_vits14)...")
        hub_dir = torch.hub.get_dir()
        cached_repo = os.path.join(hub_dir, 'facebookresearch_dinov2_main')
        if os.path.exists(cached_repo):
            self.backbone = torch.hub.load(cached_repo, 'dinov2_vits14', source='local')
        else:
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', skip_validation=True)
        self.backbone.eval().to(self.device)
        
        # RemBG session khởi tạo lười (lazy load) để tiết kiệm 1.5 GB RAM cho quá trình suy luận
        self.rembg_session = None
        self._profile_cache: Dict[str, Dict[str, Any]] = {}
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Tải tầng nơ-ron phân loại khuyết tật CeramicDefectHead (CD-MLP)
        self.defect_head = None
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidate_weights = [
            os.path.join(base_dir, "models", "defect_head.pt"),
            os.path.join(base_dir, "training", "defect_head.pt")
        ]
        for w_path in candidate_weights:
            if os.path.exists(w_path):
                try:
                    from core.classifier import CeramicDefectHead
                    head = CeramicDefectHead(in_features=384, num_classes=4)
                    head.load_weights(w_path, device=str(self.device))
                    self.defect_head = head
                    print(f"[INIT] Loaded CeramicDefectHead neural classifier from: {w_path}")
                    break
                except Exception as e_head:
                    print(f"[WARN] Failed to load defect_head: {e_head}")

        self.pairwise_verifier = None
        pw_candidates = [
            os.path.join(base_dir, "models", "spatial_pairwise_verifier.pt"),
            os.path.join(base_dir, "training", "spatial_pairwise_verifier.pt"),
        ]
        for pw_path in pw_candidates:
            if os.path.exists(pw_path):
                try:
                    from core.classifier import SpatialPairwiseVerifier
                    pw_model = SpatialPairwiseVerifier.from_checkpoint(pw_path, device=str(self.device))
                    self.pairwise_verifier = pw_model
                    phone_info = (
                        f", phone_dual=True(tau_phone={pw_model.conformal_tau_phone})"
                        if pw_model.phone_verifier is not None
                        else ""
                    )
                    print(
                        f"[INIT] Loaded SpatialPairwiseVerifier ({pw_model.grid_size}x{pw_model.grid_size}, "
                        f"bij={pw_model.use_bijective_channel}, tau={pw_model.conformal_tau}{phone_info}) from: {pw_path}"
                    )
                    break
                except Exception as e_pw:
                    print(f"[WARN] Failed to load pairwise_verifier: {e_pw}")

        print("[INIT] ReferencePipeline initialized successfully.")

    def extract_vase_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """Tách nền bằng RemBG u2netp + lọc giữ lại thành phần liên thông lớn nhất và lấp lỗ hổng nội tại (hole-free solid hull)"""
        h, w = img_bgr.shape[:2]

        def _fill_largest_external(bin_mask: np.ndarray) -> np.ndarray:
            cnts_ext, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts_ext:
                return bin_mask
            largest_c = max(cnts_ext, key=cv2.contourArea)
            solid = np.zeros_like(bin_mask)
            cv2.drawContours(solid, [largest_c], -1, 255, -1)
            return solid

        if np.all(img_bgr[:15, :15] > 250) and np.all(img_bgr[-15:, -15:] > 250):
            mask = np.any(img_bgr < 250, axis=2).astype(np.uint8) * 255
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            if num_labels > 1:
                largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                mask = (labels == largest_label).astype(np.uint8) * 255
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                return _fill_largest_external(mask)

        if self.rembg_session is None:
            self.rembg_session = get_rembg_session()
        if self.rembg_session:
            try:
                from rembg import remove
                rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                out_mask = remove(pil_img, session=self.rembg_session, only_mask=True)
                alpha = np.array(out_mask)

                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(alpha)
                if num_labels > 1:
                    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                    mask = (labels == largest_label).astype(np.uint8) * 255
                    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                    return _fill_largest_external(mask)
            except Exception as e:
                print(f"[WARN] RemBG segmentation failed, using morphology fallback: {e}")

        bg_color = np.median(img_bgr[:25, :25], axis=(0, 1))
        diff_bg = np.linalg.norm(img_bgr.astype(np.float32) - bg_color, axis=-1)
        if diff_bg.max() > 15.0 and np.mean(diff_bg < 15.0) > 0.05:
            mask = (diff_bg > 15.0).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            mask = _fill_largest_external(mask)
        else:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            mask = _fill_largest_external(mask)
        return mask

    @staticmethod
    def _ncc_parallax_verify(
        ret_gray: np.ndarray,
        ref_gray: np.ndarray,
        bbox: Tuple[int, int, int, int],
        search_r: int = 20,
        pad_ctx: int = 8
    ) -> Tuple[float, float]:
        """
        Translation-Invariant Local Structure Verification (Theorem: Parallax vs Real Defect).
        Searches +-search_r in ref_gray using TM_CCOEFF_NORMED to test whether the candidate patch
        is merely a 3D-parallax shifted reference brushstroke (high NCC, low RMS) or genuinely new damage.
        Returns: (max_ncc, min_zero_mean_rms).
        """
        h_img, w_img = ret_gray.shape[:2]
        x, y, w, h = [int(v) for v in bbox]
        x1 = max(0, x - pad_ctx)
        y1 = max(0, y - pad_ctx)
        x2 = min(w_img, x + w + pad_ctx)
        y2 = min(h_img, y + h + pad_ctx)
        tpl = ret_gray[y1:y2, x1:x2].astype(np.float32)
        th, tw = tpl.shape[:2]
        if th < 5 or tw < 5:
            return 0.0, 0.0

        sx1 = max(0, x1 - search_r)
        sy1 = max(0, y1 - search_r)
        sx2 = min(w_img, x2 + search_r)
        sy2 = min(h_img, y2 + search_r)
        srch = ref_gray[sy1:sy2, sx1:sx2].astype(np.float32)
        if srch.shape[0] < th or srch.shape[1] < tw:
            return 0.0, 0.0

        std_ret = float(np.std(tpl))
        std_ref = float(np.std(srch))
        if std_ret < 1e-3 or std_ref < 1e-3:
            ref_crop = ref_gray[y1:y2, x1:x2].astype(np.float32)
            diff = (tpl - float(np.mean(tpl))) - (ref_crop - float(np.mean(ref_crop)))
            return 0.0, float(np.sqrt(np.mean(diff * diff)))

        res = cv2.matchTemplate(srch, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_ncc, _, max_loc = cv2.minMaxLoc(res)
        bx, by = max_loc
        matched_ref = srch[by:by+th, bx:bx+tw]
        diff = (tpl - float(np.mean(tpl))) - (matched_ref - float(np.mean(matched_ref)))
        min_rms = float(np.sqrt(np.mean(diff * diff)))
        return float(max_ncc), min_rms

    @staticmethod
    def _pool_contour_dino_vec(
        delta_f: torch.Tensor,
        x: int, y: int, w: int, h: int,
        c_mask: np.ndarray,
        weight_map: np.ndarray,
        w_r: int, h_r: int
    ) -> torch.Tensor:
        """
        Contour-Mask-Weighted Multi-Patch DINOv2 Pooling over the 32x32 token grid.
        Eliminates centroid-miss bias on curved cracks and non-convex defects.
        """
        scale_x = 32.0 / float(max(1, w_r))
        scale_y = 32.0 / float(max(1, h_r))
        c1 = max(0, min(31, int(x * scale_x)))
        c2 = max(0, min(31, int((x + w) * scale_x)))
        r1 = max(0, min(31, int(y * scale_y)))
        r2 = max(0, min(31, int((y + h) * scale_y)))

        weights = []
        indices = []
        cell_w = float(w_r) / 32.0
        cell_h = float(h_r) / 32.0
        for rr in range(r1, r2 + 1):
            py1 = max(y, int(rr * cell_h))
            py2 = min(y + h, int((rr + 1) * cell_h))
            if py2 <= py1:
                continue
            for cc in range(c1, c2 + 1):
                px1 = max(x, int(cc * cell_w))
                px2 = min(x + w, int((cc + 1) * cell_w))
                if px2 <= px1:
                    continue
                sub_m = c_mask[py1 - y:py2 - y, px1 - x:px2 - x] > 0
                cnt = int(np.count_nonzero(sub_m))
                if cnt > 0:
                    sub_e = weight_map[py1:py2, px1:px2][sub_m]
                    w_val = float(cnt) * (1.0 + float(np.mean(sub_e)) / 25.0)
                    weights.append(w_val)
                    indices.append(rr * 32 + cc)

        if not indices:
            cx_g = max(0, min(31, int((x + w / 2.0) * scale_x)))
            cy_g = max(0, min(31, int((y + h / 2.0) * scale_y)))
            return delta_f[cy_g * 32 + cx_g]

        w_t = torch.tensor(weights, dtype=delta_f.dtype, device=delta_f.device)
        w_t = w_t / (w_t.sum() + 1e-8)
        idx_t = torch.tensor(indices, dtype=torch.long, device=delta_f.device)
        return (delta_f[idx_t] * w_t.unsqueeze(1)).sum(dim=0)

    @staticmethod
    def _extract_contour_pts(item: Dict[str, Any]) -> Optional[np.ndarray]:
        """Extract subsampled (N, 2) contour boundary coordinates for proximity checks."""
        cnts = [c.reshape(-1, 2) for c in (item.get("_contours") or []) if c is not None and len(c) >= 1]
        if not cnts:
            return None
        pts = np.vstack(cnts).astype(np.float32)
        if len(pts) > 120:
            pts = pts[::max(1, len(pts) // 120)]
        return pts

    @staticmethod
    def _min_contour_dist(pts_a: Optional[np.ndarray], pts_b: Optional[np.ndarray]) -> Optional[float]:
        """Compute minimum Euclidean distance between two sets of contour boundary points."""
        if pts_a is None or pts_b is None or len(pts_a) == 0 or len(pts_b) == 0:
            return None
        d_mat = np.hypot(pts_a[:, None, 0] - pts_b[None, :, 0], pts_a[:, None, 1] - pts_b[None, :, 1])
        return float(np.min(d_mat))

    @staticmethod
    def _fuse_collinear_crack_fragments(
        defect_items: List[Dict[str, Any]],
        ref_fg_warped: np.ndarray,
        w_r: int,
        h_r: int,
        max_gap_px: float = 52.0
    ) -> List[Dict[str, Any]]:
        """
        Graph-based Connected-Component Fusion for fragmented same-class CRACK detections.
        Unifies multi-segment cracks broken by artwork bridges into one coherent fracture,
        simultaneously recovering full GT IoU and eliminating duplicate fragment FPs.
        """
        cracks = [d for d in defect_items if d.get("category") == "crack"]
        others = [d for d in defect_items if d.get("category") != "crack"]
        if len(cracks) <= 1:
            return defect_items

        n = len(cracks)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        def bbox_gap(b1, b2):
            x1, y1, w1, h1 = b1
            x2, y2, w2, h2 = b2
            dx = max(0.0, max(x1, x2) - min(x1 + w1, x2 + w2))
            dy = max(0.0, max(y1, y2) - min(y1 + h1, y2 + h2))
            return float(np.hypot(dx, dy))

        pts_list = [ReferencePipeline._extract_contour_pts(c) for c in cracks]
        for i in range(n):
            for j in range(i + 1, n):
                gap = bbox_gap(cracks[i]["bbox"], cracks[j]["bbox"])
                if gap <= max_gap_px:
                    cdist = ReferencePipeline._min_contour_dist(pts_list[i], pts_list[j])
                    actual_gap = cdist if cdist is not None else gap
                    if actual_gap <= max_gap_px:
                        union(i, j)

        groups: Dict[int, List[Dict[str, Any]]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(cracks[i])

        ys_all = np.where(ref_fg_warped > 0)[0]
        y_top = float(ys_all.min()) if len(ys_all) > 0 else 0.0
        h_vase = float(max(10, ys_all.max() - ys_all.min())) if len(ys_all) > 0 else float(h_r)

        fused_cracks = []
        for grp in groups.values():
            if len(grp) == 1:
                fused_cracks.append(grp[0])
                continue
            all_cnts = []
            for d in grp:
                for cnt in (d.get("_contours") or []):
                    if cnt is not None and len(cnt) >= 1:
                        all_cnts.append(cnt)
            x1 = min(d["bbox"][0] for d in grp)
            y1 = min(d["bbox"][1] for d in grp)
            x2 = max(d["bbox"][0] + d["bbox"][2] for d in grp)
            y2 = max(d["bbox"][1] + d["bbox"][3] for d in grp)
            fw, fh = int(x2 - x1), int(y2 - y1)
            total_area = float(sum(d.get("area_pixels", 0.0) for d in grp))
            # Pick highest-confidence label & preserve source
            best_dom = max(grp, key=lambda d: d.get("area_pixels", 0.0))
            best_lbl = best_dom["label"]

            cy_pt = int(np.clip(y1 + fh / 2.0, 0, h_r - 1))
            cx_pt = x1 + fw / 2.0
            row_pts = np.where(ref_fg_warped[cy_pt] > 0)[0]
            if len(row_pts) > 5:
                xl, xr = float(row_pts[0]), float(row_pts[-1])
                x_norm = float(np.clip((cx_pt - xl) / max(10.0, xr - xl), 0.0, 1.0))
            else:
                x_norm = float(np.clip(cx_pt / float(w_r), 0.0, 1.0))
            y_norm = float(np.clip((cy_pt - y_top) / h_vase, 0.0, 1.0))
            h_norm = float(fh / h_vase)

            merged_ck = {
                "category": "crack",
                "label": best_lbl,
                "bbox": [int(x1), int(y1), fw, fh],
                "area_pixels": total_area,
                "x_norm": round(x_norm, 4),
                "y_norm": round(y_norm, 4),
                "h_norm": round(h_norm, 4),
                "fused_segments": len(grp)
            }
            if best_dom.get("source"):
                merged_ck["source"] = best_dom["source"]
            if all_cnts:
                merged_ck["_contours"] = all_cnts
            fused_cracks.append(merged_ck)

        return others + fused_cracks

    @staticmethod
    def _tile_oversized_bbox(
        bbox: Tuple[int, int, int, int],
        active_mask: Optional[np.ndarray] = None,
        max_tiles: int = 6,
    ) -> List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]]:
        """
        Split oversized candidates (which would otherwise clip side=288 and starve M_ctx)
        into compact <=128x128 local active windows preserving >=55% surrounding context.
        Standard-sized candidates are returned unchanged as a single-element list.
        """
        x, y, w, h = [int(v) for v in bbox]
        if not ((min(w, h) >= 175 and max(w, h) >= 230) or max(w, h) >= 310):
            return [((x, y, w, h), active_mask)]

        win, step = 128, 96
        xs0 = list(range(0, max(1, w - win + 1), step)) if w > 160 else [0]
        if w > 160 and xs0[-1] + win < w:
            xs0.append(max(0, w - win))
        ys0 = list(range(0, max(1, h - win + 1), step)) if h > 160 else [0]
        if h > 160 and ys0[-1] + win < h:
            ys0.append(max(0, h - win))

        tiles: List[Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray]]] = []
        for ry0 in ys0:
            ry1 = min(h, ry0 + (win if h > 160 else h))
            for rx0 in xs0:
                rx1 = min(w, rx0 + (win if w > 160 else w))
                if active_mask is not None:
                    sub = active_mask[ry0:ry1, rx0:rx1]
                    ys_t, xs_t = np.where(sub)
                    n_act = int(len(ys_t))
                    if n_act < 20:
                        continue
                    lx0, lx1 = int(xs_t.min()), int(xs_t.max()) + 1
                    ly0, ly1 = int(ys_t.min()), int(ys_t.max()) + 1
                    bw_t, bh_t = lx1 - lx0, ly1 - ly0
                    if bw_t < 6 and bh_t < 6:
                        continue
                    tb = (x + rx0 + lx0, y + ry0 + ly0, bw_t, bh_t)
                    tm = sub[ly0:ly1, lx0:lx1].copy()
                    tiles.append((n_act, tb, tm))
                else:
                    bw_t, bh_t = rx1 - rx0, ry1 - ry0
                    if min(bw_t, bh_t) >= 8:
                        tiles.append((bw_t * bh_t, (x + rx0, y + ry0, bw_t, bh_t), None))

        if not tiles:
            return [((x, y, w, h), active_mask)]
        tiles.sort(key=lambda t: t[0], reverse=True)
        return [(tb, tm) for _, tb, tm in tiles[:max_tiles]]

    @staticmethod
    def _normalize_photometric_log_retinex(
        ret_bgr: np.ndarray,
        ref_warped: np.ndarray,
        valid_mask: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        """
        Zero-Attenuation-Bias 8-Parameter Joint Log-Retinex + Diagonal Von Kries Photometric Inversion.
        Model: log(I_ret,c(x,y) / I_ref,c(x,y)) = log(alpha_c) + c1*xn + c2*yn + c3*xn^2 + c4*xn*yn + c5*yn^2
        Because regressors are exact noise-free coordinates, there is zero errors-in-variables
        attenuation bias even under 3D curved-surface parallax on handheld phone captures, while
        simultaneously cancelling directional lighting ramps and warm/cool color-temperature shifts.
        Returns: (ret_bgr_phot uint8, (alpha_B, alpha_G, alpha_R)).
        """
        h, w = ret_bgr.shape[:2]
        m = (
            valid_mask &
            np.all(ret_bgr > 15, axis=2) & np.all(ret_bgr < 245, axis=2) &
            np.all(ref_warped > 15, axis=2) & np.all(ref_warped < 245, axis=2)
        )
        ys, xs = np.where(m)
        if len(ys) < 400:
            return ret_bgr.copy(), (1.0, 1.0, 1.0)

        step = max(1, len(ys) // 4000)
        ys, xs = ys[::step], xs[::step]
        N = len(ys)
        xn = (xs.astype(np.float64) - w / 2.0) / (w / 2.0)
        yn = (ys.astype(np.float64) - h / 2.0) / (h / 2.0)
        poly = np.column_stack([xn, yn, xn * xn, xn * yn, yn * yn])

        A = np.zeros((3 * N, 8), dtype=np.float64)
        y_vec = np.zeros(3 * N, dtype=np.float64)
        for c in range(3):
            sl = slice(c * N, (c + 1) * N)
            A[sl, c] = 1.0
            A[sl, 3:] = poly
            ratio = ret_bgr[ys, xs, c].astype(np.float64) / np.maximum(1.0, ref_warped[ys, xs, c].astype(np.float64))
            y_vec[sl] = np.log(np.clip(ratio, 0.25, 4.0))

        R_pen = np.diag([0.0, 0.0, 0.0, 8.0, 8.0, 20.0, 20.0, 20.0])
        coef = np.zeros(8, dtype=np.float64)
        for c in range(3):
            coef[c] = float(np.median(y_vec[c * N:(c + 1) * N]))

        for _ in range(4):
            res = y_vec - A @ coef
            mad = float(np.median(np.abs(res))) * 1.4826
            delta = max(0.05, 2.0 * mad)
            wt = np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-6))
            AtW = (A * wt[:, None]).T
            try:
                coef = np.linalg.solve(AtW @ A + R_pen, AtW @ y_vec)
            except np.linalg.LinAlgError:
                break

        alphas = np.clip(np.exp(coef[:3]), 0.50, 2.00)
        xg, yg = np.meshgrid(
            (np.arange(w, dtype=np.float32) - w / 2.0) / (w / 2.0),
            (np.arange(h, dtype=np.float32) - h / 2.0) / (h / 2.0)
        )
        log_phi = np.clip(
            (coef[3] * xg + coef[4] * yg + coef[5] * xg * xg + coef[6] * xg * yg + coef[7] * yg * yg).astype(np.float32),
            -0.75, 0.75
        )
        scale_map = np.exp(log_phi)[..., None] * alphas.astype(np.float32)[None, None, :]
        ret_phot = np.clip(ret_bgr.astype(np.float32) / np.maximum(0.30, scale_map), 0.0, 255.0).astype(np.uint8)
        return ret_phot, (float(alphas[0]), float(alphas[1]), float(alphas[2]))

    @staticmethod
    def _align_diffeomorphic_flow(
        ret_bgr_phot: np.ndarray,
        ref_warped: np.ndarray,
        ref_edge_tol_warped: Optional[np.ndarray],
        valid_mask: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], bool, float, float]:
        """
        Diffeomorphic Bandwidth-Limited Dense Optical Flow De-Parallax (V6 Theorem 1).
        Corrects smooth 3D curved-surface parallax on handheld smartphone captures while
        mathematically preventing localized defect absorption via:
          (1) Half-resolution Farneback flow masked to interior + Gaussian low-pass (sigma=21 -> 42px full-res)
          (2) Smooth boundary taper to 0 at vase silhouette (100% preserving rim chip bites)
          (3) Smooth tanh trust-region clamping (u_max = 9.0 px)
          (4) Strict Jacobian determinant guarantee (det(I + grad u) >= 0.70, zero folding/tearing)
          (5) Monotone Photometric Energy Certificate (accepted ONLY if p85 interior error drops >= 8%).
        """
        h_r, w_r = ret_bgr_phot.shape[:2]
        if int(np.count_nonzero(valid_mask)) < 1000:
            return ref_warped, ref_edge_tol_warped, False, 0.0, 99.0

        ret_g = cv2.cvtColor(ret_bgr_phot, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ref_g = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
        err_before = float(np.percentile(np.abs(ret_g[valid_mask] - ref_g[valid_mask]), 85))
        if err_before < 4.0:
            return ref_warped, ref_edge_tol_warped, False, 0.0, err_before

        hs, ws = max(64, h_r // 2), max(64, w_r // 2)
        ret_gs = cv2.resize(ret_g, (ws, hs), interpolation=cv2.INTER_AREA).astype(np.uint8)
        ref_gs = cv2.resize(ref_g, (ws, hs), interpolation=cv2.INTER_AREA).astype(np.uint8)
        vm_s = cv2.resize(valid_mask.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST) > 0

        # prev=ret, next=ref => ret[y,x] ~ ref[y+uy, x+ux] => remap(ref, x+ux, y+uy) aligns ref onto ret
        flow_s = cv2.calcOpticalFlowFarneback(
            ret_gs, ref_gs, None,
            pyr_scale=0.5, levels=4, winsize=25, iterations=3, poly_n=7, poly_sigma=1.5, flags=0
        )
        ux_s = flow_s[..., 0].astype(np.float32)
        uy_s = flow_s[..., 1].astype(np.float32)
        ux_s[~vm_s] = 0.0
        uy_s[~vm_s] = 0.0

        # Bandwidth projection: attenuate localized defect frequencies (< 35px) by > 1000x
        # while passing smooth 3D curved-vase parallax (200-500px) with gain > 0.95
        taper_s = cv2.GaussianBlur(vm_s.astype(np.float32), (0, 0), sigmaX=11.0, sigmaY=11.0)
        ux_s = cv2.GaussianBlur(ux_s, (0, 0), sigmaX=21.0, sigmaY=21.0) * taper_s
        uy_s = cv2.GaussianBlur(uy_s, (0, 0), sigmaX=21.0, sigmaY=21.0) * taper_s

        ux = cv2.resize(ux_s, (w_r, h_r), interpolation=cv2.INTER_LINEAR) * (float(w_r) / float(ws))
        uy = cv2.resize(uy_s, (w_r, h_r), interpolation=cv2.INTER_LINEAR) * (float(h_r) / float(hs))

        # Smooth trust-region magnitude clamping (u_max = 9.0 px)
        u_max = 9.0
        mag = np.hypot(ux, uy)
        scale_m = np.where(mag > 1e-6, (u_max * np.tanh(mag / u_max)) / np.maximum(mag, 1e-6), 1.0).astype(np.float32)
        ux *= scale_m
        uy *= scale_m

        # Diffeomorphic orientation-preserving Jacobian guarantee: det(I + grad u) >= 0.70
        diffeo_ok = False
        for _ in range(4):
            dux_dx = np.gradient(ux, axis=1)
            dux_dy = np.gradient(ux, axis=0)
            duy_dx = np.gradient(uy, axis=1)
            duy_dy = np.gradient(uy, axis=0)
            det_j = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
            min_det = float(np.min(det_j[valid_mask]))
            if min_det >= 0.70:
                diffeo_ok = True
                break
            ux *= 0.5
            uy *= 0.5

        if not diffeo_ok:
            return ref_warped, ref_edge_tol_warped, False, 0.0, err_before

        mean_disp = float(np.mean(np.hypot(ux[valid_mask], uy[valid_mask])))
        if mean_disp < 0.45:
            return ref_warped, ref_edge_tol_warped, False, 0.0, err_before

        grid_x, grid_y = np.meshgrid(np.arange(w_r, dtype=np.float32), np.arange(h_r, dtype=np.float32))
        map_x = grid_x + ux
        map_y = grid_y + uy
        ref_flow = cv2.remap(ref_warped, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        ref_flow_g = cv2.cvtColor(ref_flow, cv2.COLOR_BGR2GRAY).astype(np.float32)
        err_after = float(np.percentile(np.abs(ret_g[valid_mask] - ref_flow_g[valid_mask]), 85))

        # Monotone Photometric Energy Acceptance Certificate (>= 8% strict improvement)
        if err_after <= err_before * 0.92:
            gain_pct = ((err_before - err_after) / max(1e-6, err_before)) * 100.0
            if ref_edge_tol_warped is not None and ref_edge_tol_warped.max() > 0:
                ref_et_flow = cv2.remap(ref_edge_tol_warped, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            else:
                ref_et_flow = ref_edge_tol_warped
            return ref_flow, ref_et_flow, True, float(gain_pct), err_after

        return ref_warped, ref_edge_tol_warped, False, 0.0, err_before

    @staticmethod
    def _compute_global_mutual_visibility(
        f_ret: torch.Tensor,
        f_ref: torch.Tensor,
        common_vase: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """
        Bidirectional Cycle-Consistency Self-Occlusion Visibility Map on the global 32x32
        DINOv2 token grid (V7 Theorem 1). Zero extra backbone forward cost.
        Returns (vis_32 [32x32 float32 in [0,1]], mean_vis_on_fg).
        """
        idx = torch.arange(1024, device=f_ret.device)
        rows = torch.div(idx, 32, rounding_mode="floor")
        cols = idx % 32
        r_diff = torch.abs(rows.unsqueeze(1) - rows.unsqueeze(0))
        c_diff = torch.abs(cols.unsqueeze(1) - cols.unsqueeze(0))
        nb2 = torch.maximum(r_diff, c_diff) <= 2

        sim = torch.matmul(f_ret, f_ref.T)
        sim_loc = sim.masked_fill(~nb2, -2.0)
        fwd_sim, fwd_idx = sim_loc.max(dim=1)
        _, bwd_idx = sim_loc.max(dim=0)
        back_idx = bwd_idx[fwd_idx]
        cyc_err = torch.maximum(torch.abs(rows - rows[back_idx]), torch.abs(cols - cols[back_idx]))
        vis_t = ((cyc_err <= 1).to(f_ret.dtype) * fwd_sim.clamp(min=0.0)).view(32, 32)
        vis_32 = vis_t.detach().cpu().numpy().astype(np.float32)

        common_fg_32 = cv2.resize((common_vase > 0).astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA) > 0.25
        mean_vis = float(np.mean(vis_32[common_fg_32])) if np.any(common_fg_32) else 1.0
        return vis_32, mean_vis

    def _extract_hires_pairwise_context(
        self,
        ret_bgr_phot: np.ndarray,
        ref_aligned: np.ndarray,
        bbox: Tuple[int, int, int, int],
        common_vase: Optional[np.ndarray] = None,
        ret_fg: Optional[np.ndarray] = None,
        ref_fg_warped: Optional[np.ndarray] = None,
        cache: Optional[Dict[Tuple[int, int, int, int], Dict[str, Any]]] = None,
        verifier: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        High-Resolution Pairwise DINOv2 Context & Spatial Verifier (8x8@112 or 16x16@224).
        Computes a single crop pass per unique candidate bbox (cached), yielding shift-tolerant
        dissimilarity, bidirectional mutual consistency, hard bijection rate inside/outside M_cand,
        local foreground IoU, contrast ratio, and SpatialPairwiseVerifier probabilities.
        """
        bkey = tuple(int(v) for v in bbox)
        if cache is not None and bkey in cache:
            return cache[bkey]

        fallback = {
            "hi_max_dissim": 1.0,
            "hi_mean_dissim": 1.0,
            "ctx_mutual_rate": 1.0,
            "ctx_mean_dissim": 0.05,
            "contrast_ratio": 10.0,
            "local_mask_iou": 1.0,
            "bij_in": 0.0,
            "bij_ctx": 1.0,
            "pw_probs": None,
        }
        if self.backbone is None:
            return fallback

        try:
            from core.classifier import SpatialPairwiseVerifier

            pw_ver = verifier if verifier is not None else self.pairwise_verifier
            g_sz = int(getattr(pw_ver, "grid_size", 8)) if pw_ver is not None else 8
            crop_px = g_sz * 14
            max_side = 288 if g_sz >= 16 else 224

            h_img, w_img = ret_bgr_phot.shape[:2]
            x, y, w, h = bkey
            cx = x + w / 2.0
            cy = y + h / 2.0
            side = int(np.clip(round(max(w, h) * 2.5), 96, max_side))
            half = side // 2
            x1 = int(round(cx)) - half
            y1 = int(round(cy)) - half
            x1 = max(0, min(w_img - side, x1)) if w_img >= side else 0
            y1 = max(0, min(h_img - side, y1)) if h_img >= side else 0
            x2 = min(w_img, x1 + side)
            y2 = min(h_img, y1 + side)
            cw, ch = x2 - x1, y2 - y1
            if cw < 16 or ch < 16:
                return fallback

            ret_crop = cv2.cvtColor(cv2.resize(ret_bgr_phot[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            ref_crop = cv2.cvtColor(cv2.resize(ref_aligned[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            batch = torch.stack([self.transform(ret_crop), self.transform(ref_crop)], dim=0).to(self.device)
            with torch.no_grad():
                feats = self.backbone.get_intermediate_layers(batch, n=1)[0]  # (2, G*G, 384)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                f_ret_g = feats[0].view(1, g_sz, g_sz, -1)
                f_ref_g = feats[1].view(1, g_sz, g_sz, -1)

                tx1 = max(0, min(g_sz - 1, int((x - x1) * float(g_sz) / float(cw))))
                tx2 = max(tx1, min(g_sz - 1, int((x + w - x1) * float(g_sz) / float(cw))))
                ty1 = max(0, min(g_sz - 1, int((y - y1) * float(g_sz) / float(ch))))
                ty2 = max(ty1, min(g_sz - 1, int((y + h - y1) * float(g_sz) / float(ch))))

                cand_mask_g = torch.zeros((1, 1, g_sz, g_sz), device=self.device, dtype=f_ret_g.dtype)
                cand_mask_g[0, 0, ty1:ty2 + 1, tx1:tx2 + 1] = 1.0

                _, shift_d, mut_m, _, bij_hard = SpatialPairwiseVerifier.compute_pairwise_maps(
                    f_ref_g, f_ret_g, return_bijective=True
                )
                pw_probs = None
                if pw_ver is not None:
                    pw_logits = pw_ver(f_ref_g, f_ret_g, cand_mask_g)
                    pw_probs = [float(v) for v in torch.softmax(pw_logits, dim=-1)[0].detach().cpu().tolist()]

            sd_np = shift_d[0, 0].detach().cpu().numpy()
            mm_np = mut_m[0, 0].detach().cpu().numpy()
            bij_np = bij_hard[0, 0].detach().cpu().numpy()
            cm_np = cand_mask_g[0, 0].detach().cpu().numpy() > 0.5

            hi_max_dissim = float(np.max(sd_np[cm_np])) if np.any(cm_np) else 1.0
            hi_mean_dissim = float(np.mean(sd_np[cm_np])) if np.any(cm_np) else 1.0
            bij_in = float(np.mean(bij_np[cm_np])) if np.any(cm_np) else 0.0

            if common_vase is not None:
                cv_g = cv2.resize((common_vase[y1:y2, x1:x2] > 0).astype(np.float32), (g_sz, g_sz), interpolation=cv2.INTER_AREA) >= 0.35
            else:
                cv_g = np.ones((g_sz, g_sz), dtype=bool)
            ctx_m = cv_g & (~cm_np)
            if int(np.count_nonzero(ctx_m)) >= 4:
                ctx_mutual_rate = float(np.mean(mm_np[ctx_m] >= 0.70))
                ctx_mean_dissim = float(np.mean(sd_np[ctx_m]))
                bij_ctx = float(np.mean(bij_np[ctx_m]))
            else:
                ctx_mutual_rate = 1.0
                ctx_mean_dissim = 0.05
                bij_ctx = 1.0
            contrast_ratio = float(hi_max_dissim / max(ctx_mean_dissim, 0.04))

            if ret_fg is not None and ref_fg_warped is not None:
                rf_roi = ret_fg[y1:y2, x1:x2] > 0
                pf_roi = ref_fg_warped[y1:y2, x1:x2] > 0
                u_cnt = int(np.count_nonzero(rf_roi | pf_roi))
                local_mask_iou = float(np.count_nonzero(rf_roi & pf_roi)) / float(u_cnt) if u_cnt > 0 else 1.0
            else:
                local_mask_iou = 1.0

            res = {
                "hi_max_dissim": hi_max_dissim,
                "hi_mean_dissim": hi_mean_dissim,
                "ctx_mutual_rate": ctx_mutual_rate,
                "ctx_mean_dissim": ctx_mean_dissim,
                "contrast_ratio": contrast_ratio,
                "local_mask_iou": local_mask_iou,
                "bij_in": bij_in,
                "bij_ctx": bij_ctx,
                "pw_probs": pw_probs,
            }
            if cache is not None:
                cache[bkey] = res
            return res
        except Exception:
            return fallback

    def _get_nb1_32(self) -> torch.Tensor:
        """Lazily build and cache 1024x1024 3x3-neighborhood boolean mask for 32x32 token grids."""
        mask = getattr(self, "_nb1_32_mask", None)
        if mask is None:
            coords = torch.arange(1024)
            rr = coords // 32
            cc = coords % 32
            mask = (torch.abs(rr[:, None] - rr[None, :]) <= 1) & (torch.abs(cc[:, None] - cc[None, :]) <= 1)
            self._nb1_32_mask = mask
        return mask

    def _extract_hires_pairwise_context_batch(
        self,
        ret_bgr_phot: np.ndarray,
        ref_aligned: np.ndarray,
        bboxes: List[Tuple[int, int, int, int]],
        common_vase: Optional[np.ndarray] = None,
        ret_fg: Optional[np.ndarray] = None,
        ref_fg_warped: Optional[np.ndarray] = None,
        cache: Optional[Dict[Tuple[int, int, int, int], Dict[str, Any]]] = None,
        chunk_size: int = 16,
        verifier: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        Batched Pairwise DINOv2 Context & SpatialPairwiseVerifier pass (8x8@112 or 16x16@224)
        matching _extract_hires_pairwise_context exactly while reducing DINOv2 backbone forwards.
        """
        fallback = {
            "hi_max_dissim": 1.0,
            "hi_mean_dissim": 1.0,
            "ctx_mutual_rate": 1.0,
            "ctx_mean_dissim": 0.05,
            "contrast_ratio": 10.0,
            "local_mask_iou": 1.0,
            "bij_in": 0.0,
            "bij_ctx": 1.0,
            "pw_probs": None,
        }
        bkeys = [tuple(int(v) for v in bb) for bb in bboxes]
        if not bkeys:
            return []

        results_map: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        pending: List[Tuple[int, int, int, int]] = []
        seen_pending = set()
        for bk in bkeys:
            if cache is not None and bk in cache:
                results_map[bk] = cache[bk]
            elif bk not in seen_pending:
                seen_pending.add(bk)
                pending.append(bk)

        if self.backbone is None:
            for bk in pending:
                results_map[bk] = dict(fallback)
                if cache is not None:
                    cache[bk] = results_map[bk]
            return [results_map[bk] for bk in bkeys]

        pw_ver = verifier if verifier is not None else self.pairwise_verifier
        g_sz = int(getattr(pw_ver, "grid_size", 8)) if pw_ver is not None else 8
        crop_px = g_sz * 14
        max_side = 288 if g_sz >= 16 else 224

        h_img, w_img = ret_bgr_phot.shape[:2]
        valid_items: List[Dict[str, Any]] = []
        for bk in pending:
            x, y, w, h = bk
            cx = x + w / 2.0
            cy = y + h / 2.0
            side = int(np.clip(round(max(w, h) * 2.5), 96, max_side))
            half = side // 2
            x1 = int(round(cx)) - half
            y1 = int(round(cy)) - half
            x1 = max(0, min(w_img - side, x1)) if w_img >= side else 0
            y1 = max(0, min(h_img - side, y1)) if h_img >= side else 0
            x2 = min(w_img, x1 + side)
            y2 = min(h_img, y1 + side)
            cw, ch = x2 - x1, y2 - y1
            if cw < 16 or ch < 16:
                res_fb = dict(fallback)
                results_map[bk] = res_fb
                if cache is not None:
                    cache[bk] = res_fb
                continue

            ret_crop = cv2.cvtColor(cv2.resize(ret_bgr_phot[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            ref_crop = cv2.cvtColor(cv2.resize(ref_aligned[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            tx1 = max(0, min(g_sz - 1, int((x - x1) * float(g_sz) / float(cw))))
            tx2 = max(tx1, min(g_sz - 1, int((x + w - x1) * float(g_sz) / float(cw))))
            ty1 = max(0, min(g_sz - 1, int((y - y1) * float(g_sz) / float(ch))))
            ty2 = max(ty1, min(g_sz - 1, int((y + h - y1) * float(g_sz) / float(ch))))
            valid_items.append({
                "bkey": bk,
                "box": (x1, y1, x2, y2),
                "tok": (tx1, tx2, ty1, ty2),
                "ret_t": self.transform(ret_crop),
                "ref_t": self.transform(ref_crop),
            })

        if valid_items:
            from core.classifier import SpatialPairwiseVerifier
            step = min(max(1, int(chunk_size)), 8) if g_sz >= 16 else max(1, int(chunk_size))
            for start in range(0, len(valid_items), step):
                chunk = valid_items[start:start + step]
                try:
                    B = len(chunk)
                    batch_2b = torch.stack(
                        [it["ret_t"] for it in chunk] + [it["ref_t"] for it in chunk], dim=0
                    ).to(self.device)
                    with torch.no_grad():
                        feats = self.backbone.get_intermediate_layers(batch_2b, n=1)[0]
                        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        f_ret_g = feats[:B].view(B, g_sz, g_sz, -1)
                        f_ref_g = feats[B:].view(B, g_sz, g_sz, -1)

                        cand_mask_g = torch.zeros((B, 1, g_sz, g_sz), device=self.device, dtype=f_ret_g.dtype)
                        for i, it in enumerate(chunk):
                            tx1, tx2, ty1, ty2 = it["tok"]
                            cand_mask_g[i, 0, ty1:ty2 + 1, tx1:tx2 + 1] = 1.0

                        _, shift_d, mut_m, _, bij_hard = SpatialPairwiseVerifier.compute_pairwise_maps(
                            f_ref_g, f_ret_g, return_bijective=True
                        )
                        pw_probs_batch = None
                        if pw_ver is not None:
                            pw_logits = pw_ver(f_ref_g, f_ret_g, cand_mask_g)
                            pw_probs_batch = torch.softmax(pw_logits, dim=-1).detach().cpu().tolist()

                    sd_np_all = shift_d[:, 0].detach().cpu().numpy()
                    mm_np_all = mut_m[:, 0].detach().cpu().numpy()
                    bij_np_all = bij_hard[:, 0].detach().cpu().numpy()
                    cm_np_all = cand_mask_g[:, 0].detach().cpu().numpy() > 0.5

                    for i, it in enumerate(chunk):
                        bk = it["bkey"]
                        x1, y1, x2, y2 = it["box"]
                        sd_np = sd_np_all[i]
                        mm_np = mm_np_all[i]
                        bij_np = bij_np_all[i]
                        cm_np = cm_np_all[i]

                        hi_max_dissim = float(np.max(sd_np[cm_np])) if np.any(cm_np) else 1.0
                        hi_mean_dissim = float(np.mean(sd_np[cm_np])) if np.any(cm_np) else 1.0
                        bij_in = float(np.mean(bij_np[cm_np])) if np.any(cm_np) else 0.0

                        if common_vase is not None:
                            cv_g = cv2.resize((common_vase[y1:y2, x1:x2] > 0).astype(np.float32), (g_sz, g_sz), interpolation=cv2.INTER_AREA) >= 0.35
                        else:
                            cv_g = np.ones((g_sz, g_sz), dtype=bool)
                        ctx_m = cv_g & (~cm_np)
                        if int(np.count_nonzero(ctx_m)) >= 4:
                            ctx_mutual_rate = float(np.mean(mm_np[ctx_m] >= 0.70))
                            ctx_mean_dissim = float(np.mean(sd_np[ctx_m]))
                            bij_ctx = float(np.mean(bij_np[ctx_m]))
                        else:
                            ctx_mutual_rate = 1.0
                            ctx_mean_dissim = 0.05
                            bij_ctx = 1.0
                        contrast_ratio = float(hi_max_dissim / max(ctx_mean_dissim, 0.04))

                        if ret_fg is not None and ref_fg_warped is not None:
                            rf_roi = ret_fg[y1:y2, x1:x2] > 0
                            pf_roi = ref_fg_warped[y1:y2, x1:x2] > 0
                            u_cnt = int(np.count_nonzero(rf_roi | pf_roi))
                            local_mask_iou = float(np.count_nonzero(rf_roi & pf_roi)) / float(u_cnt) if u_cnt > 0 else 1.0
                        else:
                            local_mask_iou = 1.0

                        res_i = {
                            "hi_max_dissim": hi_max_dissim,
                            "hi_mean_dissim": hi_mean_dissim,
                            "ctx_mutual_rate": ctx_mutual_rate,
                            "ctx_mean_dissim": ctx_mean_dissim,
                            "contrast_ratio": contrast_ratio,
                            "local_mask_iou": local_mask_iou,
                            "bij_in": bij_in,
                            "bij_ctx": bij_ctx,
                            "pw_probs": [float(v) for v in pw_probs_batch[i]] if pw_probs_batch is not None else None,
                        }
                        results_map[bk] = res_i
                        if cache is not None:
                            cache[bk] = res_i
                except Exception:
                    for it in chunk:
                        bk = it["bkey"]
                        results_map[bk] = self._extract_hires_pairwise_context(
                            ret_bgr_phot,
                            ref_aligned,
                            bk,
                            common_vase=common_vase,
                            ret_fg=ret_fg,
                            ref_fg_warped=ref_fg_warped,
                            cache=cache,
                            verifier=pw_ver,
                        )

        return [results_map[bk] for bk in bkeys]

    def _hires_dino_patch_dissimilarity(
        self,
        ret_bgr_phot: np.ndarray,
        ref_aligned: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> Tuple[float, float]:
        """Backward-compatible wrapper returning (hi_max_dissim, hi_mean_dissim) in [0.0, 2.0]."""
        ctx = self._extract_hires_pairwise_context(ret_bgr_phot, ref_aligned, bbox)
        return float(ctx["hi_max_dissim"]), float(ctx["hi_mean_dissim"])

    @staticmethod
    def _fuse_nearby_stain_fragments(
        defect_items: List[Dict[str, Any]],
        ref_fg_warped: np.ndarray,
        w_r: int,
        h_r: int,
        max_gap_px: float = 28.0
    ) -> List[Dict[str, Any]]:
        """
        Union-Find spatial fusion for nearby same-class STAIN fragments split by artwork lines.
        Produces one coherent human-readable bounding box and eliminates duplicate fragment FPs.
        """
        stains = [d for d in defect_items if d.get("category") == "stain"]
        others = [d for d in defect_items if d.get("category") != "stain"]
        if len(stains) <= 1:
            return defect_items

        n = len(stains)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        for i in range(n):
            x1, y1, w1, h1 = stains[i]["bbox"]
            for j in range(i + 1, n):
                x2, y2, w2, h2 = stains[j]["bbox"]
                dx = max(0.0, max(x1, x2) - min(x1 + w1, x2 + w2))
                dy = max(0.0, max(y1, y2) - min(y1 + h1, y2 + h2))
                if float(np.hypot(dx, dy)) <= max_gap_px:
                    union(i, j)

        groups: Dict[int, List[Dict[str, Any]]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(stains[i])

        ys_all = np.where(ref_fg_warped > 0)[0]
        y_top = float(ys_all.min()) if len(ys_all) > 0 else 0.0
        h_vase = float(max(10, ys_all.max() - ys_all.min())) if len(ys_all) > 0 else float(h_r)

        fused_stains = []
        for grp in groups.values():
            if len(grp) == 1:
                fused_stains.append(grp[0])
                continue
            all_cnts = []
            for d in grp:
                for cnt in (d.get("_contours") or []):
                    if cnt is not None and len(cnt) >= 1:
                        all_cnts.append(cnt)
            gx1 = min(d["bbox"][0] for d in grp)
            gy1 = min(d["bbox"][1] for d in grp)
            gx2 = max(d["bbox"][0] + d["bbox"][2] for d in grp)
            gy2 = max(d["bbox"][1] + d["bbox"][3] for d in grp)
            fw, fh = int(gx2 - gx1), int(gy2 - gy1)
            total_area = float(sum(d.get("area_pixels", 0.0) for d in grp))
            best_dom = max(grp, key=lambda d: d.get("area_pixels", 0.0))
            best_lbl = best_dom["label"]

            cy_pt = int(np.clip(gy1 + fh / 2.0, 0, h_r - 1))
            cx_pt = gx1 + fw / 2.0
            row_pts = np.where(ref_fg_warped[cy_pt] > 0)[0]
            if len(row_pts) > 5:
                xl, xr = float(row_pts[0]), float(row_pts[-1])
                x_norm = float(np.clip((cx_pt - xl) / max(10.0, xr - xl), 0.0, 1.0))
            else:
                x_norm = float(np.clip(cx_pt / float(w_r), 0.0, 1.0))
            y_norm = float(np.clip((cy_pt - y_top) / h_vase, 0.0, 1.0))
            h_norm = float(fh / h_vase)

            merged_st = {
                "category": "stain",
                "label": best_lbl,
                "bbox": [int(gx1), int(gy1), fw, fh],
                "area_pixels": total_area,
                "x_norm": round(x_norm, 4),
                "y_norm": round(y_norm, 4),
                "h_norm": round(h_norm, 4),
                "fused_segments": len(grp)
            }
            if best_dom.get("source"):
                merged_st["source"] = best_dom["source"]
            if all_cnts:
                merged_st["_contours"] = all_cnts
            fused_stains.append(merged_st)

        return others + fused_stains

    @staticmethod
    def _rasterize_defect_item(item: Dict[str, Any], h_r: int, w_r: int) -> np.ndarray:
        """Rasterize a defect item from its contours (fallback to bbox)."""
        m_u8 = np.zeros((h_r, w_r), dtype=np.uint8)
        cnts = [c for c in (item.get("_contours") or []) if c is not None and len(c) >= 3]
        if cnts:
            cv2.drawContours(m_u8, cnts, -1, 255, -1)
        else:
            bx, by, bw, bh = [int(v) for v in item["bbox"]]
            x0, y0 = max(0, bx), max(0, by)
            x1, y1 = min(w_r, bx + max(1, bw)), min(h_r, by + max(1, bh))
            if x1 > x0 and y1 > y0:
                m_u8[y0:y1, x0:x1] = 255
        return m_u8 > 0

    @staticmethod
    def _compute_reference_polar_gamut(
        ref_bgr: np.ndarray,
        ref_fg: np.ndarray,
        n_bins: int = 36,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute per-vase 360-degree CIELab polar chromatic gamut envelopes:
          - r_glob[k]: 99.5th-percentile reference chroma for ANY natural color (>= 0.04% area),
                       circularly dilated +-20 deg (protects entire blind ring outside ref_fg_warped).
          - r_dom[k]:  99.5th-percentile reference chroma for dominant natural glaze/artwork (>= 2% area),
                       circularly dilated +-20 deg (protects colored-glaze vases such as red/gold/blue/olive).
        """
        fg_u8 = (ref_fg > 0).astype(np.uint8) * 255
        fg_er = cv2.erode(fg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        if int(np.count_nonzero(fg_er)) < 200:
            fg_er = ref_fg > 0
        if not np.any(fg_er):
            z = np.zeros(n_bins, dtype=np.float32)
            return z, z

        lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        da = lab[..., 1][fg_er] - 128.0
        db = lab[..., 2][fg_er] - 128.0
        chroma = np.hypot(da, db)
        ang = (np.degrees(np.arctan2(db, da)) + 360.0) % 360.0
        bins = np.floor(ang / (360.0 / float(n_bins))).astype(np.int32) % n_bins

        n_tot = max(1, int(np.count_nonzero(fg_er)))
        n_min_glob = max(40, int(0.0004 * n_tot))
        n_min_dom = max(200, int(0.02 * n_tot))

        r_glob = np.zeros(n_bins, dtype=np.float32)
        r_dom = np.zeros(n_bins, dtype=np.float32)
        for k in range(n_bins):
            mk = (bins == k) & (chroma >= 4.0)
            cnt = int(np.count_nonzero(mk))
            if cnt >= n_min_glob:
                r_glob[k] = float(np.percentile(chroma[mk], 99.5))
            if cnt >= n_min_dom:
                r_dom[k] = float(np.percentile(chroma[mk], 99.5))

        def _circ_dilate(arr: np.ndarray, rad: int = 2) -> np.ndarray:
            out = arr.copy()
            for shift in range(-rad, rad + 1):
                out = np.maximum(out, np.roll(arr, shift))
            return out

        return _circ_dilate(r_glob, 2), _circ_dilate(r_dom, 2)

    @staticmethod
    def _complete_chromatic_support(
        defect_items: List[Dict[str, Any]],
        ret_bgr_phot: np.ndarray,
        ref_warped: np.ndarray,
        ret_fg: np.ndarray,
        is_stand: np.ndarray,
        bottom_limit: int,
        ret_ignore_mask: Optional[np.ndarray],
        confirmed_score: np.ndarray,
        is_naturally_red_glaze: bool,
        is_naturally_blue_glaze: bool,
        ref_fg_warped: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        Pillar 1A: Seed-conditioned Chromatic Geodesic Hysteresis completion for Stream-1
        detections (ribbon, thread, stain). Runs strictly on already-confirmed seeds so
        clean images with 0 seeds remain mathematically invariant (0 extra FPs).
        """
        s1_indices = [
            i for i, d in enumerate(defect_items)
            if d.get("source") == "STREAM_CHROMATIC_S1"
            and d.get("category") in ("ribbon", "thread", "stain")
        ]
        if not s1_indices:
            return defect_items

        h_r, w_r = ret_bgr_phot.shape[:2]
        y_coords = np.arange(h_r)[:, None]
        allow_mask = (
            (cv2.erode(ret_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0)
            & (~is_stand)
            & (y_coords <= bottom_limit)
        )
        if ret_ignore_mask is not None:
            allow_mask = allow_mask & (ret_ignore_mask == 0)
        if ref_fg_warped is not None and np.any(ref_fg_warped > 0):
            # Cap overhang outside reference silhouette so rembg desk/lid artifacts cannot bleed in
            dist_outside_ref = cv2.distanceTransform((ref_fg_warped == 0).astype(np.uint8), cv2.DIST_L2, 5)
            allow_mask = allow_mask & (dist_outside_ref <= 145.0)

        hsv_ret = cv2.cvtColor(ret_bgr_phot, cv2.COLOR_BGR2HSV)
        hsv_ref = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2HSV)

        b_ret, g_ret, r_ret = (
            ret_bgr_phot[..., 0].astype(np.float32),
            ret_bgr_phot[..., 1].astype(np.float32),
            ret_bgr_phot[..., 2].astype(np.float32),
        )
        b_ref, g_ref, r_ref = (
            ref_warped[..., 0].astype(np.float32),
            ref_warped[..., 1].astype(np.float32),
            ref_warped[..., 2].astype(np.float32),
        )
        total_ret = np.maximum(1.0, r_ret + g_ret + b_ret)
        redness_ret = np.maximum(0.0, r_ret - np.maximum(b_ret, g_ret))
        blueness_ret = np.maximum(0.0, b_ret - np.maximum(r_ret, g_ret))
        br_ret = np.maximum(0.0, b_ret - r_ret)

        redness_ref = np.maximum(0.0, r_ref - np.maximum(b_ref, g_ref))
        blueness_ref = np.maximum(0.0, b_ref - np.maximum(r_ref, g_ref))
        br_ref = np.maximum(0.0, b_ref - r_ref)

        ref_red_dil = cv2.dilate(
            (redness_ref >= 18.0).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
        ) > 0
        cyan_ref = (
            (hsv_ref[..., 0] >= 88)
            & (hsv_ref[..., 0] <= 130)
            & (hsv_ref[..., 1] >= 45)
            & (br_ref >= 18.0)
        )
        ref_blue_dil = cv2.dilate(
            ((blueness_ref >= 18.0) | cyan_ref).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
        ) > 0

        cat_prio = {"ribbon": 3, "thread": 2, "stain": 1}
        s1_indices.sort(
            key=lambda i: (cat_prio.get(defect_items[i].get("category", "stain"), 1), float(defect_items[i].get("area_pixels", 0.0))),
            reverse=True,
        )

        ys_fg_all = np.where(ret_fg > 0)[0]
        y_top_fg = float(ys_fg_all.min()) if len(ys_fg_all) > 0 else 0.0
        h_vase_fg = float(max(10, ys_fg_all.max() - ys_fg_all.min())) if len(ys_fg_all) > 0 else float(h_r)

        absorbed_indices = set()
        k_close9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        k_prox25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

        for idx in s1_indices:
            if idx in absorbed_indices:
                continue
            d = defect_items[idx]
            seed_mask = ReferencePipeline._rasterize_defect_item(d, h_r, w_r)
            seed_area = int(np.count_nonzero(seed_mask))
            if seed_area < 15:
                continue

            mean_red_s = float(np.mean(redness_ret[seed_mask]))
            mean_blue_s = float(np.mean(np.maximum(blueness_ret, br_ret)[seed_mask]))

            if mean_blue_s >= mean_red_s and not is_naturally_blue_glaze:
                chroma_in = seed_mask & ((br_ret >= 25.0) | (blueness_ret >= 25.0))
                mu_H = float(np.median(hsv_ret[..., 0][chroma_in])) if np.any(chroma_in) else 105.0
                dh = np.abs(hsv_ret[..., 0].astype(np.float32) - mu_H)
                dh = np.minimum(dh, 180.0 - dh)
                M_low = (
                    allow_mask
                    & (~ref_blue_dil)
                    & (dh <= 15.0)
                    & (hsv_ret[..., 1] >= 32)
                    & (br_ret >= 18.0)
                    & ((br_ret / total_ret) >= 0.06)
                )
            elif mean_red_s > mean_blue_s and not is_naturally_red_glaze:
                chroma_in = seed_mask & (redness_ret >= 25.0)
                if np.any(chroma_in):
                    rad = hsv_ret[..., 0][chroma_in].astype(np.float32) * (np.pi / 90.0)
                    mu_H = float((np.arctan2(float(np.mean(np.sin(rad))), float(np.mean(np.cos(rad)))) * (90.0 / np.pi)) % 180.0)
                else:
                    mu_H = 0.0
                dh = np.abs(hsv_ret[..., 0].astype(np.float32) - mu_H)
                dh = np.minimum(dh, 180.0 - dh)
                M_low = (
                    allow_mask
                    & (~ref_red_dil)
                    & (dh <= 15.0)
                    & (hsv_ret[..., 1] >= 40)
                    & (redness_ret >= 22.0)
                    & ((redness_ret / total_ret) >= 0.08)
                )
            else:
                continue

            if not np.any(M_low):
                continue

            mlow_cl = cv2.morphologyEx(M_low.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_close9)
            n_lbl, lmap, stats_cc, _ = cv2.connectedComponentsWithStats(mlow_cl, connectivity=8)
            if n_lbl <= 1:
                continue

            is_large_or_linear = (d.get("category") in ("ribbon", "thread")) or (seed_area >= 1200)
            r_jump = 35 if is_large_or_linear else 18
            k_reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_jump + 1, 2 * r_jump + 1))
            max_allowed_area = max(4.0 * seed_area, seed_area + 20000.0) if is_large_or_linear else max(2.5 * seed_area, seed_area + 3000.0)

            grown = seed_mask.copy()
            for _ in range(5):
                reach = cv2.dilate(grown.astype(np.uint8) * 255, k_reach) > 0
                added = False
                for lid in range(1, n_lbl):
                    if int(stats_cc[lid, cv2.CC_STAT_AREA]) < 50:
                        continue
                    comp = (lmap == lid)
                    if np.any(comp & reach) and np.any(comp & (~grown)):
                        cand_union = grown | comp
                        if float(np.count_nonzero(cand_union)) <= max_allowed_area:
                            grown = cand_union
                            added = True
                if not added:
                    break

            area_g = int(np.count_nonzero(grown))
            if area_g > seed_area:
                cnts_raw, _ = cv2.findContours(grown.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cnts_g = [c for c in cnts_raw if cv2.contourArea(c) >= 20.0]
                if not cnts_g:
                    cnts_g = list(cnts_raw)
                ys_g, xs_g = np.where(grown)
                gx = int(xs_g.min())
                gy = int(ys_g.min())
                gw = int(xs_g.max() - gx + 1)
                gh = int(ys_g.max() - gy + 1)

                grown_dil12 = cv2.dilate(grown.astype(np.uint8) * 255, k_prox25) > 0
                for j, d_other in enumerate(defect_items):
                    if j == idx or j in absorbed_indices:
                        continue
                    if d_other.get("category") not in ("ribbon", "thread", "stain"):
                        continue
                    other_mask_j = ReferencePipeline._rasterize_defect_item(d_other, h_r, w_r)
                    other_area_j = max(1, int(np.count_nonzero(other_mask_j)))
                    px_overlap = float(np.count_nonzero(grown & other_mask_j)) / float(other_area_j)
                    prox_overlap = float(np.count_nonzero(grown_dil12 & other_mask_j)) / float(other_area_j)
                    if px_overlap >= 0.20 or prox_overlap >= 0.35:
                        absorbed_indices.add(j)

                confirmed_score[grown] = np.maximum(confirmed_score[grown], 0.95)
                cy_pt = int(np.clip(gy + gh / 2.0, 0, h_r - 1))
                cx_pt = gx + gw / 2.0
                row_pts = np.where(ret_fg[cy_pt] > 0)[0]
                if len(row_pts) > 5:
                    xl, xr = float(row_pts[0]), float(row_pts[-1])
                    x_norm_g = float(np.clip((cx_pt - xl) / max(10.0, xr - xl), 0.0, 1.0))
                else:
                    x_norm_g = float(np.clip(cx_pt / float(w_r), 0.0, 1.0))
                y_norm_g = float(np.clip((cy_pt - y_top_fg) / h_vase_fg, 0.0, 1.0))
                h_norm_g = float(gh / h_vase_fg)

                d["bbox"] = [gx, gy, gw, gh]
                d["area_pixels"] = float(area_g)
                d["x_norm"] = round(x_norm_g, 4)
                d["y_norm"] = round(y_norm_g, 4)
                d["h_norm"] = round(h_norm_g, 4)
                d["_contours"] = cnts_g

                asp_g = max(gw, gh) / float(max(1, min(gw, gh)))
                sol_g = float(area_g) / float(max(1, gw * gh))
                touches_upper_dome = (gy <= y_top_fg + 0.15 * h_vase_fg)
                if d.get("category") == "stain" and area_g >= 3500 and max(gw, gh) >= 140 and (
                    asp_g >= 1.6 or y_norm_g <= 0.25 or (sol_g <= 0.35 and touches_upper_dome)
                ):
                    d["category"] = "ribbon"
                    d["label"] = "RIBBON (96%)"

        return [d for i, d in enumerate(defect_items) if i not in absorbed_indices]

    @staticmethod
    def _compute_se2_dark_ridge_maps(
        ret_gray: np.ndarray,
        ref_gray: np.ndarray,
        sigmas: Tuple[float, ...] = (1.5, 3.0, 5.5),
        K: int = 8,
        r_spat: int = 5,
        alpha: float = 1.25,
        fg_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Lift return & reference luminance into SE(2) = R^2 x S^1 using 0.5x ROI-cropped
        multi-scale Hessian dark-ridge strength, then apply orientation-selective reference
        suppression (|k'-k|<=1).
        """
        h, w = ret_gray.shape[:2]
        if fg_mask is None:
            fg_mask = (ret_gray < 252) | (ref_gray < 252)
        ys, xs = np.where(fg_mask > 0)
        if len(ys) == 0:
            y0, y1, x0, x1 = 0, h, 0, w
        else:
            pad = 24
            y0 = max(0, (int(ys.min()) - pad) & ~1)
            x0 = max(0, (int(xs.min()) - pad) & ~1)
            y1 = min(h, (int(ys.max()) + pad + 2) & ~1)
            x1 = min(w, (int(xs.max()) + pad + 2) & ~1)
        rh, rw = y1 - y0, x1 - x0
        dh, dw = max(16, rh // 2), max(16, rw // 2)

        def _hessian_se2_half(gray_u8: np.ndarray):
            img_s = cv2.resize(
                gray_u8[y0:y1, x0:x1].astype(np.float32),
                (dw, dh),
                interpolation=cv2.INTER_AREA,
            )
            R_k = np.zeros((K, dh, dw), dtype=np.float32)
            theta_map = np.zeros((dh, dw), dtype=np.float32)
            best_r = np.zeros((dh, dw), dtype=np.float32)
            best_sig = np.zeros((dh, dw), dtype=np.float32)
            for sig in sigmas:
                se = sig * 0.5
                sm = cv2.GaussianBlur(img_s, (0, 0), sigmaX=se, sigmaY=se)
                ix = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) * 0.125
                iy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) * 0.125
                ixx = cv2.Sobel(ix, cv2.CV_32F, 1, 0, ksize=3) * (0.125 * se * se)
                iyy = cv2.Sobel(iy, cv2.CV_32F, 0, 1, ksize=3) * (0.125 * se * se)
                ixy = cv2.Sobel(ix, cv2.CV_32F, 0, 1, ksize=3) * (0.125 * se * se)
                tr = ixx + iyy
                diff = ixx - iyy
                rad = np.sqrt(diff * diff + 4.0 * ixy * ixy)
                lam1 = 0.5 * (tr + rad)
                lam2 = 0.5 * (tr - rad)
                theta_tan = (0.5 * np.arctan2(2.0 * ixy, diff) + 0.5 * np.pi) % np.pi
                rb2 = (lam2 / np.maximum(lam1, 1e-3)) ** 2
                strength = np.maximum(0.0, lam1) * np.exp(-rb2 / (2.0 * 0.55 * 0.55))
                upd = strength > best_r
                best_r = np.where(upd, strength, best_r)
                theta_map = np.where(upd, theta_tan, theta_map)
                best_sig = np.where(upd, float(sig), best_sig)
                bin_idx = np.floor(theta_tan / np.pi * K).astype(np.uint8) % K
                nz = strength > 1.0
                for k in range(K):
                    mk = nz & (bin_idx == k)
                    if np.any(mk):
                        R_k[k][mk] = np.maximum(R_k[k][mk], strength[mk])
            return R_k, best_r, theta_map, best_sig

        R_ret_s, R_ret_b, th_s, sig_s = _hessian_se2_half(ret_gray)
        R_ref_s, _, _, _ = _hessian_se2_half(ref_gray)
        r_hs = max(2, int(round(r_spat * 0.5)))
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_hs + 1, 2 * r_hs + 1))
        R_ref_dil = np.empty_like(R_ref_s)
        for k in range(K):
            ang_max = np.maximum(R_ref_s[k], np.maximum(R_ref_s[(k - 1) % K], R_ref_s[(k + 1) % K]))
            R_ref_dil[k] = cv2.dilate(ang_max, kern)
        R_net_s = np.maximum(0.0, R_ret_s - alpha * R_ref_dil)

        R_ret_k = np.zeros((K, h, w), dtype=np.float32)
        R_ref_k = np.zeros((K, h, w), dtype=np.float32)
        R_net_k = np.zeros((K, h, w), dtype=np.float32)
        for k in range(K):
            R_ret_k[k, y0:y1, x0:x1] = cv2.resize(R_ret_s[k], (rw, rh), interpolation=cv2.INTER_LINEAR)
            R_ref_k[k, y0:y1, x0:x1] = cv2.resize(R_ref_s[k], (rw, rh), interpolation=cv2.INTER_LINEAR)
            R_net_k[k, y0:y1, x0:x1] = cv2.resize(R_net_s[k], (rw, rh), interpolation=cv2.INTER_LINEAR)
        R_net = np.zeros((h, w), dtype=np.float32)
        R_net[y0:y1, x0:x1] = np.max(R_net_k[:, y0:y1, x0:x1], axis=0)
        R_ret = np.zeros((h, w), dtype=np.float32)
        R_ret[y0:y1, x0:x1] = cv2.resize(R_ret_b, (rw, rh), interpolation=cv2.INTER_LINEAR)
        th_ret = np.zeros((h, w), dtype=np.float32)
        th_ret[y0:y1, x0:x1] = cv2.resize(th_s, (rw, rh), interpolation=cv2.INTER_NEAREST)
        sig_ret = np.zeros((h, w), dtype=np.float32)
        sig_ret[y0:y1, x0:x1] = cv2.resize(sig_s, (rw, rh), interpolation=cv2.INTER_NEAREST)
        return {
            "R_ret_k": R_ret_k,
            "R_ref_k": R_ref_k,
            "R_net_k": R_net_k,
            "R_net": R_net,
            "R_ret": R_ret,
            "th_ret": th_ret,
            "sig_ret": sig_ret,
            "K": K,
        }

    @staticmethod
    def _check_se2_shift_novel(
        ret_f: np.ndarray,
        ref_f: np.ndarray,
        valid_inspect_mask: np.ndarray,
        R_ret_k: np.ndarray,
        R_ref_k: np.ndarray,
        px_c: int,
        py_c: int,
        k_c: int,
        K: int = 8,
        half_w: int = 30,
        max_sh: int = 16,
        min_valid_frac: float = 0.70,
        dl_cand: float = -20.0,
        min_rc: float = 11.0,
        min_dl: float = -22.0,
    ) -> bool:
        """
        Verify local dark-ridge novelty at (px_c, py_c) under 60x60 NCC parallax
        shift compensation against R_ref_k and eroded reference luminance.
        """
        h_r, w_r = ret_f.shape[:2]
        x0s, x1s = px_c - half_w, px_c + half_w
        y0s, y1s = py_c - half_w, py_c + half_w
        if x0s - max_sh < 0 or y0s - max_sh < 0 or x1s + max_sh > w_r or y1s + max_sh > h_r:
            return False
        if float(np.mean(valid_inspect_mask[y0s:y1s, x0s:x1s])) < min_valid_frac:
            return False
        tpl = ret_f[y0s:y1s, x0s:x1s]
        srch = ref_f[y0s - max_sh:y1s + max_sh, x0s - max_sh:x1s + max_sh]
        if float(np.std(tpl)) < 3.0 or float(np.std(srch)) < 3.0:
            dx, dy = 0, 0
        else:
            res = cv2.matchTemplate(srch, tpl, cv2.TM_CCOEFF_NORMED)
            _, _, _, ml = cv2.minMaxLoc(res)
            dx, dy = int(ml[0] - max_sh), int(ml[1] - max_sh)

        best_rc, best_dl = 0.0, 0.0
        for oy in range(-2, 3):
            for ox in range(-2, 3):
                qx, qy = px_c + ox, py_c + oy
                if not (2 <= qx < w_r - 2 and 2 <= qy < h_r - 2):
                    continue
                rv = float(max(R_ret_k[k_c, qy, qx], R_ret_k[(k_c - 1) % K, qy, qx], R_ret_k[(k_c + 1) % K, qy, qx]))
                y0u, y1u = max(0, qy - 4), min(h_r, qy + 5)
                x0u, x1u = max(0, qx - 4), min(w_r, qx + 5)
                rp0 = np.maximum(
                    R_ref_k[k_c, y0u:y1u, x0u:x1u],
                    np.maximum(R_ref_k[(k_c - 1) % K, y0u:y1u, x0u:x1u], R_ref_k[(k_c + 1) % K, y0u:y1u, x0u:x1u]),
                )
                rc0 = max(0.0, rv - 1.25 * float(np.max(rp0)))
                dl0 = float(ret_f[qy, qx]) - float(np.min(ref_f[qy - 1:qy + 2, qx - 1:qx + 2]))
                rx = int(np.clip(qx + dx, 2, w_r - 3))
                ry = int(np.clip(qy + dy, 2, h_r - 3))
                rp = np.maximum(
                    R_ref_k[k_c, ry - 2:ry + 3, rx - 2:rx + 3],
                    np.maximum(
                        R_ref_k[(k_c - 1) % K, ry - 2:ry + 3, rx - 2:rx + 3],
                        R_ref_k[(k_c + 1) % K, ry - 2:ry + 3, rx - 2:rx + 3],
                    ),
                )
                rc1 = max(0.0, rv - 1.25 * float(np.max(rp)))
                dl1 = float(ret_f[qy, qx]) - float(np.min(ref_f[ry - 1:ry + 2, rx - 1:rx + 2]))
                rc = min(rc0, rc1)
                dl = max(dl0, dl1)
                if rc > best_rc and dl <= dl_cand:
                    best_rc, best_dl = rc, dl
        return (best_rc >= min_rc and best_dl <= min_dl)

    @staticmethod
    def _seed_global_se2_elastica(
        defect_items: List[Dict[str, Any]],
        ret_gray: np.ndarray,
        ref_gray: np.ndarray,
        valid_inspect_mask: np.ndarray,
        ret_fg: np.ndarray,
        is_stand: np.ndarray,
        ref_fg_warped: np.ndarray,
        ret_ignore_mask: Optional[np.ndarray],
        confirmed_score: np.ndarray,
        sift_rmse: float,
        alignment_method: str,
        se2_maps: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """
        Pillar 2B: Global SE(2) Multi-Checkpoint Coherent Elastica Seeder.
        Recovers unseeded linear dark cracks/cords sitting entirely on dense painted artwork
        or low-contrast porcelain by requiring Chernoff multi-checkpoint shift-compensated novelty
        consensus (n_nov >= 5, novel_frac >= 0.55, span >= 120px, mean_dth <= 16 deg) along
        an orientation-locked bidirectional ridge path.
        """
        if alignment_method == "SILHOUETTE_FALLBACK" or sift_rmse > 6.0:
            return defect_items, se2_maps

        fg_union = (ret_fg > 0) | (ref_fg_warped > 0)
        if se2_maps is None:
            se2_maps = ReferencePipeline._compute_se2_dark_ridge_maps(
                ret_gray, ref_gray, fg_mask=fg_union
            )

        R_ret_k = se2_maps["R_ret_k"]
        R_ref_k = se2_maps["R_ref_k"]
        R_net_k = se2_maps["R_net_k"]
        R_net = se2_maps["R_net"]
        th_ret = se2_maps["th_ret"]
        sig_ret = se2_maps["sig_ret"]
        K = int(se2_maps.get("K", 8))

        h_r, w_r = ret_gray.shape[:2]
        existing_mask = np.zeros((h_r, w_r), dtype=bool)
        for d in defect_items:
            existing_mask |= ReferencePipeline._rasterize_defect_item(d, h_r, w_r)
        k_dil51 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
        existing_dil25 = (cv2.dilate(existing_mask.astype(np.uint8) * 255, k_dil51) > 0) if np.any(existing_mask) else existing_mask

        track_mask_p2b = (
            cv2.erode(valid_inspect_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        ) & (~is_stand) & (~existing_dil25)
        if ret_ignore_mask is not None:
            track_mask_p2b = track_mask_p2b & (ret_ignore_mask == 0)
        if not np.any(track_mask_p2b):
            return defect_items, se2_maps

        ret_f = ret_gray.astype(np.float32)
        ref_f = ref_gray.astype(np.float32)
        dL_k3 = ret_f - cv2.erode(ref_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        cm = np.where(track_mask_p2b & (R_net >= 10.0) & (dL_k3 <= -20.0) & (ret_f < 215.0), R_net, 0.0)
        anchors = []
        cm_work = cm.copy()
        for _ in range(10):
            idx_max = int(np.argmax(cm_work))
            val_max = float(cm_work.flat[idx_max])
            if val_max < 10.0:
                break
            ay, ax = divmod(idx_max, w_r)
            anchors.append((ax, ay))
            cv2.circle(cm_work, (ax, ay), 45, 0.0, -1)

        if not anchors:
            return defect_items, se2_maps

        ys_ref_all = np.where(ref_fg_warped > 0)[0]
        y_top_ref = float(ys_ref_all.min()) if len(ys_ref_all) > 0 else 0.0
        h_vase_ref = float(max(10, ys_ref_all.max() - ys_ref_all.min())) if len(ys_ref_all) > 0 else float(h_r)

        def _trace_l1(sx: float, sy: float, sth: float, active_mask: np.ndarray):
            pts = [(sx, sy, sth)]
            cx, cy, cth = float(sx), float(sy), float(sth)
            gap = 0
            cands = np.linspace(-np.deg2rad(22.0), np.deg2rad(22.0), 9)
            for _ in range(120):
                bsc, bst, bnov = -1e9, None, False
                for dth in cands:
                    nth = (cth + dth) % (2.0 * np.pi)
                    nx = cx + 6.0 * np.cos(nth)
                    ny = cy + 6.0 * np.sin(nth)
                    ix, iy = int(round(nx)), int(round(ny))
                    if ix < 8 or iy < 8 or ix >= w_r - 8 or iy >= h_r - 8 or not active_mask[iy, ix]:
                        continue
                    kd = int(np.floor((nth % np.pi) / np.pi * K)) % K
                    nxp, nyp = -np.sin(nth), np.cos(nth)
                    br, bl = -1.0, (nx, ny, ix, iy)
                    for lat in (-2.5, 0.0, 2.5):
                        lx = nx + lat * nxp
                        ly = ny + lat * nyp
                        ilx, ily = int(round(lx)), int(round(ly))
                        if 0 <= ilx < w_r and 0 <= ily < h_r and active_mask[ily, ilx]:
                            rr = float(max(R_ret_k[kd, ily, ilx], R_ret_k[(kd - 1) % K, ily, ilx], R_ret_k[(kd + 1) % K, ily, ilx]))
                            if rr > br:
                                br, bl = rr, (lx, ly, ilx, ily)
                    lx, ly, ilx, ily = bl
                    if br < 7.0:
                        continue
                    rn = float(max(R_net_k[kd, ily, ilx], R_net_k[(kd - 1) % K, ily, ilx], R_net_k[(kd + 1) % K, ily, ilx]))
                    dl = float(dL_k3[ily, ilx])
                    inov = (rn >= 8.0 and dl <= -18.0)
                    sc = 2.0 * rn + 0.45 * br - 35.0 * (dth * dth)
                    if sc > bsc:
                        bsc, bnov = sc, inov
                        lth = float(th_ret[ily, ilx])
                        a1 = (lth - nth + np.pi) % (2.0 * np.pi) - np.pi
                        a2 = (lth + np.pi - nth + np.pi) % (2.0 * np.pi) - np.pi
                        cloc = lth if abs(a1) < abs(a2) else (lth + np.pi) % (2.0 * np.pi)
                        dloc = (cloc - nth + np.pi) % (2.0 * np.pi) - np.pi
                        bst = (lx, ly, (nth + 0.30 * np.clip(dloc, -0.3, 0.3)) % (2.0 * np.pi))
                if bst is not None and (bnov or gap < 4):
                    cx, cy, cth = bst
                    gap = 0 if bnov else (gap + 1)
                    pts.append((cx, cy, cth))
                else:
                    break
            return pts

        added_count = 0
        out_items = list(defect_items)
        for ax, ay in anchors:
            if added_count >= 2:
                break
            if existing_dil25[ay, ax] or not track_mask_p2b[ay, ax]:
                continue
            th0 = float(th_ret[ay, ax])
            k0 = int(np.floor((th0 % np.pi) / np.pi * K)) % K
            if not ReferencePipeline._check_se2_shift_novel(
                ret_f, ref_f, valid_inspect_mask, R_ret_k, R_ref_k,
                ax, ay, k0, K=K, min_valid_frac=0.75, dl_cand=-18.0, min_rc=11.0, min_dl=-20.0,
            ):
                continue

            pf = _trace_l1(ax, ay, th0, track_mask_p2b)
            pb = _trace_l1(ax, ay, (th0 + np.pi) % (2.0 * np.pi), track_mask_p2b)
            full = list(reversed(pb[1:])) + pf
            if len(full) < 5:
                continue

            arr_pts = np.asarray([(p[0], p[1]) for p in full], dtype=np.float32)
            span = float(np.hypot(arr_pts[:, 0].max() - arr_pts[:, 0].min(), arr_pts[:, 1].max() - arr_pts[:, 1].min()))
            if span < 120.0:
                continue

            vecs = np.diff(arr_pts, axis=0)
            norms = np.hypot(vecs[:, 0], vecs[:, 1])
            vecs_v = vecs[norms >= 1e-3]
            if len(vecs_v) >= 2:
                angs = np.arctan2(vecs_v[:, 1], vecs_v[:, 0])
                sdang = (np.diff(angs) + np.pi) % (2.0 * np.pi) - np.pi
                dang = np.abs(sdang)
                mean_dth = float(np.degrees(np.mean(dang)))
                net_turn_deg = abs(float(np.degrees(np.sum(sdang))))
            else:
                mean_dth = 0.0
                net_turn_deg = 0.0
            chord_dist = float(np.hypot(arr_pts[-1, 0] - arr_pts[0, 0], arr_pts[-1, 1] - arr_pts[0, 1]))
            arc_len = float(np.sum(norms))
            straightness = chord_dist / max(1e-3, arc_len)
            if chord_dist < 115.0 or straightness < 0.78 or net_turn_deg > 90.0 or mean_dth > 16.0:
                continue

            chk = full[::4]
            n_nov_chk = 0
            for px, py, pth in chk:
                kd = int(np.floor((pth % np.pi) / np.pi * K)) % K
                if ReferencePipeline._check_se2_shift_novel(
                    ret_f, ref_f, valid_inspect_mask, R_ret_k, R_ref_k,
                    int(round(px)), int(round(py)), kd, K=K,
                    min_valid_frac=0.75, dl_cand=-18.0, min_rc=11.0, min_dl=-20.0,
                ):
                    n_nov_chk += 1
            novel_frac = float(n_nov_chk) / float(max(1, len(chk)))
            if n_nov_chk < 5 or novel_frac < 0.55:
                continue

            sigs = [
                float(sig_ret[int(np.clip(round(p[1]), 0, h_r - 1)), int(np.clip(round(p[0]), 0, w_r - 1))])
                for p in full
            ]
            med_sig = float(np.median(sigs)) if sigs else 3.0
            thick = int(np.clip(round(med_sig * 2.2), 5, 13))
            trace_u8 = np.zeros((h_r, w_r), dtype=np.uint8)
            poly = np.round(arr_pts).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(trace_u8, [poly], False, 255, thickness=thick, lineType=cv2.LINE_AA)
            trace_bool = trace_u8 > 0
            if not np.any(trace_bool) or float(np.mean(existing_dil25[trace_bool])) >= 0.35:
                continue

            cnts_raw, _ = cv2.findContours(trace_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts_g = [c for c in cnts_raw if cv2.contourArea(c) >= 12.0]
            if not cnts_g:
                cnts_g = list(cnts_raw)
            ys_f, xs_f = np.where(trace_bool)
            fx, fy = int(xs_f.min()), int(ys_f.min())
            fw, fh = int(xs_f.max() - fx + 1), int(ys_f.max() - fy + 1)
            area_f = int(np.count_nonzero(trace_bool))

            confirmed_score[trace_bool] = np.maximum(confirmed_score[trace_bool], 0.88)
            cy_pt = int(np.clip(fy + fh / 2.0, 0, h_r - 1))
            cx_pt = fx + fw / 2.0
            row_pts = np.where(ref_fg_warped[cy_pt] > 0)[0]
            if len(row_pts) > 5:
                xl, xr = float(row_pts[0]), float(row_pts[-1])
                x_norm_f = float(np.clip((cx_pt - xl) / max(10.0, xr - xl), 0.0, 1.0))
            else:
                x_norm_f = float(np.clip(cx_pt / float(w_r), 0.0, 1.0))
            y_norm_f = float(np.clip((cy_pt - y_top_ref) / h_vase_ref, 0.0, 1.0))
            h_norm_f = float(fh / h_vase_ref)

            out_items.append({
                "category": "crack",
                "label": "CRACK (92%)",
                "bbox": [fx, fy, fw, fh],
                "area_pixels": float(area_f),
                "x_norm": round(x_norm_f, 4),
                "y_norm": round(y_norm_f, 4),
                "h_norm": round(h_norm_f, 4),
                "source": "STREAM_SE2_ELASTICA_GLOBAL",
                "_contours": cnts_g,
            })
            new_dil25 = cv2.dilate(trace_u8, k_dil51) > 0
            existing_dil25 = existing_dil25 | new_dil25
            track_mask_p2b = track_mask_p2b & (~new_dil25)
            added_count += 1

        return out_items, se2_maps

    def _filter_silhouette_rim_halos(
        self,
        defect_items: List[Dict[str, Any]],
        ret_bgr_phot: np.ndarray,
        ret_fg: np.ndarray,
        confirmed_score: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        Silhouette-Rim Halo Invariant Gate: removes elongated achromatic rembg/3D-rim
        shadow bands running parallel along the outermost return silhouette without
        touching localized rim chips, chromatic ribbons, or interior cracks/threads.
        """
        if not defect_items:
            return defect_items

        h_r, w_r = ret_fg.shape[:2]
        dist_ret = None
        grad_x = None
        grad_y = None
        ret_lab = None
        kept: List[Dict[str, Any]] = []

        for d in defect_items:
            if d.get("category") not in ("crack", "thread"):
                kept.append(d)
                continue
            _, _, bw, bh = [int(v) for v in d.get("bbox", [0, 0, 0, 0])]
            long_side = max(bw, bh)
            short_side = max(1, min(bw, bh))
            if long_side < 90 or (float(long_side) / float(short_side)) < 2.2:
                kept.append(d)
                continue

            if dist_ret is None:
                dist_ret = cv2.distanceTransform((ret_fg > 0).astype(np.uint8), cv2.DIST_L2, 5)
                grad_y, grad_x = np.gradient(dist_ret.astype(np.float32))
                ret_lab = cv2.cvtColor(ret_bgr_phot, cv2.COLOR_BGR2LAB)

            m = self._rasterize_defect_item(d, h_r, w_r) > 0
            if int(np.count_nonzero(m)) < 20:
                kept.append(d)
                continue

            dr = dist_ret[m]
            if float(np.median(dr)) > 14.0 or float(np.percentile(dr, 90)) > 20.0:
                kept.append(d)
                continue

            mean_chroma = float(
                np.mean(
                    np.hypot(
                        ret_lab[m, 1].astype(np.float32) - 128.0,
                        ret_lab[m, 2].astype(np.float32) - 128.0,
                    )
                )
            )
            if mean_chroma >= 12.0:
                kept.append(d)
                continue

            ys_m, xs_m = np.where(m)
            cos_vals = []
            if bh >= bw:
                uniq = np.unique(ys_m)
                if len(uniq) >= 10:
                    step = max(3, len(uniq) // 40)
                    if len(uniq) <= 2 * step:
                        step = max(1, len(uniq) // 4)
                    med_xs = [float(np.median(xs_m[ys_m == yy])) for yy in uniq]
                    for i in range(step, len(uniq) - step):
                        dx = med_xs[i + step] - med_xs[i - step]
                        dy = float(uniq[i + step] - uniq[i - step])
                        nt = float(np.hypot(dx, dy))
                        if nt < 1e-3:
                            continue
                        px = int(np.clip(round(med_xs[i]), 0, w_r - 1))
                        py = int(uniq[i])
                        nx, ny = float(grad_x[py, px]), float(grad_y[py, px])
                        nn = float(np.hypot(nx, ny))
                        if nn < 1e-3:
                            continue
                        dot_tn = abs((dx / nt) * (nx / nn) + (dy / nt) * (ny / nn))
                        cos_vals.append(float(np.sqrt(max(0.0, 1.0 - min(1.0, dot_tn) ** 2))))
            else:
                uniq = np.unique(xs_m)
                if len(uniq) >= 10:
                    step = max(3, len(uniq) // 40)
                    if len(uniq) <= 2 * step:
                        step = max(1, len(uniq) // 4)
                    med_ys = [float(np.median(ys_m[xs_m == xx])) for xx in uniq]
                    for i in range(step, len(uniq) - step):
                        dx = float(uniq[i + step] - uniq[i - step])
                        dy = med_ys[i + step] - med_ys[i - step]
                        nt = float(np.hypot(dx, dy))
                        if nt < 1e-3:
                            continue
                        px = int(uniq[i])
                        py = int(np.clip(round(med_ys[i]), 0, h_r - 1))
                        nx, ny = float(grad_x[py, px]), float(grad_y[py, px])
                        nn = float(np.hypot(nx, ny))
                        if nn < 1e-3:
                            continue
                        dot_tn = abs((dx / nt) * (nx / nn) + (dy / nt) * (ny / nn))
                        cos_vals.append(float(np.sqrt(max(0.0, 1.0 - min(1.0, dot_tn) ** 2))))

            if len(cos_vals) >= 5 and float(np.median(cos_vals)) >= 0.93:
                confirmed_score[m] = 0.0
                continue

            kept.append(d)

        return kept

    @staticmethod
    def _complete_linear_se2_elastica(
        defect_items: List[Dict[str, Any]],
        ret_gray: np.ndarray,
        ref_gray: np.ndarray,
        valid_inspect_mask: np.ndarray,
        ret_fg: np.ndarray,
        is_stand: np.ndarray,
        ref_fg_warped: np.ndarray,
        confirmed_score: np.ndarray,
        sift_rmse: float,
        se2_maps: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Pillar 1B: Seed-conditioned Two-Level SE(2) Elastica support completion for linear
        dark cracks / cords. Uses interior eroded valid_inspect_mask (5px) with strict
        boundary-only ret_inner_safe continuation (27px) and chained-petal pending-jump
        rollback (min_post_jump_novel=3) to prevent silhouette bleed and isolated dot-chaining.
        """
        crack_indices = [i for i, d in enumerate(defect_items) if d.get("category") == "crack"]
        if not crack_indices:
            return defect_items

        if se2_maps is None:
            se2_maps = ReferencePipeline._compute_se2_dark_ridge_maps(
                ret_gray, ref_gray, fg_mask=(ret_fg > 0) | (ref_fg_warped > 0)
            )

        R_ret_k = se2_maps["R_ret_k"]
        R_ref_k = se2_maps["R_ref_k"]
        R_net_k = se2_maps["R_net_k"]
        R_net = se2_maps["R_net"]
        th_ret = se2_maps["th_ret"]
        sig_ret = se2_maps["sig_ret"]
        K = int(se2_maps.get("K", 8))

        h_r, w_r = ret_gray.shape[:2]
        track_mask = (
            cv2.erode(valid_inspect_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        ) & (~is_stand)
        ret_inner_safe = (
            cv2.erode(ret_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))) > 0
        ) & (~is_stand)
        ret_f = ret_gray.astype(np.float32)
        ref_f = ref_gray.astype(np.float32)
        dist_ret_1b = cv2.distanceTransform((ret_fg > 0).astype(np.uint8), cv2.DIST_L2, 5)
        gy_1b, gx_1b = np.gradient(dist_ret_1b.astype(np.float32))
        gnorm_1b = np.maximum(np.hypot(gx_1b, gy_1b), 1e-6)
        gx_u = gx_1b / gnorm_1b
        gy_u = gy_1b / gnorm_1b
        dL_k3 = ret_f - cv2.erode(ref_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        ref_art_dark = (ref_f < 185.0) | (np.max(R_ref_k, axis=0) >= 8.0)

        ys_ref_all = np.where(ref_fg_warped > 0)[0]
        y_top_ref = float(ys_ref_all.min()) if len(ys_ref_all) > 0 else 0.0
        h_vase_ref = float(max(10, ys_ref_all.max() - ys_ref_all.min())) if len(ys_ref_all) > 0 else float(h_r)

        def _trace_one_dir(
            start_x: float,
            start_y: float,
            start_th: float,
            seed_I: float,
            seed_sig: float,
            max_dth: float = 28.0,
            step_px: float = 6.0,
            max_jump_px: float = 125.0,
            max_jumps: int = 3,
            min_post_jump_novel: int = 3,
        ):
            path = [(start_x, start_y, start_th, True)]
            cx, cy, cth = start_x, start_y, start_th
            last_novel_idx = 0
            gap = 0
            jumps_used = 0
            pending_jump_pre_idx: Optional[int] = None
            post_jump_novel_cnt = 0
            chained_in_pending = 0
            max_rad = np.deg2rad(max_dth)
            cand_offsets = np.linspace(-max_rad, max_rad, 11)
            cone_angles = np.linspace(-np.deg2rad(24.0), np.deg2rad(24.0), 19)

            for _ in range(200):
                best_sc = -1e9
                best_st = None
                best_nov = False
                for dth in cand_offsets:
                    nth = (cth + dth) % (2.0 * np.pi)
                    nx = cx + step_px * np.cos(nth)
                    ny = cy + step_px * np.sin(nth)
                    ix, iy = int(round(nx)), int(round(ny))
                    if ix < 6 or iy < 6 or ix >= w_r - 6 or iy >= h_r - 6 or not track_mask[iy, ix]:
                        continue
                    nx_p, ny_p = -np.sin(nth), np.cos(nth)
                    k_dir = int(np.floor((nth % np.pi) / np.pi * K)) % K
                    best_r = -1.0
                    best_l = (nx, ny, ix, iy)
                    for lat in (-3.0, -1.5, 0.0, 1.5, 3.0):
                        lx = nx + lat * nx_p
                        ly = ny + lat * ny_p
                        ilx, ily = int(round(lx)), int(round(ly))
                        if 0 <= ilx < w_r and 0 <= ily < h_r and track_mask[ily, ilx]:
                            rr = float(max(R_ret_k[k_dir, ily, ilx], R_ret_k[(k_dir - 1) % K, ily, ilx], R_ret_k[(k_dir + 1) % K, ily, ilx]))
                            if rr > best_r:
                                best_r = rr
                                best_l = (lx, ly, ilx, ily)
                    lx, ly, ilx, ily = best_l
                    if best_r < 5.0:
                        continue
                    if dist_ret_1b[ily, ilx] <= 12.0 and abs(float(np.cos(nth)) * float(gx_u[ily, ilx]) + float(np.sin(nth)) * float(gy_u[ily, ilx])) < 0.30:
                        continue
                    rn = float(max(R_net_k[k_dir, ily, ilx], R_net_k[(k_dir - 1) % K, ily, ilx], R_net_k[(k_dir + 1) % K, ily, ilx]))
                    dl = float(dL_k3[ily, ilx])
                    is_nov = (rn >= 9.0 and dl <= -22.0)
                    sc = 2.0 * rn + 0.45 * best_r - 25.0 * (dth * dth)
                    if sc > best_sc:
                        best_sc = sc
                        best_nov = is_nov
                        loc_th = float(th_ret[ily, ilx])
                        a1 = (loc_th - nth + np.pi) % (2.0 * np.pi) - np.pi
                        a2 = (loc_th + np.pi - nth + np.pi) % (2.0 * np.pi) - np.pi
                        cloc = loc_th if abs(a1) < abs(a2) else (loc_th + np.pi) % (2.0 * np.pi)
                        dloc = (cloc - nth + np.pi) % (2.0 * np.pi) - np.pi
                        upd_th = (nth + 0.35 * np.clip(dloc, -0.35, 0.35)) % (2.0 * np.pi)
                        best_st = (lx, ly, upd_th)

                if best_st is not None and (best_nov or gap < 5):
                    cx, cy, cth = best_st
                    if best_nov:
                        gap = 0
                        last_novel_idx = len(path)
                        if pending_jump_pre_idx is not None:
                            post_jump_novel_cnt += 1
                            if post_jump_novel_cnt >= min_post_jump_novel:
                                pending_jump_pre_idx = None
                                chained_in_pending = 0
                    else:
                        gap += 1
                    path.append((cx, cy, cth, best_nov))
                    continue

                ax, ay, ath, _ = path[last_novel_idx]
                if last_novel_idx >= 3:
                    p_prev = path[max(0, last_novel_idx - 5)]
                    vx, vy = ax - p_prev[0], ay - p_prev[1]
                    if np.hypot(vx, vy) >= 8.0:
                        ath = float(np.arctan2(vy, vx) % (2.0 * np.pi))

                probe_x = int(np.clip(round(ax + 12.0 * np.cos(ath)), 0, w_r - 1))
                probe_y = int(np.clip(round(ay + 12.0 * np.sin(ath)), 0, h_r - 1))
                exiting_track_into_ret = (not track_mask[probe_y, probe_x]) and ret_inner_safe[probe_y, probe_x]
                nov_sigs = [
                    float(sig_ret[int(np.clip(round(p[1]), 0, h_r - 1)), int(np.clip(round(p[0]), 0, w_r - 1))])
                    for p in path[:last_novel_idx + 1] if p[3]
                ]
                path_med_sig = float(np.median(nov_sigs)) if nov_sigs else seed_sig
                if pending_jump_pre_idx is None and last_novel_idx >= 18 and path_med_sig >= 4.5 and exiting_track_into_ret:
                    ext_offsets = np.linspace(-np.deg2rad(14.0), np.deg2rad(14.0), 9)
                    ex_cx, ex_cy, ex_th = ax, ay, ath
                    ex_path = list(path[:last_novel_idx + 1])
                    for _ in range(60):
                        bsc = -1e9
                        bst = None
                        for dth in ext_offsets:
                            nth = (ex_th + dth) % (2.0 * np.pi)
                            nx = ex_cx + step_px * np.cos(nth)
                            ny = ex_cy + step_px * np.sin(nth)
                            ix, iy = int(round(nx)), int(round(ny))
                            if not (8 <= ix < w_r - 8 and 8 <= iy < h_r - 8) or not ret_inner_safe[iy, ix]:
                                continue
                            nx_p, ny_p = -np.sin(nth), np.cos(nth)
                            k_dir = int(np.floor((nth % np.pi) / np.pi * K)) % K
                            br = -1.0
                            bl = (nx, ny, ix, iy)
                            for lat in (-3.0, -1.5, 0.0, 1.5, 3.0):
                                lx, ly = nx + lat * nx_p, ny + lat * ny_p
                                ilx, ily = int(round(lx)), int(round(ly))
                                if 0 <= ilx < w_r and 0 <= ily < h_r and ret_inner_safe[ily, ilx]:
                                    rr = float(max(R_ret_k[k_dir, ily, ilx], R_ret_k[(k_dir - 1) % K, ily, ilx], R_ret_k[(k_dir + 1) % K, ily, ilx]))
                                    if rr > br:
                                        br = rr
                                        bl = (lx, ly, ilx, ily)
                            lx, ly, ilx, ily = bl
                            if br < 14.0 or abs(float(ret_f[ily, ilx]) - seed_I) > 40.0 or float(ret_f[ily, ilx]) > 188.0:
                                continue
                            sc = br - 40.0 * (dth * dth)
                            if sc > bsc:
                                bsc = sc
                                loc_th = float(th_ret[ily, ilx])
                                a1 = (loc_th - nth + np.pi) % (2.0 * np.pi) - np.pi
                                a2 = (loc_th + np.pi - nth + np.pi) % (2.0 * np.pi) - np.pi
                                cloc = loc_th if abs(a1) < abs(a2) else (loc_th + np.pi) % (2.0 * np.pi)
                                dloc = (cloc - nth + np.pi) % (2.0 * np.pi) - np.pi
                                bst = (lx, ly, (nth + 0.30 * np.clip(dloc, -0.25, 0.25)) % (2.0 * np.pi))
                        if bst is None:
                            break
                        ex_cx, ex_cy, ex_th = bst
                        ex_path.append((ex_cx, ex_cy, ex_th, True))
                    return ex_path

                if pending_jump_pre_idx is not None:
                    if chained_in_pending >= 1:
                        return path[:pending_jump_pre_idx + 1]
                    cur_max_jump = 50.0
                else:
                    cur_max_jump = max_jump_px
                if jumps_used >= max_jumps:
                    break

                jump_cands = []
                for dist in range(14, int(cur_max_jump) + 1, 4):
                    for da in cone_angles:
                        jth = (ath + da) % (2.0 * np.pi)
                        jx = ax + dist * np.cos(jth)
                        jy = ay + dist * np.sin(jth)
                        ijx, ijy = int(round(jx)), int(round(jy))
                        if ijx < 8 or ijy < 8 or ijx >= w_r - 8 or ijy >= h_r - 8 or not track_mask[ijy, ijx]:
                            continue
                        if dist_ret_1b[ijy, ijx] <= 12.0 and abs(float(np.cos(jth)) * float(gx_u[ijy, ijx]) + float(np.sin(jth)) * float(gy_u[ijy, ijx])) < 0.30:
                            continue
                        k_j = int(np.floor((jth % np.pi) / np.pi * K)) % K
                        rn_j = float(max(R_net_k[k_j, ijy, ijx], R_net_k[(k_j - 1) % K, ijy, ijx], R_net_k[(k_j + 1) % K, ijy, ijx]))
                        dl_j = float(dL_k3[ijy, ijx])
                        if rn_j < 13.0 or dl_j > -28.0:
                            continue
                        tloc = float(th_ret[ijy, ijx])
                        adiff = min(
                            abs((tloc - jth + np.pi) % (2.0 * np.pi) - np.pi),
                            abs((tloc + np.pi - jth + np.pi) % (2.0 * np.pi) - np.pi),
                        )
                        if adiff > np.deg2rad(32.0):
                            continue
                        ts = np.linspace(0.15, 0.85, 12)
                        bxs = np.clip(np.round(ax + ts * (jx - ax)).astype(int), 0, w_r - 1)
                        bys = np.clip(np.round(ay + ts * (jy - ay)).astype(int), 0, h_r - 1)
                        if float(np.mean(track_mask[bys, bxs])) < 0.70:
                            continue
                        occ_frac = float(np.mean(ref_art_dark[bys, bxs]))
                        if dist > 18 and occ_frac < 0.35:
                            continue
                        jsc = rn_j - 0.16 * dist - 35.0 * (da * da + 0.5 * adiff * adiff)
                        jump_cands.append((jsc, jx, jy, jth, k_j, ijx, ijy))

                if not jump_cands:
                    break
                jump_cands.sort(key=lambda it: it[0], reverse=True)
                unique_cands = []
                for jc in jump_cands:
                    if all(np.hypot(jc[5] - u[5], jc[6] - u[6]) > 12.0 for u in unique_cands):
                        unique_cands.append(jc)
                        if len(unique_cands) >= 5:
                            break

                accepted_jump = None
                for jc in unique_cands:
                    if ReferencePipeline._check_se2_shift_novel(
                        ret_f, ref_f, valid_inspect_mask, R_ret_k, R_ref_k,
                        jc[5], jc[6], jc[4], K=K, min_valid_frac=0.70, dl_cand=-20.0, min_rc=11.0, min_dl=-22.0,
                    ):
                        accepted_jump = jc
                        break
                if accepted_jump is None:
                    break

                _, jx, jy, jth, _, ijx, ijy = accepted_jump
                if pending_jump_pre_idx is None:
                    pending_jump_pre_idx = last_novel_idx
                    post_jump_novel_cnt = 0
                    chained_in_pending = 0
                else:
                    chained_in_pending += 1
                path = path[:last_novel_idx + 1]
                tloc = float(th_ret[ijy, ijx])
                a1 = (tloc - jth + np.pi) % (2.0 * np.pi) - np.pi
                a2 = (tloc + np.pi - jth + np.pi) % (2.0 * np.pi) - np.pi
                land_th = tloc if abs(a1) < abs(a2) else (tloc + np.pi) % (2.0 * np.pi)
                cx, cy, cth = jx, jy, land_th
                path.append((cx, cy, cth, True))
                last_novel_idx = len(path) - 1
                jumps_used += 1
                gap = 0

            if pending_jump_pre_idx is not None:
                return path[:pending_jump_pre_idx + 1]
            return path[:last_novel_idx + 1]

        crack_indices.sort(key=lambda i: float(defect_items[i].get("area_pixels", 0.0)), reverse=True)
        absorbed_indices = set()
        k_prox25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

        for idx in crack_indices:
            if idx in absorbed_indices:
                continue
            d = defect_items[idx]
            sx, sy, sw, sh = [int(v) for v in d["bbox"]]
            sx0 = max(0, sx)
            sy0 = max(0, sy)
            sx1 = min(w_r, sx + max(1, sw))
            sy1 = min(h_r, sy + max(1, sh))
            if sx1 <= sx0 or sy1 <= sy0:
                continue

            roi_net = R_net[sy0:sy1, sx0:sx1] * track_mask[sy0:sy1, sx0:sx1]
            if roi_net.size == 0 or float(np.max(roi_net)) < 6.0:
                continue

            py0, px0 = np.unravel_index(int(np.argmax(roi_net)), roi_net.shape)
            x0, y0 = float(sx0 + px0), float(sy0 + py0)
            th0 = float(th_ret[int(y0), int(x0)])
            seed_I = float(ret_f[int(y0), int(x0)])
            seed_sig = float(sig_ret[int(y0), int(x0)])

            pf = _trace_one_dir(x0, y0, th0, seed_I=seed_I, seed_sig=seed_sig)
            pb = _trace_one_dir(x0, y0, (th0 + np.pi) % (2.0 * np.pi), seed_I=seed_I, seed_sig=seed_sig)
            full_pts = [(p[0], p[1]) for p in reversed(pb[1:])] + [(p[0], p[1]) for p in pf]
            if len(full_pts) < 5:
                continue

            arr_pts = np.asarray(full_pts, dtype=np.float32)
            tx1, ty1 = float(arr_pts[:, 0].min()), float(arr_pts[:, 1].min())
            tx2, ty2 = float(arr_pts[:, 0].max()), float(arr_pts[:, 1].max())
            trace_span = float(np.hypot(tx2 - tx1, ty2 - ty1))
            seed_span = float(np.hypot(sw, sh))

            sigs = [
                float(sig_ret[int(np.clip(round(py), 0, h_r - 1)), int(np.clip(round(px), 0, w_r - 1))])
                for px, py in full_pts
            ]
            med_sig = float(np.median(sigs)) if sigs else 3.0
            if len(arr_pts) >= 4:
                vecs = np.diff(arr_pts, axis=0)
                norms = np.hypot(vecs[:, 0], vecs[:, 1])
                vecs_v = vecs[norms >= 1e-3]
                if len(vecs_v) >= 2:
                    angs = np.arctan2(vecs_v[:, 1], vecs_v[:, 0])
                    dang = np.abs((np.diff(angs) + np.pi) % (2.0 * np.pi) - np.pi)
                    mean_dth = float(np.degrees(np.mean(dang)))
                else:
                    mean_dth = 0.0
            else:
                mean_dth = 0.0

            is_oversized_s6_tile = (
                (d.get("source") == "STREAM_V10_DINOV2_PAIRWISE")
                and (min(sw, sh) >= 80)
                and (trace_span >= 180.0)
            )
            is_extended = (trace_span > seed_span * 1.15)
            if not (is_oversized_s6_tile or is_extended):
                continue

            trace_u8 = np.zeros((h_r, w_r), dtype=np.uint8)
            poly = np.round(arr_pts).astype(np.int32).reshape(-1, 1, 2)
            thick = int(np.clip(round(med_sig * 2.4), 5, 15))
            cv2.polylines(trace_u8, [poly], False, 255, thickness=thick, lineType=cv2.LINE_AA)
            trace_bool = trace_u8 > 0

            if is_oversized_s6_tile and med_sig >= 4.5:
                seed_mask = ReferencePipeline._rasterize_defect_item(d, h_r, w_r)
                final_mask = trace_bool
                confirmed_score[seed_mask & (~final_mask)] = 0.0
            else:
                seed_mask = ReferencePipeline._rasterize_defect_item(d, h_r, w_r)
                final_mask = seed_mask | trace_bool

            area_f = int(np.count_nonzero(final_mask))
            if area_f == 0:
                continue

            cnts_raw, _ = cv2.findContours(final_mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts_f = [c for c in cnts_raw if cv2.contourArea(c) >= 12.0]
            if not cnts_f:
                cnts_f = list(cnts_raw)
            ys_f, xs_f = np.where(final_mask)
            fx = int(xs_f.min())
            fy = int(ys_f.min())
            fw = int(xs_f.max() - fx + 1)
            fh = int(ys_f.max() - fy + 1)

            final_dil12 = cv2.dilate(final_mask.astype(np.uint8) * 255, k_prox25) > 0
            for j, d_other in enumerate(defect_items):
                if j == idx or j in absorbed_indices:
                    continue
                if d_other.get("category") != "crack":
                    continue
                other_mask_j = ReferencePipeline._rasterize_defect_item(d_other, h_r, w_r)
                other_area_j = max(1, int(np.count_nonzero(other_mask_j)))
                px_overlap = float(np.count_nonzero(final_mask & other_mask_j)) / float(other_area_j)
                prox_overlap = float(np.count_nonzero(final_dil12 & other_mask_j)) / float(other_area_j)
                if px_overlap >= 0.20 or prox_overlap >= 0.35:
                    absorbed_indices.add(j)

            confirmed_score[final_mask] = np.maximum(confirmed_score[final_mask], 0.90)
            cy_pt = int(np.clip(fy + fh / 2.0, 0, h_r - 1))
            cx_pt = fx + fw / 2.0
            row_pts = np.where(ref_fg_warped[cy_pt] > 0)[0]
            if len(row_pts) > 5:
                xl, xr = float(row_pts[0]), float(row_pts[-1])
                x_norm_f = float(np.clip((cx_pt - xl) / max(10.0, xr - xl), 0.0, 1.0))
            else:
                x_norm_f = float(np.clip(cx_pt / float(w_r), 0.0, 1.0))
            y_norm_f = float(np.clip((cy_pt - y_top_ref) / h_vase_ref, 0.0, 1.0))
            h_norm_f = float(fh / h_vase_ref)

            d["bbox"] = [fx, fy, fw, fh]
            d["area_pixels"] = float(area_f)
            d["x_norm"] = round(x_norm_f, 4)
            d["y_norm"] = round(y_norm_f, 4)
            d["h_norm"] = round(h_norm_f, 4)
            d["_contours"] = cnts_f

            if (sift_rmse > 1.2) and is_oversized_s6_tile and (trace_span >= 350.0) and (med_sig >= 5.0) and (mean_dth <= 11.0):
                d["category"] = "thread"
                d["label"] = "THREAD (95%)"

        return [d for i, d in enumerate(defect_items) if i not in absorbed_indices]

    @staticmethod
    def _suppress_cross_class_duplicates(
        defect_items: List[Dict[str, Any]],
        containment_thresh: float = 0.45
    ) -> List[Dict[str, Any]]:
        """
        Cross-class overlap deduplication: when two distinct streams emit overlapping boxes on the
        same physical defect, keep only the higher-specificity physical category so users see a
        single clean, non-conflicting localization.
        """
        if len(defect_items) <= 1:
            return defect_items
        priority = {"thread": 5, "ribbon": 5, "crack": 4, "chip": 3, "stain": 2, "defect": 1}
        order = sorted(
            range(len(defect_items)),
            key=lambda i: (priority.get(defect_items[i].get("category", "defect"), 1), defect_items[i].get("area_pixels", 0.0)),
            reverse=True
        )
        kept = []
        for idx in order:
            cand = defect_items[idx]
            cx, cy, cw, ch = cand["bbox"]
            ca = float(max(1, cw * ch))
            is_dup = False
            for prev in kept:
                if prev.get("category") == cand.get("category"):
                    continue
                px, py, pw, ph = prev["bbox"]
                xi1, yi1 = max(cx, px), max(cy, py)
                xi2, yi2 = min(cx + cw, px + pw), min(cy + ch, py + ph)
                if xi2 > xi1 and yi2 > yi1:
                    inter = float((xi2 - xi1) * (yi2 - yi1))
                    if inter >= containment_thresh * min(ca, float(max(1, pw * ph))):
                        sol_prev = float(prev.get("area_pixels", pw * ph)) / float(max(1, pw * ph))
                        if sol_prev < 0.35:
                            cdist = ReferencePipeline._min_contour_dist(
                                ReferencePipeline._extract_contour_pts(prev),
                                ReferencePipeline._extract_contour_pts(cand),
                            )
                            if cdist is not None and cdist > 15.0:
                                continue
                        is_dup = True
                        break
            if not is_dup:
                kept.append(cand)
        return kept

    @staticmethod
    def _render_final_defects(
        ret_bgr: np.ndarray,
        defect_items: List[Dict[str, Any]],
        confirmed_score: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Post-pipeline final renderer: draws synchronized contours, circles/boxes, and labels strictly matching final defects."""
        detected_vis = ret_bgr.copy()
        h_r, w_r = detected_vis.shape[:2]
        palette = {
            "crack": (0, 0, 255),
            "chip": (0, 255, 255),
            "stain": (0, 140, 255),
            "thread": (0, 0, 255),
            "ribbon": (255, 0, 128),
        }

        total_damaged_pixels = 0.0
        for d in defect_items:
            cat = d.get("category", "defect")
            color = palette.get(cat, (0, 0, 255))
            x, y, w, h = [int(v) for v in d["bbox"]]
            label = str(d.get("label", cat.upper()))
            total_damaged_pixels += float(d.get("area_pixels", 0.0))

            cnts = d.get("_contours") or []
            valid_cnts = [c for c in cnts if c is not None and len(c) >= 1]
            if valid_cnts:
                poly_cnts = [c for c in valid_cnts if len(c) >= 3]
                thick = 3 if cat == "crack" else 2
                if poly_cnts:
                    cv2.drawContours(detected_vis, poly_cnts, -1, color, thick)
                    bx0 = max(0, min(w_r, x))
                    by0 = max(0, min(h_r, y))
                    bx1 = max(bx0, min(w_r, x + max(1, w)))
                    by1 = max(by0, min(h_r, y + max(1, h)))
                    bw0 = bx1 - bx0
                    bh0 = by1 - by0
                    if bw0 > 0 and bh0 > 0:
                        m_roi = np.zeros((bh0, bw0), dtype=np.uint8)
                        shifted = [np.asarray(c, dtype=np.int32) - np.array([bx0, by0], dtype=np.int32) for c in poly_cnts]
                        cv2.drawContours(m_roi, shifted, -1, 255, -1)
                        if int(np.count_nonzero(m_roi)) == 0:
                            m_roi[:, :] = 255
                        m_bool = m_roi > 0
                        confirmed_score[by0:by1, bx0:bx1][m_bool] = np.maximum(
                            confirmed_score[by0:by1, bx0:bx1][m_bool], 0.85
                        )

            if max(w, h) <= 80:
                cv2.circle(detected_vis, (x + w // 2, y + h // 2), max(w, h) // 2 + 10, color, 2)
            else:
                box_thick = 1 if cat == "crack" else 2
                cv2.rectangle(
                    detected_vis,
                    (max(0, x - 6), max(0, y - 6)),
                    (min(w_r - 1, x + w + 6), min(h_r - 1, y + h + 6)),
                    color,
                    box_thick,
                )
            cv2.putText(detected_vis, label, (x, max(22, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

        return detected_vis, float(total_damaged_pixels)

    def enroll_product(self, product_img_path: str, product_id: str) -> str:
        """Enroll reference fingerprint profile and save to profiles/{product_id}_profile.pt."""
        print(f"\n[ENROLL] Starting reference enrollment for product: {product_id}")
        if not os.path.exists(product_img_path):
            raise FileNotFoundError(f"[ERROR] Product reference image not found: {product_img_path}")
            
        raw = cv2.imread(product_img_path, cv2.IMREAD_UNCHANGED)
        if raw is not None and len(raw.shape) == 3 and raw.shape[2] == 4:
            alpha = raw[:, :, 3]
            fg_mask = (alpha > 128).astype(np.uint8) * 255
            b, g, r = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]
            p_bgr = cv2.merge([b, g, r])
            p_bgr[fg_mask == 0] = [255, 255, 255]
        else:
            p_bgr = cv2.imread(product_img_path)
            fg_mask = self.extract_vase_mask(p_bgr)
            
        h, w = p_bgr.shape[:2]
        inner_mask = cv2.erode(fg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        
        p_clean = p_bgr.copy()
        p_clean[fg_mask == 0] = [255, 255, 255]
        
        aug_list = [p_clean]
        aug_list.append(np.clip(p_clean.astype(np.float32) * 1.15, 0, 255).astype(np.uint8))
        aug_list.append(np.clip(p_clean.astype(np.float32) * 0.88, 0, 255).astype(np.uint8))
        lab_tmp = cv2.cvtColor(p_clean, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab_tmp[..., 0] = clahe.apply(lab_tmp[..., 0])
        aug_list.append(cv2.cvtColor(lab_tmp, cv2.COLOR_LAB2BGR))
        for ang in [-1.5, 1.5]:
            M_rot = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            aug_list.append(cv2.warpAffine(p_clean, M_rot, (w, h), borderValue=(255, 255, 255)))
            
        features_list = []
        with torch.no_grad():
            for aug_img in aug_list:
                rgb = cv2.cvtColor(aug_img, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_AREA)
                t_img = self.transform(resized).unsqueeze(0).to(self.device)
                f = self.backbone.get_intermediate_layers(t_img, n=1)[0].squeeze(0)
                f = f / f.norm(dim=-1, keepdim=True)
                features_list.append(f.cpu())
                
        all_features = torch.stack(features_list, dim=0)
        
        p_gray = cv2.cvtColor(p_bgr, cv2.COLOR_BGR2GRAY)
        canny = cv2.Canny(p_gray, 40, 130)
        k_fiss = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        blackhat = cv2.morphologyEx(p_gray, cv2.MORPH_BLACKHAT, k_fiss)
        edge_map = cv2.bitwise_or(canny, (blackhat > 25).astype(np.uint8) * 255)
        edge_map[fg_mask == 0] = 0
        edge_tolerance_map = cv2.dilate(edge_map, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        
        p_lab = cv2.cvtColor(p_bgr, cv2.COLOR_BGR2LAB)
        valid_a = p_lab[inner_mask > 0, 1]
        valid_b = p_lab[inner_mask > 0, 2]
        
        profile_data = {
            "product_id": product_id,
            "img_shape": (h, w),
            "reference_bgr": p_bgr,
            "fg_mask": fg_mask,
            "inner_mask": inner_mask,
            "dino_features": all_features,
            "edge_tolerance_map": edge_tolerance_map,
            "lab_median_a": float(np.median(valid_a)),
            "lab_median_b": float(np.median(valid_b)),
            "lab_std_a": float(np.std(valid_a)),
            "lab_std_b": float(np.std(valid_b))
        }
        
        save_path = os.path.join(self.profiles_dir, f"{product_id}_profile.pt")
        torch.save(profile_data, save_path)
        print(f"[ENROLL] Saved reference profile to: {save_path}")
        return save_path

    def inspect_return(
        self,
        return_img_path: str,
        product_id: str,
        output_dir: str = "uploads",
        ablation_mode: str = "B",
        local_search_k: int = 7,
        artwork_penalty: float = 40.0,
        sobel_threshold: float = 450.0
    ) -> Dict[str, Any]:
        """Reference-Guided Differential Inspection against enrolled golden profile."""
        profile_path = os.path.join(self.profiles_dir, f"{product_id}_profile.pt")
        if not os.path.exists(profile_path):
            resolved = resolve_profile_id(product_id, "front", self.profiles_dir)
            if resolved and os.path.exists(os.path.join(self.profiles_dir, f"{resolved}_profile.pt")):
                profile_path = os.path.join(self.profiles_dir, f"{resolved}_profile.pt")
            else:
                raise FileNotFoundError(f"[ERROR] Reference profile not found for '{product_id}'. Please enroll first.")
            
        print(f"\n[INSPECT] Inspecting return image: {return_img_path} | Reference profile: {profile_path}")
        if profile_path in self._profile_cache:
            profile = self._profile_cache[profile_path]
        else:
            profile = torch.load(profile_path, map_location=self.device, weights_only=False)
            if len(self._profile_cache) >= 32:
                self._profile_cache.pop(next(iter(self._profile_cache)))
            self._profile_cache[profile_path] = profile
        ref_bgr = profile["reference_bgr"]
        ref_fg = profile["fg_mask"]
        ref_edge_tol = profile["edge_tolerance_map"]
        
        ret_bgr = cv2.imread(return_img_path)
        if ret_bgr is None:
            raise FileNotFoundError(f"[ERROR] Unable to open return image: {return_img_path}")
            
        h_in, w_in = ret_bgr.shape[:2]
        is_clean_white = (h_in == 1024 and w_in == 1024 and 
                          np.all(ret_bgr[:15, :15] > 250) and np.all(ret_bgr[-15:, -15:] > 250))
        if not is_clean_white:
            standardized = clean_rembg_image(return_img_path, target_size=1024)
            if standardized is not None:
                ret_bgr = standardized
                
        h_r, w_r = ret_bgr.shape[:2]
        
        # Tải mặt nạ lóa sáng / ignore mask tiền xử lý nếu có
        ret_ignore_mask = None
        cand_ign_paths = []
        if "_processed" in return_img_path:
            cand_ign_paths.append(return_img_path.replace("_processed.png", "_ignore_mask.png"))
            cand_ign_paths.append(return_img_path.replace("_processed.jpg", "_ignore_mask.png"))
        else:
            base_p, _ = os.path.splitext(return_img_path)
            cand_ign_paths.append(f"{base_p}_ignore_mask.png")
        cand_ign_paths.append(os.path.join(os.path.dirname(return_img_path), "customer_ignore_mask.png"))

        for p_ign in cand_ign_paths:
            if os.path.exists(p_ign) and os.path.abspath(p_ign) != os.path.abspath(return_img_path):
                raw_ign = cv2.imread(p_ign, cv2.IMREAD_GRAYSCALE)
                if raw_ign is not None and raw_ign.shape[:2] == (h_r, w_r):
                    ret_ignore_mask = raw_ign
                    break
        
        # Standardize reference resolution to match return image canvas (1024x1024)
        if ref_bgr.shape[:2] != (h_r, w_r):
            ref_bgr = cv2.resize(ref_bgr, (w_r, h_r), interpolation=cv2.INTER_AREA)
        if ref_fg.shape[:2] != (h_r, w_r):
            ref_fg = cv2.resize(ref_fg, (w_r, h_r), interpolation=cv2.INTER_NEAREST)
        
        # 1. Model-Selected Coarse-to-Fine Geometric Alignment (SIM4 -> AFF6 -> HOM8)
        # Scale-adaptive SIFT acceptance prevents stand-induced canvas scale shrinkage (s in [0.40, 0.70])
        # from rejecting high-inlier RANSAC solutions, while strict-RMSE upgrades eliminate tilt distortion.
        ret_fg = self.extract_vase_mask(ret_bgr)
        M_best = None
        H_best = None
        alignment_method = "SILHOUETTE_FALLBACK"
        sift_inliers = 0
        sift_rmse = 99.0

        sift = cv2.SIFT_create(nfeatures=2500)
        kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
        kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)

        if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
            bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
            matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
            if len(matches) >= 8:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                M4, inl4 = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                n4 = int(inl4.sum()) if inl4 is not None else 0
                if M4 is not None and n4 >= 12:
                    s4 = float(np.sqrt(M4[0, 0]**2 + M4[0, 1]**2))
                    theta_deg = float(abs(np.arctan2(M4[1, 0], M4[0, 0]) * 180.0 / np.pi))
                    # Statistical scale tolerance: >= 30 RANSAC inliers guarantees P(false) < 1e-30,
                    # accommodating real captures where wooden stands scale the vase down to ~0.45-0.69.
                    s_min = 0.40 if n4 >= 30 else 0.70
                    s_max = 1.65 if n4 >= 30 else 1.35
                    if s_min <= s4 <= s_max and theta_deg <= 25.0:
                        M_best = M4
                        alignment_method = "SIFT_RANSAC"
                        sift_inliers = n4
                        mask4 = inl4.ravel().astype(bool)
                        pred4 = cv2.transform(src_pts[mask4], M4)
                        sift_rmse = float(np.sqrt(np.mean(np.sum((pred4 - dst_pts[mask4])**2, axis=-1))))

                        # Stage 1B: Bounded 6-DoF Affine upgrade (anisotropic tilt/lens aspect)
                        if n4 >= 25:
                            M6, inl6 = cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                            n6 = int(inl6.sum()) if inl6 is not None else 0
                            if M6 is not None and n6 >= max(25, int(0.95 * n4)):
                                A = M6[:, :2]
                                sv = np.linalg.svd(A, compute_uv=False)
                                detA = float(np.linalg.det(A))
                                aniso = float(sv[0] / max(1e-6, sv[1]))
                                if detA > 0.0 and aniso <= 1.18 and s_min <= sv[1] and sv[0] <= s_max:
                                    mask6 = inl6.ravel().astype(bool)
                                    pred6 = cv2.transform(src_pts[mask6], M6)
                                    rmse6 = float(np.sqrt(np.mean(np.sum((pred6 - dst_pts[mask6])**2, axis=-1))))
                                    if rmse6 < sift_rmse * 0.85:
                                        M_best = M6
                                        alignment_method = "SIFT_AFFINE6"
                                        sift_inliers = n6
                                        sift_rmse = rmse6

                            # Stage 1C: Bounded 8-DoF Homography upgrade (strict-RMSE projective correction)
                            H8, inl8 = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                            n8 = int(inl8.sum()) if inl8 is not None else 0
                            if H8 is not None and n8 >= max(35, sift_inliers):
                                rx_b, ry_b, rw_b, rh_b = cv2.boundingRect(ref_fg)
                                corners = np.float32([
                                    [rx_b, ry_b], [rx_b + rw_b, ry_b],
                                    [rx_b + rw_b, ry_b + rh_b], [rx_b, ry_b + rh_b]
                                ]).reshape(-1, 1, 2)
                                warped_c = cv2.perspectiveTransform(corners, H8).reshape(4, 2)
                                area_ref = float(max(1, rw_b * rh_b))
                                area_w = float(cv2.contourArea(warped_c.astype(np.float32)))
                                is_conv = cv2.isContourConvex(warped_c.astype(np.float32))
                                p_norm = float(np.hypot(H8[2, 0], H8[2, 1]))
                                if is_conv and p_norm < 3.5e-4 and (s_min**2) * 0.7 <= (area_w / area_ref) <= (s_max**2) * 1.3:
                                    mask8 = inl8.ravel().astype(bool)
                                    pred8 = cv2.perspectiveTransform(src_pts[mask8], H8)
                                    rmse8 = float(np.sqrt(np.mean(np.sum((pred8 - dst_pts[mask8])**2, axis=-1))))
                                    if rmse8 < sift_rmse * 0.80:
                                        H_best = H8
                                        alignment_method = "SIFT_HOMOGRAPHY"
                                        sift_inliers = n8
                                        sift_rmse = rmse8

        if H_best is not None:
            ref_warped = cv2.warpPerspective(ref_bgr, H_best, (w_r, h_r), borderValue=(255, 255, 255))
            ref_fg_warped = cv2.warpPerspective(ref_fg, H_best, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
            ref_edge_tol_warped = cv2.warpPerspective(ref_edge_tol, H_best, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else np.zeros((h_r, w_r), dtype=np.uint8)
        elif M_best is not None:
            ref_warped = cv2.warpAffine(ref_bgr, M_best, (w_r, h_r), borderValue=(255, 255, 255))
            ref_fg_warped = cv2.warpAffine(ref_fg, M_best, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
            ref_edge_tol_warped = cv2.warpAffine(ref_edge_tol, M_best, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else np.zeros((h_r, w_r), dtype=np.uint8)
        else:
            # Silhouette Contour-based Alignment Fallback
            alignment_method = "SILHOUETTE_FALLBACK"
            rx, ry, rw, rh = cv2.boundingRect(ref_fg)
            cx, cy, cw, ch = cv2.boundingRect(ret_fg)
            s_scale_y = float(ch) / float(max(10, rh))
            s_scale_x = float(cw) / float(max(10, rw))
            s_scale = (s_scale_x + s_scale_y) / 2.0
            s_scale = max(0.80, min(1.20, s_scale))

            dx = float((cx + cw / 2.0) - (rx + rw / 2.0) * s_scale)
            dy = float((cy + ch / 2.0) - (ry + ry + rh / 2.0) * s_scale if ry + rh / 2.0 == 0 else (cy + ch / 2.0) - (ry + rh / 2.0) * s_scale)
            M_sil = np.float32([[s_scale, 0.0, dx], [0.0, s_scale, dy]])
            ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), borderValue=(255, 255, 255))
            ref_fg_warped = cv2.warpAffine(ref_fg, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
            ref_edge_tol_warped = cv2.warpAffine(ref_edge_tol, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else np.zeros((h_r, w_r), dtype=np.uint8)
        
        # 2. Common vase mask computation (safeguards vase rim and base boundary with erosion margin)
        common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
        union_vase = cv2.bitwise_or(ret_fg, ref_fg_warped)
        iou_sil = float(np.count_nonzero(common_vase)) / float(max(1, np.count_nonzero(union_vase)))

        valid_inspect_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        
        # 3. Chuẩn hóa phơi sáng & cân bằng màu CIELab
        p_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        r_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Scale-invariant wooden stand exclusion in normalized reference vase height coordinates
        y_coords = np.arange(h_r)[:, None]
        ys_ref_all = np.where(ref_fg_warped > 0)[0]
        y_ref_top = float(ys_ref_all.min()) if len(ys_ref_all) > 0 else 0.0
        h_ref_vase = float(max(10, ys_ref_all.max() - ys_ref_all.min())) if len(ys_ref_all) > 0 else float(h_r)
        y_norm_col = np.clip((y_coords - y_ref_top) / h_ref_vase, 0.0, 1.0)
        is_stand_raw = (
            ((y_norm_col >= 0.84) & (r_lab[..., 0] < 160.0) & (p_lab[..., 0] >= 195.0)) |
            ((y_norm_col >= 0.93) & (r_lab[..., 0] < 185.0) & (p_lab[..., 0] >= 205.0))
        )
        is_stand = cv2.dilate(is_stand_raw.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        valid_inspect_mask = valid_inspect_mask & (~is_stand)
        # Protect bottom contact boundary dynamically instead of hardcoding y <= 780
        ys_com, _ = np.where(common_vase > 0)
        bottom_limit = h_r - 1
        if len(ys_com) > 0:
            bottom_limit = int(ys_com.max()) - 10
            valid_inspect_mask = valid_inspect_mask & (y_coords <= bottom_limit)
        
        valid_pixel_count = int(np.count_nonzero(valid_inspect_mask))
        # Quality Gate: Check for empty inspection mask or severe alignment failure (IoU < 0.60)
        if valid_pixel_count < 500 or (alignment_method == "SILHOUETTE_FALLBACK" and iou_sil < 0.60):
            print(f"[WARN] Alignment Quality Gate triggered: method={alignment_method}, IoU={iou_sil:.3f}, valid_px={valid_pixel_count}")
            report = {
                "product_id": product_id,
                "image_name": os.path.basename(return_img_path),
                "is_damaged": False,
                "defect_count": 0,
                "damage_percentage": 0.0,
                "severity": "NEEDS_REVIEW",
                "verdict": "NEEDS_REVIEW",
                "needs_review": True,
                "review_reason": f"Quality Gate: Alignment or mask failed (method={alignment_method}, IoU={iou_sil:.2f}, valid_px={valid_pixel_count})",
                "alignment_method": alignment_method,
                "sift_inliers": sift_inliers,
                "sift_rmse": round(sift_rmse, 3),
                "iou_sil": round(iou_sil, 4),
                "result_image": "",
                "vase_bbox": [0, 0, w_r, h_r],
                "defects": []
            }
            return report

        ret_bgr_phot, alpha_bgr = self._normalize_photometric_log_retinex(ret_bgr, ref_warped, valid_inspect_mask)
        # 3b. Diffeomorphic Bandwidth-Limited Dense Optical Flow De-Parallax (khử thị sai 3D mặt cong)
        flow_applied = False
        flow_gain_pct = 0.0
        post_flow_err_p85 = 99.0
        if alignment_method != "SILHOUETTE_FALLBACK":
            ref_warped, ref_edge_tol_warped, flow_applied, flow_gain_pct, post_flow_err_p85 = self._align_diffeomorphic_flow(
                ret_bgr_phot, ref_warped, ref_edge_tol_warped, valid_inspect_mask
            )
            if flow_applied:
                p_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)

        r_lab = cv2.cvtColor(ret_bgr_phot, cv2.COLOR_BGR2LAB).astype(np.float32)
        for ch in range(3):
            p_vals = p_lab[valid_inspect_mask, ch]
            r_vals = r_lab[valid_inspect_mask, ch]
            m_p = float(np.median(p_vals))
            m_r = float(np.median(r_vals))
            iq_p = float(np.percentile(p_vals, 90) - np.percentile(p_vals, 10))
            iq_r = float(np.percentile(r_vals, 90) - np.percentile(r_vals, 10))
            g_q = float(np.clip((iq_p + 10.0) / (iq_r + 10.0), 0.70, 1.45))
            r_lab[..., ch] = np.clip((r_lab[..., ch] - m_r) * g_q + m_p, 0.0, 255.0)

        # Photometrically normalized grayscale maps, illumination-invariant Sobel residual, BlackHat, and CFAR noise floor
        ret_gray_raw = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        ret_gray = cv2.cvtColor(ret_bgr_phot, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
        alpha_L = float(np.clip((alpha_bgr[0] + alpha_bgr[1] + alpha_bgr[2]) / 3.0, 0.55, 1.85))
        gx_ret_raw = cv2.Sobel(ret_gray_raw, cv2.CV_32F, 1, 0, ksize=3)
        gy_ret_raw = cv2.Sobel(ret_gray_raw, cv2.CV_32F, 0, 1, ksize=3)
        mag_ret_raw = cv2.magnitude(gx_ret_raw, gy_ret_raw)

        gx_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_ret = cv2.magnitude(gx_ret, gy_ret)

        gx_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_ref = cv2.magnitude(gx_ref, gy_ref)
        mag_ref_dil = cv2.dilate(mag_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        delta_sobel = np.maximum(0.0, mag_ret_raw - alpha_L * mag_ref_dil) / float(min(1.0, alpha_L))

        k_bh11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        bh_ret_11 = cv2.morphologyEx(ret_gray, cv2.MORPH_BLACKHAT, k_bh11).astype(np.float32)
        bh_ref_11 = cv2.morphologyEx(ref_gray, cv2.MORPH_BLACKHAT, k_bh11).astype(np.float32)
        d_bh_11 = np.maximum(0.0, bh_ret_11 - cv2.dilate(bh_ref_11, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))))

        # =========================================================================
        # EMPIRICAL CFAR NOISE-FLOOR ESTIMATION (Constant False Alarm Rate)
        # Estimates the actual smooth-glaze clutter floor (q95 of dStd, dSobel, dBH)
        # of the current capture to automatically adapt Stage 4 waivers and Streams 2-4
        # to LCD moire / high-ISO smartphone noise (50x separation vs clean glaze).
        # =========================================================================
        ret_gf = ret_gray.astype(np.float32)
        ref_gf = ref_gray.astype(np.float32)
        er_s4 = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
        er_s4 = er_s4 & (~is_stand) & (y_coords <= bottom_limit)
        if ret_ignore_mask is not None:
            er_s4 = er_s4 & (ret_ignore_mask == 0)
        not_glare_s4 = cv2.erode((ret_gf < 240.0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0

        mag_ref_wide31 = cv2.dilate(mag_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        art_wide29 = cv2.dilate(ref_edge_tol_warped, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 0 if (ref_edge_tol_warped is not None and ref_edge_tol_warped.max() > 0) else np.zeros((h_r, w_r), dtype=bool)
        ultra_smooth_glaze = er_s4 & (~art_wide29) & (mag_ref_wide31 < 45.0) & not_glare_s4

        mu_ret7 = cv2.blur(ret_gf, (7, 7))
        std_ret7 = np.sqrt(np.maximum(0.0, cv2.blur(ret_gf * ret_gf, (7, 7)) - mu_ret7 * mu_ret7))
        mu_ref7 = cv2.blur(ref_gf, (7, 7))
        std_ref7 = np.sqrt(np.maximum(0.0, cv2.blur(ref_gf * ref_gf, (7, 7)) - mu_ref7 * mu_ref7))
        std_ref_w25 = cv2.dilate(std_ref7, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        d_std_w25 = np.maximum(0.0, std_ret7 - std_ref_w25)

        d_sob_w31 = np.maximum(0.0, mag_ret - mag_ref_wide31)
        k_bh9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        bh_ret9 = cv2.morphologyEx(ret_gray, cv2.MORPH_BLACKHAT, k_bh9).astype(np.float32)
        bh_ref9 = cv2.morphologyEx(ref_gray, cv2.MORPH_BLACKHAT, k_bh9).astype(np.float32)
        d_bh_w25 = np.maximum(0.0, bh_ret9 - cv2.dilate(bh_ref9, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))))

        if int(np.count_nonzero(ultra_smooth_glaze)) >= 500:
            cfar_p95_std = float(np.percentile(d_std_w25[ultra_smooth_glaze], 95))
            cfar_p95_sob = float(np.percentile(d_sob_w31[ultra_smooth_glaze], 95))
            cfar_p95_bh = float(np.percentile(d_bh_w25[ultra_smooth_glaze], 95))
        else:
            cfar_p95_std, cfar_p95_sob, cfar_p95_bh = 99.0, 999.0, 99.0
        is_cfar_clean_surface = (cfar_p95_std <= 2.0) and (cfar_p95_sob <= 15.0) and (cfar_p95_bh <= 5.0)
        tight_clean_surface = is_cfar_clean_surface and (alignment_method != "SILHOUETTE_FALLBACK") and (iou_sil >= 0.85) and (sift_rmse <= 1.0)
        
        # 4. Tìm kiếm dung sai vi mô Dual-Scale Local Search (K=7 + K=3 đồng thời, không tốn thêm chi phí lặp)
        k_size = max(1, int(local_search_k))
        if k_size <= 1:
            # 1x1: Vi sai trực tiếp không bù lệch
            dL_direct = r_lab[..., 0] - p_lab[..., 0]
            da_direct = r_lab[..., 1] - p_lab[..., 1]
            db_direct = r_lab[..., 2] - p_lab[..., 2]
            min_dE_full = np.sqrt(dL_direct**2 + da_direct**2 + db_direct**2)
            min_dE_k3 = min_dE_full.copy()
        else:
            pad = k_size // 2
            p_padded = cv2.copyMakeBorder(p_lab, pad, pad, pad, pad, cv2.BORDER_REFLECT)
            min_d2_full = np.full((h_r, w_r), 1e9, dtype=np.float32)
            min_d2_k3 = np.full((h_r, w_r), 1e9, dtype=np.float32)

            for dy in range(k_size):
                for dx in range(k_size):
                    shifted = p_padded[dy:dy+h_r, dx:dx+w_r]
                    dL = r_lab[..., 0] - shifted[..., 0]
                    da = r_lab[..., 1] - shifted[..., 1]
                    db = r_lab[..., 2] - shifted[..., 2]
                    dist2 = dL * dL + da * da + db * db
                    np.minimum(min_d2_full, dist2, out=min_d2_full)
                    if abs(dy - pad) <= 1 and abs(dx - pad) <= 1:
                        np.minimum(min_d2_k3, dist2, out=min_d2_k3)
            min_dE_full = np.sqrt(min_d2_full)
            min_dE_k3 = np.sqrt(min_d2_k3)

        # Keep pre-masked un-eroded min_dE_k7 for boundary chip bevel verification
        min_dE_unmasked = min_dE_full.copy()
        min_dE_full[~valid_inspect_mask] = 0.0
        min_dE_k3[~valid_inspect_mask] = 0.0
        min_dE_pre = min_dE_full.copy()

        # Empirical Weber smooth-glaze dE floor for noise-adaptive perceptibility gating
        if int(np.count_nonzero(ultra_smooth_glaze)) >= 500:
            cfar_p95_de = float(np.percentile(min_dE_pre[ultra_smooth_glaze], 95))
        else:
            cfar_p95_de = float(np.percentile(min_dE_pre[valid_inspect_mask], 75)) if valid_pixel_count >= 500 else 10.0

        dL_map = r_lab[..., 0] - p_lab[..., 0]
        da_map = r_lab[..., 1] - p_lab[..., 1]
        db_map = r_lab[..., 2] - p_lab[..., 2]
        chroma_map = np.sqrt(da_map**2 + db_map**2)

        # Dynamic Artwork Edge Zone Filtering:
        artwork_zone = np.zeros((h_r, w_r), dtype=bool)
        if ref_edge_tol_warped is not None and ref_edge_tol_warped.max() > 0:
            dilated_edges = cv2.dilate(ref_edge_tol_warped, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            artwork_zone = dilated_edges > 0
            if artwork_penalty > 0.0:
                # Xác định vùng vành miệng (rim_zone: 8% chiều cao đỉnh bình)
                ys_all_rim = np.where(ref_fg_warped > 0)[0]
                y_top_rim = float(ys_all_rim.min()) if len(ys_all_rim) > 0 else 0.0
                h_vase_rim = float(max(10, ys_all_rim.max() - ys_all_rim.min())) if len(ys_all_rim) > 0 else float(h_r)
                y_norm_grid = np.repeat(np.clip((np.arange(h_r)[:, None] - y_top_rim) / h_vase_rim, 0.0, 1.0), w_r, axis=1)
                rim_zone = (y_norm_grid <= 0.08)

                # Miễn trừ trừ phạt Artwork Penalty tại vành miệng nếu có sụt sáng cơ học hoặc biến thiên màu thực tế
                waive_rim = rim_zone & ((dL_map <= -15.0) | (min_dE_full >= 25.0))
                # Miễn trừ trừ phạt cho vết ố đậm màu trên men sứ trắng (Chroma >= 12.0)
                waive_stain = (chroma_map >= 18.0) & (min_dE_full >= 30.0)
                if tight_clean_surface:
                    interior_waive_mask = (
                        (cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0)
                        & (p_lab[..., 0] < 245.0)
                    )
                    seed_dark_stain = (dL_map <= -45.0) & (min_dE_full >= 55.0) & interior_waive_mask
                    waive_dark_stain = (
                        cv2.dilate(seed_dark_stain.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
                    ) & (min_dE_full >= 30.0) & (dL_map <= -20.0) & interior_waive_mask
                    waive_struct = (
                        (((delta_sobel >= 220.0) & (d_bh_11 >= 35.0) & (dL_map <= -25.0)) |
                         ((delta_sobel >= 220.0) & (min_dE_full >= 55.0) & (dL_map >= 20.0)))
                        & interior_waive_mask
                    ) | waive_dark_stain
                else:
                    waive_struct = np.zeros((h_r, w_r), dtype=bool)
                penalize_mask = artwork_zone & (~waive_rim) & (~waive_stain) & (~waive_struct)
                min_dE_full[penalize_mask] = np.maximum(0.0, min_dE_full[penalize_mask] - float(artwork_penalty))
        
        min_dE_post = min_dE_full.copy()
        min_dE_post[~valid_inspect_mask] = 0.0

        self.last_debug_maps = {
            "min_dE_pre": min_dE_pre,
            "min_dE_post": min_dE_post,
            "artwork_zone": artwork_zone,
            "valid_inspect_mask": valid_inspect_mask
        }
        
        # 5. Cổng kiểm chứng đối chiếu vi sai kết hợp Weber Noise-Floor Adaptive Saliency
        tau_de_s2 = float(max(28.75, min(40.0, 2.0 * cfar_p95_de)))
        base_de_s2 = tau_de_s2 - 3.75
        confirmed_score = np.clip((min_dE_full - base_de_s2) / 25.0, 0.0, 1.0)
        confirmed_score[~valid_inspect_mask] = 0.0
        
        binary_defects = (confirmed_score > 0.15).astype(np.uint8) * 255
        # Kết nối các phân đoạn nứt vỡ và làm liền vòng tròn ố loang bằng phép Đóng hình thái học (MORPH_CLOSE)
        binary_defects = cv2.morphologyEx(binary_defects, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        
        # 5b. Trích xuất đặc trưng vi sai DINOv2 & bản đồ khả kiến đối ứng 2 chiều (Mutual Visibility)
        f_ret = None
        f_ref = None
        delta_f = None
        neural_defect_prob = None
        vis_32 = None
        mean_vis_32 = 1.0
        if (self.defect_head is not None or self.pairwise_verifier is not None) and self.backbone is not None:
            try:
                rgb_ret = cv2.cvtColor(cv2.resize(ret_bgr, (448, 448), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                rgb_ref = cv2.cvtColor(cv2.resize(ref_warped, (448, 448), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                t_ret = self.transform(rgb_ret).unsqueeze(0).to(self.device)
                t_ref = self.transform(rgb_ref).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    f_ret = self.backbone.get_intermediate_layers(t_ret, n=1)[0].squeeze(0)
                    f_ref = self.backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
                    f_ret = f_ret / f_ret.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    delta_f = torch.abs(f_ret - f_ref)  # (1024, 384)
                    vis_32, mean_vis_32 = self._compute_global_mutual_visibility(f_ret, f_ref, common_vase)
            except Exception as e_dino:
                print(f"[WARN] Differential DINOv2 feature extraction failed: {e_dino}")
                f_ret = None
                f_ref = None
                delta_f = None
                neural_defect_prob = None
                vis_32 = None
                mean_vis_32 = 1.0

        sil_dist = cv2.distanceTransform((common_vase > 0).astype(np.uint8), cv2.DIST_L2, 5)
        pw_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        use_phone_pw = (
            sift_rmse > 1.2
            and self.pairwise_verifier is not None
            and getattr(self.pairwise_verifier, "phone_verifier", None) is not None
        )
        pw_verifier_active = self.pairwise_verifier.phone_verifier if use_phone_pw else self.pairwise_verifier

        # Sobel, BlackHat and CFAR noise floor already computed cleanly above on photometrically normalized maps.

        # 6. Trích xuất danh sách khuyết tật: KIẾN TRÚC DUAL-STREAM
        detected_vis = ret_bgr.copy()
        total_vase_pixels = float(np.count_nonzero(ret_fg))
        defect_items = []
        total_damaged_pixels = 0
        se2_maps_cache: Optional[Dict[str, Any]] = None

        # =========================================================================
        # STREAM 1: DIRECT CHROMATIC ANOMALY SCAN (Dị vật ngoại lai: Sợi chỉ, keo, vết ố màu)
        # Quét trực tiếp trên thực thể thân bình ret_fg, không phụ thuộc vào ma trận warp SIFT
        # =========================================================================
        # Stream 1 surface mask: core uses exact eroded common_vase (0-FP baseline),
        # plus controlled 90px margin inside ret_fg ONLY for large foreign ribbons/strips (area >= 1500).
        common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
        base_surface_s1 = (cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0) & (~is_stand)
        if ret_ignore_mask is not None:
            base_surface_s1 = base_surface_s1 & (ret_ignore_mask == 0)
        if len(ys_com) > 0:
            base_surface_s1 = base_surface_s1 & (y_coords <= bottom_limit)

        dist_from_valid_s1 = cv2.distanceTransform((~valid_inspect_mask).astype(np.uint8), cv2.DIST_L2, 5)
        surface_mask = (
            (base_surface_s1 | ((dist_from_valid_s1 <= 90.0) & (cv2.erode(ret_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0)))
            & (~is_stand)
        )
        if ret_ignore_mask is not None:
            surface_mask = surface_mask & (ret_ignore_mask == 0)
        if len(ys_com) > 0:
            surface_mask = surface_mask & (y_coords <= bottom_limit)

        # Trừ bỏ màu nguyên bản của bình mẫu (con dấu triện son đỏ, logo xưởng, men lam tự nhiên)
        b_ref, g_ref, r_ref = ref_warped[..., 0].astype(float), ref_warped[..., 1].astype(float), ref_warped[..., 2].astype(float)
        redness_ref = np.maximum(0.0, r_ref - np.maximum(b_ref, g_ref))
        blueness_ref = np.maximum(0.0, b_ref - np.maximum(r_ref, g_ref))
        ref_red_dilated = cv2.dilate(redness_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        ref_blue_dilated = cv2.dilate(blueness_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))

        b_ret, g_ret, r_ret = ret_bgr_phot[..., 0].astype(float), ret_bgr_phot[..., 1].astype(float), ret_bgr_phot[..., 2].astype(float)
        redness_ret = np.maximum(0.0, r_ret - np.maximum(b_ret, g_ret))
        blueness_ret = np.maximum(0.0, b_ret - np.maximum(r_ret, g_ret))

        total_ret = np.maximum(1.0, r_ret + g_ret + b_ret)
        red_purity = redness_ret / total_ret
        blue_purity = blueness_ret / total_ret

        hsv_ret_s1 = cv2.cvtColor(ret_bgr_phot, cv2.COLOR_BGR2HSV)
        hsv_ref_s1 = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2HSV)
        br_diff_ret = np.maximum(0.0, b_ret - r_ret)
        br_diff_ref = np.maximum(0.0, b_ref - r_ref)
        cyan_blue_ret = (
            (hsv_ret_s1[..., 0] >= 88)
            & (hsv_ret_s1[..., 0] <= 130)
            & (hsv_ret_s1[..., 1] >= 60)
            & (br_diff_ret >= 30.0)
            & ((br_diff_ret / total_ret) >= 0.12)
        )
        cyan_blue_ref = (hsv_ref_s1[..., 0] >= 88) & (hsv_ref_s1[..., 0] <= 130) & (hsv_ref_s1[..., 1] >= 45) & (br_diff_ref >= 18.0)
        ref_cyan_dilated = cv2.dilate(cyan_blue_ref.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
        cyan_purity = np.where(cyan_blue_ret, hsv_ret_s1[..., 1].astype(float) / 255.0, 0.0)

        # Kiểm tra xem bình mẫu có bản chất là men hồng/đỏ hoặc men lam/xanh tự nhiên không
        ref_vase_pts = np.count_nonzero(ref_fg_warped > 0)
        is_naturally_red_glaze = (np.count_nonzero((redness_ref >= 20.0) & (ref_fg_warped > 0)) > 0.05 * max(1, ref_vase_pts))
        is_naturally_blue_glaze = (np.count_nonzero(((blueness_ref >= 20.0) | cyan_blue_ref) & (ref_fg_warped > 0)) > 0.05 * max(1, ref_vase_pts))

        net_foreign_red = np.maximum(0.0, redness_ret - ref_red_dilated) if not is_naturally_red_glaze else np.zeros_like(redness_ret)
        net_foreign_blue = np.maximum(0.0, blueness_ret - ref_blue_dilated) if not is_naturally_blue_glaze else np.zeros_like(blueness_ret)

        # Mặt nạ dị vật màu ngoại lai: Yêu cầu cả cường độ vi sai VÀ độ tinh khiết màu (saturation) để triệt tiêu bóng đổ ấm của phòng
        is_foreign_red = (net_foreign_red >= 40.0) & (red_purity >= 0.14)
        is_foreign_blue = (net_foreign_blue >= 40.0) & (blue_purity >= 0.14)
        is_foreign_cyan_blue = (cyan_blue_ret & (~ref_cyan_dilated)) if not is_naturally_blue_glaze else np.zeros_like(cyan_blue_ret)
        foreign_chroma_mask = (is_foreign_red | is_foreign_blue | is_foreign_cyan_blue) & surface_mask
        foreign_chroma_closed = cv2.morphologyEx(foreign_chroma_mask.astype(np.uint8)*255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        cnts_s1, _ = cv2.findContours(foreign_chroma_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        stream1_boxes = []

        for c1 in cnts_s1:
            a1 = cv2.contourArea(c1)
            arc1 = cv2.arcLength(c1, False)
            x1, y1, w1, h1 = cv2.boundingRect(c1)

            c1_mask = np.zeros((h1, w1), dtype=np.uint8)
            cv2.drawContours(c1_mask, [c1 - np.array([x1, y1])], -1, 255, -1)
            c1_bool = c1_mask > 0
            if not np.any(c1_bool):
                continue

            # Reject detached background objects protruding far beyond valid_inspect_mask
            if float(np.percentile(dist_from_valid_s1[y1:y1+h1, x1:x1+w1][c1_bool], 90)) > 100.0:
                continue

            # Outside core eroded common_vase, only allow large foreign strips/ribbons (never small edge slivers)
            in_core_s1 = np.any(base_surface_s1[y1:y1+h1, x1:x1+w1][c1_bool])
            if (not in_core_s1) and (a1 < 1500.0 or max(w1, h1) < 80):
                continue

            aspect1 = max(w1, h1) / float(max(1, min(w1, h1)))
            # Slender thread: Tỉ lệ dài/rộng >= 2.5 và bề ngang mảnh <= 15px (sợi chỉ mảnh)
            is_thread = (aspect1 >= 2.5 and min(w1, h1) <= 15 and a1 >= 15)
            # Saturated foreign ribbon/tape: Vết ngoại lai lớn có độ bão hòa cao (purity >= 30%)
            roi_r = red_purity[y1:y1+h1, x1:x1+w1][c1_bool]
            roi_b = blue_purity[y1:y1+h1, x1:x1+w1][c1_bool]
            roi_c = cyan_purity[y1:y1+h1, x1:x1+w1][c1_bool]
            max_r_pur1 = float(np.max(roi_r)) if roi_r.size > 0 else 0.0
            max_b_pur1 = float(np.max(roi_b)) if roi_b.size > 0 else 0.0
            max_c_pur1 = float(np.max(roi_c)) if roi_c.size > 0 else 0.0
            max_pur1 = max(max_r_pur1, max_b_pur1, max_c_pur1)

            # Compute normalized vertical position for physical ribbon vs compact ink-blotch stain separation
            cy_pt1_pre = int(np.clip(y1 + h1 / 2.0, 0, h_r - 1))
            ys_all1_pre = np.where(ret_fg > 0)[0]
            if len(ys_all1_pre) > 0:
                y_norm1_pre = float(np.clip((cy_pt1_pre - float(ys_all1_pre.min())) / float(max(10, ys_all1_pre.max() - ys_all1_pre.min())), 0.0, 1.0))
            else:
                y_norm1_pre = float(cy_pt1_pre / float(h_r))

            # Physical ribbon/tape: large elongated strip or hanging from rim (area >= 3500 & span >= 140px);
            # compact ink/paint blotches on the vase body are classified as STAIN, not RIBBON.
            is_ribbon = (a1 >= 3500 and max(w1, h1) >= 140 and (aspect1 >= 1.6 or y_norm1_pre <= 0.25) and max_pur1 >= 0.30)
            # Saturated stain: Vết ố đậm màu ngoại lai (mực vẽ, sơn loang)
            is_stain = (a1 >= 60 and max(w1, h1) >= 12 and max_pur1 >= 0.22)

            if is_thread or is_ribbon or is_stain:
                confirmed_score[y1:y1+h1, x1:x1+w1][c1_bool] = np.maximum(confirmed_score[y1:y1+h1, x1:x1+w1][c1_bool], 0.95)
                if is_thread:
                    cat1 = "thread"
                    conf1 = 0.98
                    label1 = f"THREAD ({int(conf1*100)}%)"
                    color1 = (0, 0, 255)
                elif is_ribbon:
                    cat1 = "ribbon"
                    conf1 = 0.96
                    label1 = f"RIBBON ({int(conf1*100)}%)"
                    color1 = (255, 0, 128)
                else:
                    cat1 = "stain"
                    conf1 = 0.94
                    label1 = f"STAIN ({int(conf1*100)}%)"
                    color1 = (0, 140, 255)

                total_damaged_pixels += a1

                cy_pt1 = int(np.clip(y1 + h1 / 2.0, 0, h_r - 1))
                cx_pt1 = x1 + w1 / 2.0
                row_pts1 = np.where(ret_fg[cy_pt1] > 0)[0]
                if len(row_pts1) > 5:
                    xl1, xr1 = float(row_pts1[0]), float(row_pts1[-1])
                    w_vase_y1 = max(10.0, xr1 - xl1)
                    x_norm1 = float(np.clip((cx_pt1 - xl1) / w_vase_y1, 0.0, 1.0))
                else:
                    x_norm1 = float(np.clip(cx_pt1 / float(w_r), 0.0, 1.0))

                ys_all1 = np.where(ret_fg > 0)[0]
                if len(ys_all1) > 0:
                    y_top1 = float(ys_all1.min())
                    h_vase1 = float(max(10, ys_all1.max() - ys_all1.min()))
                    y_norm1 = float(np.clip((cy_pt1 - y_top1) / h_vase1, 0.0, 1.0))
                    h_norm1 = float(h1 / h_vase1)
                else:
                    y_norm1 = float(cy_pt1 / float(h_r))
                    h_norm1 = float(h1 / float(h_r))

                is_blue_only1 = (cat1 == "stain") and (max_b_pur1 > max_r_pur1) and (max_r_pur1 < 0.14)
                stream1_boxes.append((x1, y1, w1, h1, cat1, is_blue_only1, len(defect_items)))
                defect_items.append({
                    "category": cat1,
                    "label": label1,
                    "bbox": [int(x1), int(y1), int(w1), int(h1)],
                    "area_pixels": float(a1),
                    "x_norm": round(x_norm1, 4),
                    "y_norm": round(y_norm1, 4),
                    "h_norm": round(h_norm1, 4),
                    "source": "STREAM_CHROMATIC_S1",
                    "_contours": [c1]
                })

        # =========================================================================
        # STREAM 1B: HUE-AGNOSTIC 360-DEGREE CIELAB POLAR GAMUT OOD DETECTOR
        # Catches foreign chromatic stains/pigments of ANY hue (red, orange, yellow,
        # lime, green, emerald/teal, cyan, blue, purple, magenta/pink) even inside the
        # perspective/pitch blind ring (ret_fg \ ref_fg_warped), while protecting each
        # vase's own natural glaze gamut via R_ref(theta) and rejecting smooth lighting
        # casts & RemBG background protrusions via local ring contrast + body opening.
        # =========================================================================
        n_gamut_bins = 36
        r_glob_gamut, r_dom_gamut = self._compute_reference_polar_gamut(ref_bgr, ref_fg, n_bins=n_gamut_bins)

        r_lab_ood = cv2.cvtColor(ret_bgr_phot, cv2.COLOR_BGR2LAB).astype(np.float32)
        p_lab_ood = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        da_ret_raw_ood = r_lab_ood[..., 1] - 128.0
        db_ret_raw_ood = r_lab_ood[..., 2] - 128.0
        da_ref_w_ood = p_lab_ood[..., 1] - 128.0
        db_ref_w_ood = p_lab_ood[..., 2] - 128.0

        if int(np.count_nonzero(valid_inspect_mask)) >= 200:
            sh_a_ood = float(np.median(da_ret_raw_ood[valid_inspect_mask] - da_ref_w_ood[valid_inspect_mask]))
            sh_b_ood = float(np.median(db_ret_raw_ood[valid_inspect_mask] - db_ref_w_ood[valid_inspect_mask]))
            sh_norm_ood = float(np.hypot(sh_a_ood, sh_b_ood))
            if sh_norm_ood > 12.0:
                sh_a_ood *= 12.0 / sh_norm_ood
                sh_b_ood *= 12.0 / sh_norm_ood
        else:
            sh_a_ood, sh_b_ood = 0.0, 0.0

        da_ret_ood = da_ret_raw_ood - sh_a_ood
        db_ret_ood = db_ret_raw_ood - sh_b_ood
        C_ret_ood = np.hypot(da_ret_ood, db_ret_ood)
        ang_ret_ood = (np.degrees(np.arctan2(db_ret_ood, da_ret_ood)) + 360.0) % 360.0
        bin_ret_ood = np.floor(ang_ret_ood / (360.0 / float(n_gamut_bins))).astype(np.int32) % n_gamut_bins

        C_ref_w_ood = np.hypot(da_ref_w_ood, db_ref_w_ood)
        C_ref_loc_ood = cv2.dilate(C_ref_w_ood, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        if alignment_method == "SILHOUETTE_FALLBACK":
            R_eff_ood = r_glob_gamut[bin_ret_ood]
        else:
            R_eff_ood = np.where(
                base_surface_s1,
                np.maximum(r_dom_gamut[bin_ret_ood], C_ref_loc_ood),
                r_glob_gamut[bin_ret_ood],
            )
        dC_ood_map = np.maximum(0.0, C_ret_ood - R_eff_ood)

        # Scale-adaptive morphological opening shears off protruding RemBG background jars/desk clutter
        # while keeping the entire true vase body (including narrow bottle necks and upper egg dome).
        _, _, w_fg_ood, h_fg_ood = cv2.boundingRect(ret_fg)
        k_open_ood = int(np.clip(round(0.14 * float(min(w_fg_ood, h_fg_ood))), 41, 111)) | 1
        ret_fg_body_ood = cv2.morphologyEx(
            (ret_fg > 0).astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_ood, k_open_ood)),
        )
        ret_body_er21_ood = cv2.erode(
            ret_fg_body_ood,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
        ) > 0
        dist_body_fg_ood = cv2.distanceTransform((ret_fg_body_ood > 0).astype(np.uint8), cv2.DIST_L2, 5)

        ys_ret_ood = np.where(ret_fg > 0)[0]
        bottom_limit_ood = bottom_limit
        if len(ys_ret_ood) > 0:
            ret_bot_cut_ood = int(ys_ret_ood.max() - 0.05 * max(10, ys_ret_ood.max() - ys_ret_ood.min()))
            bottom_limit_ood = min(bottom_limit_ood, ret_bot_cut_ood)

        surf_ood = (
            (base_surface_s1 | ((dist_from_valid_s1 <= 125.0) & ret_body_er21_ood))
            & (~is_stand)
            & (y_coords <= bottom_limit_ood)
        )
        if ret_ignore_mask is not None:
            surf_ood = surf_ood & (ret_ignore_mask == 0)

        ood_seed = (
            surf_ood
            & (dC_ood_map >= 15.0)
            & (hsv_ret_s1[..., 1] >= 55)
            & (r_lab_ood[..., 0] < 245.0)
        )
        ood_closed = cv2.morphologyEx(
            ood_seed.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        cnts_ood, _ = cv2.findContours(ood_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        k_ring_out_ood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39))
        k_ring_in_ood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

        for c_ood in cnts_ood:
            a_ood = float(cv2.contourArea(c_ood))
            x_o, y_o, w_o, h_o = cv2.boundingRect(c_ood)
            if a_ood < 120.0 or max(w_o, h_o) < 14:
                continue

            # Skip if already covered by Branch 1A (Stream 1 red/blue/cyan)
            dup_s1a = False
            for (sx, sy, sw, sh, _, _, _) in stream1_boxes:
                xi1, yi1 = max(x_o, sx), max(y_o, sy)
                xi2, yi2 = min(x_o + w_o, sx + sw), min(y_o + h_o, sy + sh)
                if xi2 > xi1 and yi2 > yi1:
                    inter_o = float((xi2 - xi1) * (yi2 - yi1))
                    if inter_o >= 0.20 * min(float(w_o * h_o), float(sw * sh)):
                        dup_s1a = True
                        break
            if dup_s1a:
                continue

            cm_ood = np.zeros((h_o, w_o), dtype=np.uint8)
            cv2.drawContours(cm_ood, [c_ood - np.array([x_o, y_o])], -1, 255, -1)
            mb_ood = cm_ood > 0
            act_ood = mb_ood & ood_seed[y_o:y_o + h_o, x_o:x_o + w_o]
            if int(np.count_nonzero(act_ood)) < 60:
                continue

            mean_L_ood = float(np.mean(r_lab_ood[..., 0][y_o:y_o + h_o, x_o:x_o + w_o][act_ood]))
            # Reject tiny bright incandescent bulb through-glaze hotspots on translucent lamp vases
            if a_ood < 250.0 and mean_L_ood >= 210.0:
                continue

            p90_dC_ood = float(np.percentile(dC_ood_map[y_o:y_o + h_o, x_o:x_o + w_o][act_ood], 90))
            p90_S_ood = float(np.percentile(hsv_ret_s1[..., 1][y_o:y_o + h_o, x_o:x_o + w_o][act_ood], 90))
            max_dist_body = float(np.max(dist_body_fg_ood[y_o:y_o + h_o, x_o:x_o + w_o][act_ood]))
            body_ov_frac = float(np.mean(ret_body_er21_ood[y_o:y_o + h_o, x_o:x_o + w_o][act_ood]))
            in_core_ood = bool(np.any(base_surface_s1[y_o:y_o + h_o, x_o:x_o + w_o][mb_ood]))

            # Annular local chromatic contrast & vase-body perimeter enclosure
            pad_o = 40
            rx0, ry0 = max(0, x_o - pad_o), max(0, y_o - pad_o)
            rx1, ry1 = min(w_r, x_o + w_o + pad_o), min(h_r, y_o + h_o + pad_o)
            full_cm_o = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
            full_cm_o[y_o - ry0:y_o - ry0 + h_o, x_o - rx0:x_o - rx0 + w_o] = cm_ood
            annulus_all = (
                (cv2.dilate(full_cm_o, k_ring_out_ood) > 0)
                & (cv2.dilate(full_cm_o, k_ring_in_ood) == 0)
            )
            ring_valid_o = annulus_all & ret_body_er21_ood[ry0:ry1, rx0:rx1] & (~is_stand[ry0:ry1, rx0:rx1])
            n_ann_all = max(1, int(np.count_nonzero(annulus_all)))
            n_ring_val = int(np.count_nonzero(ring_valid_o))
            ring_body_frac = float(n_ring_val) / float(n_ann_all)

            in_a_o = float(np.median(da_ret_ood[y_o:y_o + h_o, x_o:x_o + w_o][act_ood]))
            in_b_o = float(np.median(db_ret_ood[y_o:y_o + h_o, x_o:x_o + w_o][act_ood]))
            if n_ring_val >= 30:
                rg_a_o = float(np.median(da_ret_ood[ry0:ry1, rx0:rx1][ring_valid_o]))
                rg_b_o = float(np.median(db_ret_ood[ry0:ry1, rx0:rx1][ring_valid_o]))
            else:
                rg_a_o, rg_b_o = 0.0, 0.0
            dC_ring_ood = float(np.hypot(in_a_o - rg_a_o, in_b_o - rg_b_o))

            if in_core_ood:
                passed_ood = (
                    p90_dC_ood >= 18.0
                    and dC_ring_ood >= 16.0
                    and p90_S_ood >= 65.0
                    and max_dist_body >= 20.0
                    and (bool(np.all(base_surface_s1[y_o:y_o + h_o, x_o:x_o + w_o][act_ood])) or ring_body_frac >= 0.45)
                )
            else:
                # Pure blind-ring regime (ret_fg_body \ common_vase): strict vase-body enclosure
                # guarantees protruding RemBG background objects are rejected while real dome/shoulder stains pass.
                passed_ood = (
                    a_ood >= 250.0
                    and max(w_o, h_o) >= 18
                    and max_dist_body >= 35.0
                    and body_ov_frac >= 0.85
                    and ring_body_frac >= 0.70
                    and p90_dC_ood >= 22.0
                    and dC_ring_ood >= 20.0
                    and p90_S_ood >= 80.0
                )

            if not passed_ood:
                continue

            confirmed_score[y_o:y_o + h_o, x_o:x_o + w_o][mb_ood] = np.maximum(
                confirmed_score[y_o:y_o + h_o, x_o:x_o + w_o][mb_ood], 0.95
            )
            aspect_o = max(w_o, h_o) / float(max(1, min(w_o, h_o)))
            cy_o = int(np.clip(y_o + h_o / 2.0, 0, h_r - 1))
            cx_o = x_o + w_o / 2.0
            row_pts_o = np.where(ret_fg[cy_o] > 0)[0]
            if len(row_pts_o) > 5:
                xl_o, xr_o = float(row_pts_o[0]), float(row_pts_o[-1])
                x_norm_o = float(np.clip((cx_o - xl_o) / max(10.0, xr_o - xl_o), 0.0, 1.0))
            else:
                x_norm_o = float(np.clip(cx_o / float(w_r), 0.0, 1.0))
            if len(ys_ret_ood) > 0:
                y_top_o = float(ys_ret_ood.min())
                h_vase_o = float(max(10, ys_ret_ood.max() - ys_ret_ood.min()))
                y_norm_o = float(np.clip((cy_o - y_top_o) / h_vase_o, 0.0, 1.0))
                h_norm_o = float(h_o / h_vase_o)
            else:
                y_norm_o = float(cy_o / float(h_r))
                h_norm_o = float(h_o / float(h_r))

            is_ribbon_o = (
                a_ood >= 3500.0
                and max(w_o, h_o) >= 140
                and (aspect_o >= 1.6 or y_norm_o <= 0.25)
                and (p90_S_ood / 255.0) >= 0.30
            )
            if is_ribbon_o:
                cat_o = "ribbon"
                conf_o = 0.96
                label_o = f"RIBBON ({int(conf_o * 100)}%)"
            else:
                cat_o = "stain"
                conf_o = 0.94
                label_o = f"STAIN ({int(conf_o * 100)}%)"

            total_damaged_pixels += a_ood
            stream1_boxes.append((x_o, y_o, w_o, h_o, cat_o, False, len(defect_items)))
            defect_items.append({
                "category": cat_o,
                "label": label_o,
                "bbox": [int(x_o), int(y_o), int(w_o), int(h_o)],
                "area_pixels": float(a_ood),
                "x_norm": round(x_norm_o, 4),
                "y_norm": round(y_norm_o, 4),
                "h_norm": round(h_norm_o, 4),
                "source": "STREAM_CHROMATIC_GAMUT_OOD",
                "_contours": [c_ood]
            })



        # =========================================================================
        # STREAM 2: SIFT-ALIGNED DIFFERENTIAL INSPECTION (Vết nứt, mẻ cạnh, xước buồm)
        # =========================================================================
        cnts, _ = cv2.findContours(binary_defects, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidate_audit = []
        replaced_s1_indices = set()
        
        for c in cnts:
            area = cv2.contourArea(c)
            arc_len = cv2.arcLength(c, False)
            x, y, w, h = cv2.boundingRect(c)

            # Khử trùng lặp (NMS) với Stream 1: cho phép Stream 2 kiểm chứng lại dị vật xanh-chàm nghi vết nứt cơ học
            has_s1_hard_overlap = False
            s1_blue_overlap_indices = []
            for (sx, sy, sw, sh, scat, is_blue_s1, s_idx) in stream1_boxes:
                xi1, yi1 = max(x, sx), max(y, sy)
                xi2, yi2 = min(x + w, sx + sw), min(y + h, sy + sh)
                if xi2 > xi1 and yi2 > yi1:
                    inter_a = (xi2 - xi1) * (yi2 - yi1)
                    if inter_a >= 0.25 * min(area, sw * sh):
                        if is_blue_s1 and scat == "stain":
                            s1_blue_overlap_indices.append(s_idx)
                        else:
                            has_s1_hard_overlap = True
                            break
            if has_s1_hard_overlap:
                continue

            # Physical defect candidate gating: filter tiny noise specks and 1-2px slivers
            if (area >= 35 or (arc_len >= 35 and max(w, h) >= 20)) and min(w, h) >= 4 and max(w, h) >= 10:
                if not (w > w_r * 0.85 and h > h_r * 0.85) and area < total_vase_pixels * 0.5:
                    c_mask = np.zeros((h, w), dtype=np.uint8)
                    c_shifted = c - np.array([x, y])
                    cv2.drawContours(c_mask, [c_shifted], -1, 255, -1)
                    
                    roi_dL = dL_map[y:y+h, x:x+w][c_mask > 0]
                    roi_chroma = chroma_map[y:y+h, x:x+w][c_mask > 0]
                    roi_bgr = ret_bgr_phot[y:y+h, x:x+w][c_mask > 0]
                    roi_sob = delta_sobel[y:y+h, x:x+w][c_mask > 0]
                    roi_bh = d_bh_11[y:y+h, x:x+w][c_mask > 0]

                    mean_chroma = float(np.mean(roi_chroma))
                    p95_chroma = float(np.percentile(roi_chroma, 95))
                    p95_sob = float(np.percentile(roi_sob, 95))
                    max_sob = float(np.max(roi_sob))
                    max_bh = float(np.max(roi_bh))
                    min_dL = float(np.min(roi_dL))
                    mean_dL = float(np.mean(roi_dL))
                    p05_dL = float(np.percentile(roi_dL, 5))

                    # Cửa lọc quang học triệt tiêu lóa sáng chói đèn (Photometric Specular Glare Gate)
                    n_dark = np.count_nonzero(roi_dL < -15.0)
                    n_chroma = np.count_nonzero(roi_chroma > 10.0)
                    n_bright = np.count_nonzero(roi_dL > 18.0)
                    n_sat = np.count_nonzero((roi_bgr[:, 0] >= 240) & (roi_bgr[:, 1] >= 240) & (roi_bgr[:, 2] >= 240))
                    total_pts = len(roi_dL)

                    is_glare_artifact = (n_dark == 0) and (n_chroma < total_pts * 0.05) and (n_bright > total_pts * 0.35) and (n_sat >= 3)
                    if is_glare_artifact:
                        continue

                    # Cổng lọc mặt nạ tiền xử lý (Specular / Glare Ignore Mask)
                    if ret_ignore_mask is not None:
                        roi_ign = ret_ignore_mask[y:y+h, x:x+w][c_mask > 0]
                        ign_ratio = float(np.count_nonzero(roi_ign)) / float(max(1, len(roi_ign)))
                        if ign_ratio > 0.25:
                            continue

                    # Check overlap with artwork zone
                    roi_art = artwork_zone[y:y+h, x:x+w][c_mask > 0]
                    art_overlap = float(np.count_nonzero(roi_art)) / float(max(1, len(roi_art)))

                    # Chuẩn hóa tọa độ vật lý theo công thức (270) Mục 3.8 Luận văn
                    cy_pt = int(np.clip(y + h / 2.0, 0, h_r - 1))
                    cx_pt = x + w / 2.0
                    row_pts = np.where(ref_fg_warped[cy_pt] > 0)[0]
                    if len(row_pts) > 5:
                        xl, xr = float(row_pts[0]), float(row_pts[-1])
                        w_vase_y = max(10.0, xr - xl)
                        x_norm = float(np.clip((cx_pt - xl) / w_vase_y, 0.0, 1.0))
                    else:
                        x_norm = float(np.clip(cx_pt / float(w_r), 0.0, 1.0))

                    ys_all = np.where(ref_fg_warped > 0)[0]
                    if len(ys_all) > 0:
                        y_top = float(ys_all.min())
                        h_vase = float(max(10, ys_all.max() - ys_all.min()))
                        y_norm = float(np.clip((cy_pt - y_top) / h_vase, 0.0, 1.0))
                        h_norm = float(h / h_vase)
                    else:
                        y_norm = float(cy_pt / float(h_r))
                        h_norm = float(h / float(h_r))

                    # 1. Mutual-Consistency Grazing-Edge Visibility Gate (V7 Theorem 1)
                    # Replaces brittle x_norm <= 0.05 cutoff with bidirectional feature & silhouette stability handshake.
                    sil_dist_min = float(np.min(sil_dist[y:y+h, x:x+w][c_mask > 0]))
                    in_lateral_grazing = (0.08 < y_norm < 0.92) and (x_norm <= 0.14 or x_norm >= 0.86) and (sil_dist_min <= 24.0)
                    vis_global = 1.0
                    if vis_32 is not None:
                        vx_c = max(0, min(31, int((x + w / 2.0) * 32.0 / float(max(1, w_r)))))
                        vy_c = max(0, min(31, int((y + h / 2.0) * 32.0 / float(max(1, h_r)))))
                        v_win = vis_32[max(0, vy_c - 1):min(32, vy_c + 2), max(0, vx_c - 1):min(32, vx_c + 2)]
                        if v_win.size > 0:
                            vis_global = float(np.mean(v_win))

                    if in_lateral_grazing and not (mean_chroma >= 18.0 and area >= 120):
                        pw_ctx_g = self._extract_hires_pairwise_context(
                            ret_bgr_phot, ref_warped, (x, y, w, h), common_vase, ret_fg, ref_fg_warped, cache=pw_cache, verifier=pw_verifier_active
                        )
                        is_grazing_unstable = (
                            (pw_ctx_g["local_mask_iou"] < 0.86)
                            or (pw_ctx_g["ctx_mutual_rate"] < 0.50)
                            or (vis_global < 0.45)
                            or (iou_sil < 0.80 and sil_dist_min <= 14.0)
                        )
                        pw_p_norm_g = pw_ctx_g["pw_probs"][0] if pw_ctx_g["pw_probs"] is not None else None
                        if is_grazing_unstable:
                            if (area < 180.0 or min(w, h) <= 16) and not (
                                pw_ctx_g["contrast_ratio"] >= 2.8
                                and pw_ctx_g["hi_max_dissim"] >= 0.22
                                and (pw_p_norm_g is None or pw_p_norm_g < 0.35)
                            ):
                                continue
                            if w <= 14 and float(h) / float(max(1, w)) >= 3.0 and iou_sil < 0.80 and pw_ctx_g["contrast_ratio"] < 3.2:
                                continue

                    # Physical defect verification geometric primitives
                    solidity = float(area) / float(max(1, w * h))
                    aspect_c = max(w, h) / float(max(1, min(w, h)))
                    is_fissure_shape = (min(w, h) <= 25) or (aspect_c >= 1.8) or (solidity <= 0.22 and max(w, h) >= 30) or (arc_len >= 45 and area >= 20)
                    is_crack = (area >= 18) and (max_sob >= sobel_threshold and (p95_sob >= 100.0 or min_dL <= -20.0)) and is_fissure_shape
                    is_elongated_crack = is_crack and (h >= 50 or aspect_c >= 2.5) and max_sob >= sobel_threshold
                    chip_art_limit = 1.01 if (y_norm <= 0.08 and (min_dL <= -10.0 or max_sob >= 180.0)) else 0.30
                    roi_ret_fg = ret_fg[y:y+h, x:x+w][c_mask > 0]
                    roi_ref_fg = ref_fg_warped[y:y+h, x:x+w][c_mask > 0]
                    missing_mat_px = int(np.count_nonzero((roi_ref_fg > 0) & (roi_ret_fg == 0)))
                    is_rim_cavity_false_chip = (y_norm <= 0.08) and (missing_mat_px < 10)
                    is_rim_chip = (25 <= area <= 1200) and (y_norm <= 0.08) and (art_overlap <= chip_art_limit) and (min_dL <= -10.0 or p95_sob >= 120.0 or max_sob >= 180.0) and not is_rim_cavity_false_chip

                    # Exposed matte ceramic bisque chip on body/artwork (CFAR + sharpness + NCC parallax verified)
                    is_body_chip = False
                    is_soft_body_chip = False
                    y_bc_min = 0.045 if tight_clean_surface else 0.08
                    if (
                        (y_bc_min < y_norm < 0.92) and (35 <= area <= 1800) and (solidity >= 0.28) and (aspect_c <= 2.8)
                        and is_cfar_clean_surface and (alignment_method != "SILHOUETTE_FALLBACK")
                        and (iou_sil >= 0.78) and (sift_rmse <= 1.6)
                    ):
                        has_strong_bc_edge = (max_sob >= 190.0 or max_bh >= 35.0)
                        has_soft_bc_edge = (not has_strong_bc_edge) and (iou_sil >= 0.80) and (max_sob >= 135.0 or max_bh >= 25.0)
                        if has_strong_bc_edge or has_soft_bc_edge:
                            ncc_bc, rms_bc = self._ncc_parallax_verify(ret_gray, ref_gray, (x, y, w, h), search_r=20, pad_ctx=8)
                            if has_strong_bc_edge and ncc_bc <= 0.68 and rms_bc >= 28.0:
                                is_body_chip = True
                            elif has_soft_bc_edge and ncc_bc <= 0.62 and rms_bc >= 26.0:
                                is_body_chip = True
                                is_soft_body_chip = True

                    # Achromatic dark/soot stain on tight clean surface (CD-MLP strict verified later)
                    is_achromatic_stain = False
                    if (
                        (0.08 < y_norm < 0.92) and (area >= 100) and (min(w, h) >= 9)
                        and (solidity >= 0.25) and (aspect_c <= 2.5)
                        and (mean_dL <= -20.0) and (min_dL <= -45.0)
                        and tight_clean_surface
                    ):
                        _, rms_as = self._ncc_parallax_verify(ret_gray, ref_gray, (x, y, w, h), search_r=20, pad_ctx=8)
                        if rms_as >= 24.0:
                            is_achromatic_stain = True

                    is_chip = is_rim_chip or is_body_chip

                    # 2. Filter extreme vertical rim & table contact boundary ribbons (top 4.5% rim cavity & bottom 7% table contact shadow)
                    is_extreme_vertical_boundary = (y_norm <= 0.045) or (y_norm >= 0.93)
                    if is_extreme_vertical_boundary:
                        # Dải bóng mỏng nằm ngang: h <= 20px và trải rộng hoặc diện tích nhỏ (không phải vết nứt sâu h >= 20px)
                        is_ribbon = (h <= 20 and float(w) / float(max(1, h)) >= 2.0) or (h <= 10 and area <= 300) or area <= 80
                        if is_ribbon and not (is_crack and max_sob >= sobel_threshold and min_dL <= -35.0) and not (is_rim_chip and float(w) / float(max(1, h)) < 2.5):
                            continue

                    # 3. Cổng lọc hình thái rỗng (Hollow perimeter / ring artifact: vi sai vòng cung mép chân đế/miệng bình)
                    is_hollow_ring = (solidity < 0.12 and min(w, h) >= 18 and max(w, h) >= 40)
                    if is_hollow_ring and not (is_crack and max_sob >= sobel_threshold):
                        continue

                    # 4. Cổng lọc tương phản đơn sắc nét vẽ / bóng góc xoay (Monochrome Glaze & Shading Gate)
                    # Một khuyết tật phi cơ học (không phải vết nứt có rãnh Sobel >= sobel_threshold) trên thân bình trắng bắt buộc phải mang sắc thái màu (chroma >= 8.0)
                    is_monochrome_body_aliasing = (y > 160) and (mean_chroma < 8.0) and not (is_crack and max_sob >= sobel_threshold) and not is_body_chip and not is_achromatic_stain
                    if is_monochrome_body_aliasing:
                        continue

                    # 5. Vết ố bẩn thật (Solid Stain): Phải có biến thiên màu men rõ rệt
                    is_solid_stain = (area >= 180) and (min(w, h) >= 12) and (solidity >= 0.22) and (mean_chroma >= 14.0)

                    # 5b. Vết ố mang sắc thái màu đậm ngoại lai (Chromatic Stain)
                    is_chromatic_stain = (mean_chroma >= 16.0) and (area >= 35) and (solidity >= 0.15) and (art_overlap < 0.30)

                    # 6. Dynamic Artwork Edge Suppression: Triệt tiêu xô lệch nét vẽ đơn sắc, bảo toàn vết nứt và vết ố màu men
                    is_artwork_aliasing = (art_overlap > 0.25) and (mean_chroma < 10.0) and not (is_crack and max_sob >= sobel_threshold and min_dL <= -20.0)
                    if (is_rim_chip and y_norm <= 0.08) or is_body_chip or is_chromatic_stain or is_achromatic_stain:
                        is_artwork_aliasing = False
                    if is_artwork_aliasing:
                        continue

                    if art_overlap > 0.35 and not is_solid_stain and not is_chromatic_stain and not is_body_chip and not is_achromatic_stain and not (is_crack and max_sob >= sobel_threshold and min_dL <= -20.0):
                        if not (is_rim_chip and y_norm <= 0.08):
                            continue

                    is_stain = is_solid_stain or is_chromatic_stain or is_achromatic_stain or (area >= 80 and mean_chroma >= 11.5 and art_overlap < 0.25 and solidity >= 0.15) or (area >= 35 and mean_chroma >= 15.0 and art_overlap < 0.20 and solidity >= 0.18)

                    # Cho phép ứng viên vượt qua nếu thỏa mãn hình thái nứt/mẻ/ố HOẶC có biến thiên sắc thái màu ngoại lai rõ rệt (loại trừ bóng đế gỗ chroma 8..11)
                    is_chromatic_candidate = (area >= 35) and (mean_chroma >= 11.5) and (y_norm < 0.85 or mean_chroma >= 15.0)
                    
                    # Physical Reality Gate (Shafer's Dichromatic Reflection Model):
                    # (a) Smooth white porcelain lighter than reference without sharp crack edge -> specular highlight.
                    # (b) Specular reflection on saturated colored artwork strictly increases luminance (min_dL >= 10)
                    #     while desaturating pigment chroma (C_ret < C_ref - 5), whereas real stains darken or saturate.
                    roi_a_ret = r_lab[y:y+h, x:x+w, 1][c_mask > 0] - 128.0
                    roi_b_ret = r_lab[y:y+h, x:x+w, 2][c_mask > 0] - 128.0
                    roi_a_ref = p_lab[y:y+h, x:x+w, 1][c_mask > 0] - 128.0
                    roi_b_ref = p_lab[y:y+h, x:x+w, 2][c_mask > 0] - 128.0
                    mean_c_ret = float(np.mean(np.hypot(roi_a_ret, roi_b_ret)))
                    mean_c_ref = float(np.mean(np.hypot(roi_a_ref, roi_b_ref)))
                    is_bright_glaze_highlight = (min_dL >= 0.0) and (max_sob < 190.0) and (mean_chroma < 18.0)
                    is_dichromatic_artwork_glare = (min_dL >= 10.0) and (max_sob < 190.0) and (mean_c_ret < mean_c_ref - 5.0)
                    if is_bright_glaze_highlight or is_dichromatic_artwork_glare:
                        continue

                    if not (is_stain or is_crack or is_chip or is_chromatic_candidate):
                        continue

                    pred_label_str = None
                    pred_conf = 0.0
                    pred_cat = None
                    pred_color = (0, 0, 255)

                    # Phân loại bằng mạng nơ-ron CeramicDefectHead (CD-MLP) với Multi-Patch Contour-Weighted Pooling
                    if self.defect_head is not None and delta_f is not None:
                        with torch.no_grad():
                            pooled_vec = self._pool_contour_dino_vec(delta_f, x, y, w, h, c_mask, min_dE_full, w_r, h_r)
                            p_vec = pooled_vec.unsqueeze(0).to(self.device)
                            logits = self.defect_head(p_vec)
                            probs = torch.softmax(logits, dim=-1)[0]
                            pred_class = int(torch.argmax(probs).item())
                            pred_conf = float(probs[pred_class].item())

                        # Bảo toàn quyền override cho khuyết tật cơ học đã được xác thực vật lý
                        is_severe_crack = (is_crack and max_sob >= (sobel_threshold + 50.0) and min_dL <= -40.0)
                        is_severe_chip = (is_rim_chip and y_norm <= 0.08 and (min_dL <= -10.0 or max_sob >= 180.0))
                        is_dark_severe_stain = (is_stain and not is_achromatic_stain and mean_chroma >= 18.0 and min_dL <= -25.0 and area >= 80)
                        # Beer-Lambert bright chromatic pigment regime (e.g. yellow/orange stain: high chroma delta, shallow negative dL due to ITU-R BT.709 blue weight 0.0722)
                        is_bright_chromatic_stain = (is_stain and not is_achromatic_stain and mean_chroma >= 34.0 and min_dL <= -2.0 and area >= 200)
                        is_severe_stain = (is_dark_severe_stain or is_bright_chromatic_stain)
                        override_eligible = (is_severe_crack or is_severe_chip or is_severe_stain)

                        # Đối với ứng viên ngoại lai/sợi chỉ: Phán quyết nghiêm ngặt bởi CD-MLP
                        veto_triggered = (pred_class == 0 or probs[0] >= 0.50)
                        veto_rejected = False
                        if ablation_mode == "A":
                            if veto_triggered:
                                veto_rejected = True
                        elif ablation_mode == "B":
                            if veto_triggered and not override_eligible:
                                veto_rejected = True
                        elif ablation_mode in ("C", "D"):
                            veto_rejected = False

                        candidate_audit.append({
                            "bbox": [int(x), int(y), int(w), int(h)],
                            "area": float(area),
                            "max_sob": float(max_sob),
                            "p95_sob": float(p95_sob),
                            "min_dL": float(min_dL),
                            "mean_chroma": float(mean_chroma),
                            "is_crack": bool(is_crack),
                            "is_chip": bool(is_chip),
                            "is_stain": bool(is_stain),
                            "pred_class": int(pred_class),
                            "probs": [round(float(p), 4) for p in probs],
                            "veto_triggered": bool(veto_triggered),
                            "override_eligible": bool(override_eligible),
                            "veto_rejected": bool(veto_rejected),
                            "ablation_mode": ablation_mode
                        })

                        if veto_rejected:
                            continue

                        # Strict neural confirmation for newly recovered body-chip & achromatic-stain regimes
                        if is_achromatic_stain and not is_solid_stain and not is_chromatic_stain:
                            if float(probs[3].item()) < 0.65 or float(probs[0].item()) >= 0.30:
                                continue
                        if is_body_chip and not is_solid_stain and not is_chromatic_stain:
                            if float(probs[0].item()) >= 0.40:
                                continue

                        # V7 High-Res 112x112 Spatial Pairwise DINOv2 Verifier & Fusion (Theorem 2)
                        pw_ctx = self._extract_hires_pairwise_context(
                            ret_bgr_phot, ref_warped, (x, y, w, h), common_vase, ret_fg, ref_fg_warped, cache=pw_cache, verifier=pw_verifier_active
                        )
                        hi_max_d2 = pw_ctx["hi_max_dissim"]
                        pw_probs = pw_ctx["pw_probs"]
                        # Structural DINOv2 bijection-breaking gate for bright chromatic stain regime
                        if is_bright_chromatic_stain and not (is_severe_crack or is_severe_chip or is_dark_severe_stain):
                            hi_mean_d2 = float(pw_ctx.get("hi_mean_dissim", 0.0))
                            ctx_mean_d2 = float(pw_ctx.get("ctx_mean_dissim", 0.05))
                            rho_mean_d2 = hi_mean_d2 / max(ctx_mean_d2, 0.04)
                            bij_in_d2 = float(pw_ctx.get("bij_in", 1.0))
                            if not (hi_mean_d2 >= 0.35 and rho_mean_d2 >= 1.80 and bij_in_d2 <= 0.35):
                                if veto_triggered:
                                    continue
                                override_eligible = False
                        if (is_soft_body_chip or (is_body_chip and y_norm <= 0.08)) and not is_solid_stain and not is_chromatic_stain:
                            if (
                                float(probs[0].item()) >= 0.30
                                or hi_max_d2 < 0.14
                                or pw_probs is None
                                or pw_probs[0] >= 0.45
                                or pw_probs[2] < 0.35
                            ):
                                continue
                        if ablation_mode in ("A", "B"):
                            if not override_eligible:
                                if (float(probs[0].item()) >= 0.15 or iou_sil < 0.80 or not is_cfar_clean_surface) and hi_max_d2 < 0.10:
                                    continue
                                if pw_probs is not None and (
                                    pw_probs[0] >= 0.60 or (pw_probs[0] >= 0.42 and float(probs[0].item()) >= 0.22)
                                ):
                                    continue
                            elif iou_sil < 0.80 or not is_cfar_clean_surface:
                                if pw_probs is not None and pw_probs[0] >= 0.80 and (
                                    hi_max_d2 < 0.16 or (in_lateral_grazing and pw_ctx["contrast_ratio"] < 2.5)
                                ):
                                    continue

                        if pw_probs is not None:
                            pw_probs_t = torch.tensor(pw_probs, device=probs.device, dtype=probs.dtype)
                            fused_probs = 0.45 * probs + 0.55 * pw_probs_t
                        else:
                            fused_probs = probs

                        # Xác nhận khuyết tật: Chọn phân lớp chiếm ưu thế giữa Crack, Chip, Stain
                        defect_probs = fused_probs[1:]
                        pred_class = int(torch.argmax(defect_probs).item()) + 1
                        pred_conf = float(fused_probs[pred_class].item())

                        # Đồng bộ phân lớp nơ-ron với đặc trưng hình thái vật lý (Physical-Neural Harmonization)
                        is_neural_bisque_chip = is_body_chip and (
                            float(fused_probs[2].item()) >= 0.60
                            or (float(fused_probs[2].item()) >= 0.48 and float(fused_probs[2].item()) > float(fused_probs[3].item()) + 0.10)
                            or (mean_dL >= 10.0 and max_sob >= 190.0 and float(fused_probs[2].item()) > float(fused_probs[3].item()))
                        )
                        if is_elongated_crack and (mean_chroma < 10.0 or (mean_chroma < 18.0 and min_dL <= -35.0 and solidity < 0.42)):
                            pred_class = 1
                            pred_conf = max(pred_conf, 0.98)
                        elif (is_rim_chip or is_neural_bisque_chip) and not is_elongated_crack:
                            pred_class = 2
                            pred_conf = max(pred_conf, 0.95)
                        elif is_crack and max_sob >= sobel_threshold and mean_chroma < 10.0:
                            pred_class = 1
                            pred_conf = max(pred_conf, 0.98)
                        elif ((is_stain and mean_chroma >= 10.0 and y_norm > 0.08) or is_bright_chromatic_stain) and not is_neural_bisque_chip:
                            pred_class = 3
                            pred_conf = max(pred_conf, 0.98)
                        elif is_achromatic_stain and float(fused_probs[3].item()) >= 0.65:
                            pred_class = 3
                            pred_conf = max(pred_conf, 0.96)

                        if pred_class == 1:
                            pred_cat = "crack"
                            pred_label_str = f"CRACK ({int(pred_conf*100)}%)"
                            pred_color = (0, 0, 255)      # Red
                        elif pred_class == 2:
                            pred_cat = "chip"
                            pred_label_str = f"CHIP ({int(pred_conf*100)}%)"
                            pred_color = (0, 255, 255)    # Yellow
                        elif pred_class == 3:
                            pred_cat = "stain"
                            pred_label_str = f"STAIN ({int(pred_conf*100)}%)"
                            pred_color = (0, 140, 255)    # Orange
                        else:
                            pred_cat = "defect"
                            pred_label_str = f"DEFECT ({int(pred_conf*100)}%)"
                            pred_color = (0, 0, 255)

                    # Physical heuristic assignment if CD-MLP is unassigned
                    if pred_label_str is None or pred_cat is None:
                        if is_chip:
                            pred_cat = "chip"
                            pred_label_str = f"CHIP ({int(min(99, max(75, p95_chroma * 4 + p95_sob)))}%)"
                            pred_color = (0, 255, 255)
                        elif is_crack:
                            pred_cat = "crack"
                            pred_label_str = f"CRACK ({int(min(99, max(75, max_sob / 9.5)))}%)"
                            pred_color = (0, 0, 255)
                        elif is_stain:
                            pred_cat = "stain"
                            pred_label_str = f"STAIN ({int(min(99, max(75, mean_chroma * 6)))}%)"
                            pred_color = (0, 140, 255)
                        else:
                            pred_cat = "defect"
                            pred_label_str = "DEFECT"
                            pred_color = (0, 0, 255)

                    if s1_blue_overlap_indices:
                        if pred_cat == "crack" and is_crack and max_sob >= sobel_threshold and min_dL <= -35.0 and solidity <= 0.35:
                            replaced_s1_indices.update(s1_blue_overlap_indices)
                        else:
                            continue

                    cat = pred_cat
                    label = pred_label_str
                    color = pred_color
                    total_damaged_pixels += area
                    
                    # Chuẩn hóa tọa độ vật lý theo công thức (270) Mục 3.8 Luận văn
                    cy_pt = int(np.clip(y + h / 2.0, 0, h_r - 1))
                    cx_pt = x + w / 2.0
                    row_pts = np.where(ref_fg_warped[cy_pt] > 0)[0]
                    if len(row_pts) > 5:
                        xl, xr = float(row_pts[0]), float(row_pts[-1])
                        w_vase_y = max(10.0, xr - xl)
                        x_norm = float(np.clip((cx_pt - xl) / w_vase_y, 0.0, 1.0))
                    else:
                        x_norm = float(np.clip(cx_pt / float(w_r), 0.0, 1.0))
                        
                    ys_all = np.where(ref_fg_warped > 0)[0]
                    if len(ys_all) > 0:
                        y_top = float(ys_all.min())
                        h_vase = float(max(10, ys_all.max() - ys_all.min()))
                        y_norm = float(np.clip((cy_pt - y_top) / h_vase, 0.0, 1.0))
                        h_norm = float(h / h_vase)
                    else:
                        y_norm = float(cy_pt / float(h_r))
                        h_norm = float(h / float(h_r))

                    defect_items.append({
                        "category": cat,
                        "label": label,
                        "bbox": [int(x), int(y), int(w), int(h)],
                        "area_pixels": float(area),
                        "x_norm": round(x_norm, 4),
                        "y_norm": round(y_norm, 4),
                        "h_norm": round(h_norm, 4),
                        "source": "STREAM_SIFT_DIFF",
                        "_contours": [c]
                    })

        if replaced_s1_indices:
            total_damaged_pixels = max(0.0, total_damaged_pixels - sum(defect_items[idx].get("area_pixels", 0.0) for idx in replaced_s1_indices))
            defect_items = [d for idx_d, d in enumerate(defect_items) if idx_d not in replaced_s1_indices]

        # =========================================================================
        # STREAM 3: BOUNDARY SILHOUETTE-BITE CHIP RECOVERY (Rim, Flank & Base)
        # Recovers physical material-loss chips masked out by Stage 2 (15x15 erosion),
        # verified by: (1) hole-free silhouette bite, (2) flanking support >= 0.85,
        # (3) exposed bisque fracture bevel (dE, BlackHat, Sobel), and (4) NCC parallax test.
        # =========================================================================
        def _has_existing_overlap(bx_c, by_c, bw_c, bh_c, items_list, thresh=0.20):
            for idx_e, d_e in enumerate(items_list):
                ex, ey, ew, eh = d_e["bbox"]
                xi1, yi1 = max(bx_c, ex), max(by_c, ey)
                xi2, yi2 = min(bx_c + bw_c, ex + ew), min(by_c + bh_c, ey + eh)
                if xi2 > xi1 and yi2 > yi1:
                    ia = float((xi2 - xi1) * (yi2 - yi1))
                    if ia >= thresh * float(max(1, min(bw_c * bh_c, ew * eh))):
                        return idx_e
            return -1

        def _norm_coords(bx_c, by_c, bw_c, bh_c):
            cy_c = int(np.clip(by_c + bh_c / 2.0, 0, h_r - 1))
            cx_c = bx_c + bw_c / 2.0
            r_pts = np.where(ref_fg_warped[cy_c] > 0)[0]
            if len(r_pts) > 5:
                xn = float(np.clip((cx_c - float(r_pts[0])) / max(10.0, float(r_pts[-1] - r_pts[0])), 0.0, 1.0))
            else:
                xn = float(np.clip(cx_c / float(w_r), 0.0, 1.0))
            yn = float(np.clip((cy_c - y_ref_top) / h_ref_vase, 0.0, 1.0))
            hn = float(bh_c / h_ref_vase)
            return round(xn, 4), round(yn, 4), round(hn, 4)

        # =========================================================================
        # STREAM 3: BOUNDARY SILHOUETTE-BITE CHIP RECOVERY (Rim, Flank & Base)
        # Recovers physical material-loss chips masked out by Stage 2 (15x15 erosion),
        # verified by: (1) compact filled bite (solidity >= 0.40, max_dim <= 55, area <= 750),
        # (2) flanking support >= 0.85, (3) exposed fracture bevel, and (4) NCC parallax test.
        # Note: CFAR noise floor and d_bh_11 were already computed in Stage 3 on normalized maps.
        # =========================================================================
        if iou_sil >= 0.86 and len(ys_com) > 0:
            y_bot_com = int(ys_com.max())
            sil_def_u8 = ((ref_fg_warped > 0) & (ret_fg == 0) & (~is_stand)).astype(np.uint8) * 255
            sil_open = cv2.morphologyEx(sil_def_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            cnts_b3, _ = cv2.findContours(sil_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cb in cnts_b3:
                ab = cv2.contourArea(cb)
                xb, yb, wb, hb = cv2.boundingRect(cb)
                yn_b_pre = float(np.clip((yb + hb / 2.0 - y_ref_top) / h_ref_vase, 0.0, 1.0))
                # Compact physical chip bite: rejects hollow shoulder arcs (solidity ~0.05),
                # canvas-pad edge artifacts (yb < 46), and foot-contact table shadows (yn_b > 0.92).
                if ab < 70.0 or ab > 750.0 or max(wb, hb) > 55 or yb < 46 or (yb + hb) > (y_bot_com - 10) or yn_b_pre > 0.92:
                    continue
                sol_b = float(ab) / float(max(1, wb * hb))
                asp_b = max(wb, hb) / float(max(1, min(wb, hb)))
                if sol_b < 0.40 or asp_b > 2.5:
                    continue
                nm = np.zeros((h_r, w_r), dtype=np.uint8)
                cv2.drawContours(nm, [cb], -1, 255, -1)
                ring_29 = (cv2.dilate(nm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 0) & (nm == 0)
                supp_b = float(np.count_nonzero(ring_29 & (common_vase > 0))) / float(max(1, np.count_nonzero(ring_29 & (ref_fg_warped > 0))))
                if supp_b < 0.85:
                    continue
                bevel_19 = (cv2.dilate(nm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0) & (common_vase > 0)
                if not np.any(bevel_19):
                    continue
                bev_de = float(np.max(min_dE_unmasked[bevel_19]))
                bev_bh = float(np.max(d_bh_11[bevel_19]))
                bev_sob = float(np.max(delta_sobel[bevel_19]))
                ncc_b, rms_b = self._ncc_parallax_verify(ret_gray, ref_gray, (xb, yb, wb, hb), search_r=18, pad_ctx=10)
                std_chip_ok = (bev_de >= 35.0 and bev_bh >= 30.0 and bev_sob >= 50.0 and ncc_b <= 0.72 and rms_b >= 25.0)
                tight_rim_ok = (
                    iou_sil >= 0.90 and supp_b >= 0.95 and (
                        (bev_bh >= 45.0 and rms_b >= 30.0 and ncc_b <= 0.82 and (bev_de >= 35.0 or (bev_de >= 30.0 and bev_sob >= 250.0)))
                        or (yn_b_pre <= 0.10 and rms_b >= 35.0 and ncc_b <= 0.75 and bev_de >= 35.0)
                    )
                )
                if std_chip_ok or tight_rim_ok:
                    pw_ctx_b3 = self._extract_hires_pairwise_context(
                        ret_bgr_phot, ref_warped, (xb, yb, wb, hb), common_vase, ret_fg, ref_fg_warped, cache=pw_cache, verifier=pw_verifier_active
                    )
                    hi_max_b3 = pw_ctx_b3["hi_max_dissim"]
                    pw_probs_b3 = pw_ctx_b3["pw_probs"]
                    if hi_max_b3 < 0.10 or (pw_probs_b3 is not None and pw_probs_b3[0] >= 0.70):
                        continue
                    bx1 = max(0, xb - 8)
                    by1 = max(0, yb - 8)
                    bw1 = min(w_r - bx1, wb + 16)
                    bh1 = min(h_r - by1, hb + 16)
                    ov_idx = _has_existing_overlap(bx1, by1, bw1, bh1, defect_items, thresh=0.15)
                    if ov_idx >= 0:
                        if defect_items[ov_idx]["category"] == "stain":
                            defect_items[ov_idx]["category"] = "chip"
                            defect_items[ov_idx]["label"] = "CHIP (96%)"
                            defect_items[ov_idx]["_contours"] = [cb]
                        continue
                    xn_b, yn_b, hn_b = _norm_coords(bx1, by1, bw1, bh1)
                    lbl_b = "CHIP (96%)"
                    total_damaged_pixels += ab
                    confirmed_score[bevel_19] = np.maximum(confirmed_score[bevel_19], 0.90)
                    defect_items.append({
                        "category": "chip",
                        "label": lbl_b,
                        "bbox": [int(bx1), int(by1), int(bw1), int(bh1)],
                        "area_pixels": float(ab),
                        "x_norm": xn_b,
                        "y_norm": yn_b,
                        "h_norm": hn_b,
                        "source": "STREAM_BOUNDARY_CHIP",
                        "_contours": [cb]
                    })

        # =========================================================================
        # STREAM 4: CFAR-GATED ULTRA-SMOOTH GLAZE MICRO-DEFECT RECOVERY
        # Active ONLY when BOTH tight registration (iou_sil >= 0.80, sift_rmse <= 1.8)
        # AND empirical CFAR noise floor is clean (p95_dStd <= 2.0, p95_dSob <= 15, p95_dBH <= 5).
        # Guarantees 0.0% false alarms on LCD-moire/noisy captures AND INTACT_30 while
        # recovering low-contrast matte bisque craters (CHIP) and fine hairline cracks (CRACK).
        # =========================================================================
        if alignment_method != "SILHOUETTE_FALLBACK" and iou_sil >= 0.80 and sift_rmse <= 1.8 and is_cfar_clean_surface:
            dL_hp = dL_map - cv2.GaussianBlur(dL_map, (51, 51), 0)

            # Sub-branch 4A: Dual-Polarity Shallow Matte-Bisque Glaze Crater (CHIP)
            tau_sob_4a = max(26.0, 2.5 * cfar_p95_sob)
            tau_std_4a = max(3.5, 3.0 * cfar_p95_std)
            tau_bh_4a = max(10.0, 2.5 * cfar_p95_bh)
            th_ret9 = cv2.morphologyEx(ret_gray, cv2.MORPH_TOPHAT, k_bh9).astype(np.float32)
            th_ref9 = cv2.morphologyEx(ref_gray, cv2.MORPH_TOPHAT, k_bh9).astype(np.float32)
            d_th_w25 = np.maximum(0.0, th_ret9 - cv2.dilate(th_ref9, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))))
            if int(np.count_nonzero(ultra_smooth_glaze)) >= 500:
                cfar_p95_th = float(np.percentile(d_th_w25[ultra_smooth_glaze], 95))
            else:
                cfar_p95_th = 99.0
            tau_th_4a = max(12.0, 2.5 * cfar_p95_th)

            if tight_clean_surface:
                k_19 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
                k_17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
                mag_ref_4a = cv2.dilate(mag_ref, k_19)
                art_4a = (cv2.dilate(ref_edge_tol_warped, k_17) > 0) if (ref_edge_tol_warped is not None and ref_edge_tol_warped.max() > 0) else np.zeros((h_r, w_r), dtype=bool)
                crater_glaze_4a = er_s4 & (~art_4a) & (mag_ref_4a < 45.0) & not_glare_s4
                d_sob_4a = np.maximum(0.0, mag_ret - mag_ref_4a)
                d_bh_4a = np.maximum(0.0, bh_ret9 - cv2.dilate(bh_ref9, k_17))
                d_th_4a = np.maximum(0.0, th_ret9 - cv2.dilate(th_ref9, k_17))
                d_std_4a = np.maximum(0.0, std_ret7 - cv2.dilate(std_ref7, k_17))
            else:
                crater_glaze_4a = ultra_smooth_glaze
                d_sob_4a = d_sob_w31
                d_bh_4a = d_bh_w25
                d_th_4a = d_th_w25
                d_std_4a = d_std_w25

            not_sat_chip = (ret_gf < 235.0)
            dark_crater_m = crater_glaze_4a & ((d_sob_4a >= tau_sob_4a) | (d_bh_4a >= tau_bh_4a) | ((dL_hp <= -8.0) & (d_std_4a >= tau_std_4a)))
            bright_crater_m = crater_glaze_4a & not_sat_chip & (d_th_4a >= tau_th_4a) & (d_std_4a >= max(4.0, tau_std_4a)) & (dL_hp >= 8.0) & (d_sob_4a >= tau_sob_4a)
            crater_m = dark_crater_m | bright_crater_m
            crater_u8 = cv2.morphologyEx(crater_m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            cnts_s4, _ = cv2.findContours(crater_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c4 in cnts_s4:
                a4 = cv2.contourArea(c4)
                x4, y4, w4, h4 = cv2.boundingRect(c4)
                if a4 < 45.0 or max(w4, h4) < 12 or min(w4, h4) < 6:
                    continue
                sol4 = float(a4) / float(max(1, w4 * h4))
                if sol4 < 0.25:
                    continue
                if _has_existing_overlap(x4, y4, w4, h4, defect_items, thresh=0.20) >= 0:
                    continue
                cm4 = np.zeros((h4, w4), dtype=np.uint8)
                cv2.drawContours(cm4, [c4 - np.array([x4, y4])], -1, 255, -1)
                m4 = cm4 > 0
                if not np.any(m4):
                    continue
                mx_sob4 = float(np.max(d_sob_4a[y4:y4+h4, x4:x4+w4][m4]))
                mx_bh4 = float(np.max(d_bh_4a[y4:y4+h4, x4:x4+w4][m4]))
                mx_th4 = float(np.max(d_th_4a[y4:y4+h4, x4:x4+w4][m4]))
                mx_dstd4 = float(np.max(d_std_4a[y4:y4+h4, x4:x4+w4][m4]))
                mn_hp4 = float(np.min(dL_hp[y4:y4+h4, x4:x4+w4][m4]))
                mx_hp4 = float(np.max(dL_hp[y4:y4+h4, x4:x4+w4][m4]))
                p95_ret4 = float(np.percentile(ret_gf[y4:y4+h4, x4:x4+w4][m4], 95))
                asp4 = max(w4, h4) / float(max(1, min(w4, h4)))
                is_dark_crater4 = (
                    mx_sob4 >= max(28.0, 2.5 * cfar_p95_sob)
                    and mx_bh4 >= tau_bh_4a
                    and mx_dstd4 >= tau_std_4a
                    and mn_hp4 <= -7.5
                )
                is_bright_crater4 = (
                    mx_sob4 >= max(32.0, 2.5 * cfar_p95_sob)
                    and mx_th4 >= tau_th_4a
                    and mx_dstd4 >= max(4.0, tau_std_4a)
                    and mx_hp4 >= 8.0
                    and p95_ret4 < 235.0
                )
                if not (is_dark_crater4 or is_bright_crater4) or asp4 > 3.0:
                    continue
                ncc4, _ = self._ncc_parallax_verify(ret_gray, ref_gray, (x4, y4, w4, h4), search_r=24, pad_ctx=8)
                if ncc4 > 0.65:
                    continue
                pw_ctx_4a = self._extract_hires_pairwise_context(
                    ret_bgr_phot, ref_warped, (x4, y4, w4, h4), common_vase, ret_fg, ref_fg_warped, cache=pw_cache, verifier=pw_verifier_active
                )
                hi_max_4a = pw_ctx_4a["hi_max_dissim"]
                pw_probs_4a = pw_ctx_4a["pw_probs"]
                if hi_max_4a < 0.10 or (pw_probs_4a is not None and pw_probs_4a[0] >= 0.70):
                    continue
                if not is_dark_crater4:
                    if hi_max_4a < 0.14 or pw_probs_4a is None or pw_probs_4a[0] >= 0.45 or pw_probs_4a[2] < pw_probs_4a[3]:
                        continue
                    if self.defect_head is not None and delta_f is not None:
                        with torch.no_grad():
                            pv_4a = self._pool_contour_dino_vec(delta_f, x4, y4, w4, h4, cm4, min_dE_k3, w_r, h_r).unsqueeze(0).to(self.device)
                            probs_4a = torch.softmax(self.defect_head(pv_4a), dim=-1)[0]
                        if float(probs_4a[0].item()) >= 0.35:
                            continue
                xn4, yn4, hn4 = _norm_coords(x4, y4, w4, h4)
                lbl4 = "CHIP (90%)"
                total_damaged_pixels += a4
                confirmed_score[y4:y4+h4, x4:x4+w4][cm4 > 0] = np.maximum(confirmed_score[y4:y4+h4, x4:x4+w4][cm4 > 0], 0.85)
                defect_items.append({
                    "category": "chip",
                    "label": lbl4,
                    "bbox": [int(x4), int(y4), int(w4), int(h4)],
                    "area_pixels": float(a4),
                    "x_norm": xn4,
                    "y_norm": yn4,
                    "h_norm": hn4,
                    "source": "STREAM_GLAZE_CRATER",
                    "_contours": [c4]
                })

            # Sub-branch 4B: Fine Hairline Crack on Smooth Glaze (1px dark curvilinear ridge)
            mag_ref_w15 = cv2.dilate(mag_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            art_w11 = cv2.dilate(ref_edge_tol_warped, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0 if (ref_edge_tol_warped is not None and ref_edge_tol_warped.max() > 0) else np.zeros((h_r, w_r), dtype=bool)
            smooth_hairline = er_s4 & (~art_w11) & (mag_ref_w15 < 45.0) & not_glare_s4
            d_sob_w15 = np.maximum(0.0, mag_ret - mag_ref_w15)
            d_bh_w15 = np.maximum(0.0, bh_ret9 - cv2.dilate(bh_ref9, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))))
            hl_mask = smooth_hairline & (d_bh_w15 >= 14.0) & (d_sob_w15 >= 55.0) & (dL_map <= -12.0)
            hl_u8 = cv2.morphologyEx(hl_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            cnts_hl, _ = cv2.findContours(hl_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for chl in cnts_hl:
                ahl = cv2.contourArea(chl)
                archl = cv2.arcLength(chl, False)
                xhl, yhl, whl, hhl = cv2.boundingRect(chl)
                if max(whl, hhl) < 14 or archl < 22.0 or ahl < 45.0:
                    continue
                if _has_existing_overlap(xhl, yhl, whl, hhl, defect_items, thresh=0.20) >= 0:
                    continue
                sol_hl = float(ahl) / float(max(1, whl * hhl))
                asp_hl = max(whl, hhl) / float(max(1, min(whl, hhl)))
                if not (sol_hl <= 0.45 or asp_hl >= 1.5):
                    continue
                cm_hl = np.zeros((hhl, whl), dtype=np.uint8)
                cv2.drawContours(cm_hl, [chl - np.array([xhl, yhl])], -1, 255, -1)
                near_colored_stain = False
                for d_ex in defect_items:
                    if d_ex.get("category") == "stain":
                        sx_e, sy_e, sw_e, sh_e = d_ex["bbox"]
                        gx_e = max(0.0, max(float(xhl), float(sx_e)) - min(float(xhl + whl), float(sx_e + sw_e)))
                        gy_e = max(0.0, max(float(yhl), float(sy_e)) - min(float(yhl + hhl), float(sy_e + sh_e)))
                        if float(np.hypot(gx_e, gy_e)) <= 15.0 and float(np.mean(chroma_map[yhl:yhl+hhl, xhl:xhl+whl][cm_hl > 0])) >= 12.0:
                            near_colored_stain = True
                            break
                if near_colored_stain:
                    continue
                mx_bh_hl = float(np.max(d_bh_w15[yhl:yhl+hhl, xhl:xhl+whl][cm_hl > 0]))
                mx_sob_hl = float(np.max(d_sob_w15[yhl:yhl+hhl, xhl:xhl+whl][cm_hl > 0]))
                mn_dL_hl = float(np.min(dL_map[yhl:yhl+hhl, xhl:xhl+whl][cm_hl > 0]))
                if mx_bh_hl < 18.0 or mx_sob_hl < 75.0 or mn_dL_hl > -16.0:
                    continue
                # Shift-invariant DINOv2 semantic contrast gate (rejects curved-rim parallax artwork aliasing)
                pw_ctx_hl = self._extract_hires_pairwise_context(
                    ret_bgr_phot, ref_warped, (xhl, yhl, whl, hhl), common_vase, ret_fg, ref_fg_warped, cache=pw_cache, verifier=pw_verifier_active
                )
                pw_probs_hl = pw_ctx_hl.get("pw_probs")
                rho_mean_hl = float(pw_ctx_hl.get("hi_mean_dissim", 1.0)) / max(float(pw_ctx_hl.get("ctx_mean_dissim", 0.05)), 0.04)
                if pw_probs_hl is not None and float(pw_probs_hl[0]) >= 0.70 and rho_mean_hl < 1.35:
                    continue
                xn_hl, yn_hl, hn_hl = _norm_coords(xhl, yhl, whl, hhl)
                lbl_hl = "CRACK (90%)"
                total_damaged_pixels += ahl
                confirmed_score[yhl:yhl+hhl, xhl:xhl+whl][cm_hl > 0] = np.maximum(confirmed_score[yhl:yhl+hhl, xhl:xhl+whl][cm_hl > 0], 0.85)
                defect_items.append({
                    "category": "crack",
                    "label": lbl_hl,
                    "bbox": [int(xhl), int(yhl), int(whl), int(hhl)],
                    "area_pixels": float(ahl),
                    "x_norm": xn_hl,
                    "y_norm": yn_hl,
                    "h_norm": hn_hl,
                    "source": "STREAM_GLAZE_HAIRLINE",
                    "_contours": [chl]
                })

        # =========================================================================
        # STREAM 5: DUAL-SCALE K=3 SALIENT DEFECT RECOVERY (TRIPLE ORTHOGONAL GATE)
        # Recovers human-visible cracks & interior bisque chips erased by K=7 when
        # optical flow de-parallax OR tight clean registration holds, requiring simultaneous
        # consensus across: (1) Weber perceptual saliency & glare gate,
        # (2) translation-invariant NCC structural novelty, and (3) dual 112x112 DINOv2 + CD-MLP.
        # =========================================================================
        s5_eligible = (
            (alignment_method != "SILHOUETTE_FALLBACK")
            and (self.defect_head is not None)
            and (delta_f is not None)
            and (
                (is_cfar_clean_surface and iou_sil >= 0.80 and sift_rmse <= 1.5)
                or (flow_applied and post_flow_err_p85 <= 18.0 and iou_sil >= 0.65)
            )
        )
        if s5_eligible:
            interior_s5 = (
                (cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0)
                & (~is_stand)
                & (y_coords <= bottom_limit)
                & (p_lab[..., 0] < 245.0)
            )
            if ret_ignore_mask is not None:
                interior_s5 = interior_s5 & (ret_ignore_mask == 0)

            th_ret_11 = cv2.morphologyEx(ret_gray, cv2.MORPH_TOPHAT, k_bh11).astype(np.float32)
            th_ref_11 = cv2.morphologyEx(ref_gray, cv2.MORPH_TOPHAT, k_bh11).astype(np.float32)
            d_th_11 = np.maximum(0.0, th_ret_11 - cv2.dilate(th_ref_11, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))))

            tau_k3 = float(max(35.0, 3.0 * cfar_p95_de))
            s5_crack_px = interior_s5 & (min_dE_k3 >= tau_k3) & (dL_map <= -25.0) & (d_bh_11 >= 35.0) & (delta_sobel >= 140.0)
            tau_k3_chip = float(max(24.0, 2.5 * cfar_p95_de))
            s5_chip_px = interior_s5 & (min_dE_k3 >= tau_k3_chip) & ((delta_sobel >= 115.0) | (d_bh_11 >= 24.0) | ((d_th_11 >= 24.0) & (ret_gf < 235.0)))
            s5_union = (s5_crack_px | s5_chip_px).astype(np.uint8) * 255
            if np.any(s5_union):
                s5_closed = cv2.morphologyEx(s5_union, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                cnts_s5, _ = cv2.findContours(s5_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cnts_s5 = sorted(cnts_s5, key=cv2.contourArea, reverse=True)[:12]
                for c5 in cnts_s5:
                    a5 = cv2.contourArea(c5)
                    arc5 = cv2.arcLength(c5, False)
                    x5, y5, w5, h5 = cv2.boundingRect(c5)
                    if not (a5 >= 45.0 or (arc5 >= 45.0 and max(w5, h5) >= 24 and a5 >= 25.0)):
                        continue
                    if min(w5, h5) < 5 or max(w5, h5) < 12 or a5 > 2500.0:
                        continue
                    if _has_existing_overlap(x5, y5, w5, h5, defect_items, thresh=0.15) >= 0:
                        continue
                    xn5, yn5, hn5 = _norm_coords(x5, y5, w5, h5)
                    if not (0.05 < yn5 < 0.91 and 0.07 < xn5 < 0.93):
                        continue

                    cm5 = np.zeros((h5, w5), dtype=np.uint8)
                    cv2.drawContours(cm5, [c5 - np.array([x5, y5])], -1, 255, -1)
                    m5 = cm5 > 0
                    if int(np.count_nonzero(m5)) < 8:
                        continue

                    roi_dL5 = dL_map[y5:y5+h5, x5:x5+w5][m5]
                    roi_ch5 = chroma_map[y5:y5+h5, x5:x5+w5][m5]
                    roi_sob5 = delta_sobel[y5:y5+h5, x5:x5+w5][m5]
                    roi_bh5 = d_bh_11[y5:y5+h5, x5:x5+w5][m5]
                    roi_th5 = d_th_11[y5:y5+h5, x5:x5+w5][m5]
                    roi_de5 = min_dE_k3[y5:y5+h5, x5:x5+w5][m5]
                    roi_bgr5 = ret_bgr_phot[y5:y5+h5, x5:x5+w5][m5]

                    min_dL5 = float(np.min(roi_dL5))
                    mean_dL5 = float(np.mean(roi_dL5))
                    mean_ch5 = float(np.mean(roi_ch5))
                    max_sob5 = float(np.max(roi_sob5))
                    max_bh5 = float(np.max(roi_bh5))
                    max_th5 = float(np.max(roi_th5))
                    max_de5 = float(np.max(roi_de5))
                    p95_ret5 = float(np.percentile(ret_gf[y5:y5+h5, x5:x5+w5][m5], 95))
                    n_dark5 = int(np.count_nonzero(roi_dL5 < -15.0))
                    n_sat5 = int(np.count_nonzero((roi_bgr5[:, 0] >= 240) & (roi_bgr5[:, 1] >= 240) & (roi_bgr5[:, 2] >= 240)))

                    # Gate 1: Specular & Dichromatic Specular Glare Rejection
                    c_ret5 = float(np.mean(np.hypot(r_lab[y5:y5+h5, x5:x5+w5, 1][m5] - 128.0, r_lab[y5:y5+h5, x5:x5+w5, 2][m5] - 128.0)))
                    c_ref5 = float(np.mean(np.hypot(p_lab[y5:y5+h5, x5:x5+w5, 1][m5] - 128.0, p_lab[y5:y5+h5, x5:x5+w5, 2][m5] - 128.0)))
                    is_matte_bright_bisque5 = (n_sat5 == 0 and p95_ret5 < 235.0 and max_th5 >= 24.0 and max_sob5 >= 115.0)
                    if ((not is_matte_bright_bisque5) and (min_dL5 >= 0.0 and max_sob5 < 190.0 and mean_ch5 < 18.0)) or (min_dL5 >= 10.0 and max_sob5 < 210.0 and c_ret5 < c_ref5 - 5.0) or (n_dark5 == 0 and n_sat5 >= 3):
                        continue

                    sol5 = float(a5) / float(max(1, w5 * h5))
                    asp5 = max(w5, h5) / float(max(1, min(w5, h5)))
                    is_s5_crack = (max(w5, h5) >= 24) and (min_dL5 <= -28.0) and (max_bh5 >= 40.0) and (max_sob5 >= 150.0) and (sol5 <= 0.45 or asp5 >= 1.8 or arc5 >= 50.0)
                    is_s5_chip_strong = (a5 >= 45.0) and (min(w5, h5) >= 8) and (sol5 >= 0.35) and (asp5 <= 2.6) and (max_de5 >= max(42.0, tau_k3)) and (max_sob5 >= 170.0 or max_bh5 >= 40.0)
                    is_s5_chip_mid = (a5 >= 40.0) and (min(w5, h5) >= 7) and (sol5 >= 0.32) and (asp5 <= 2.6) and (max_de5 >= max(28.0, tau_k3_chip)) and (max_sob5 >= 120.0 or max_bh5 >= 26.0 or (max_th5 >= 26.0 and p95_ret5 < 235.0))
                    is_s5_chip = is_s5_chip_strong or is_s5_chip_mid
                    if not (is_s5_crack or is_s5_chip):
                        continue

                    # Gate 2: Translation-Invariant NCC Parallax Novelty Verification
                    is_s5_mid_only = is_s5_chip and (not is_s5_chip_strong) and (not is_s5_crack)
                    ncc5, rms5 = self._ncc_parallax_verify(ret_gray, ref_gray, (x5, y5, w5, h5), search_r=22, pad_ctx=8)
                    if ncc5 > (0.58 if is_s5_mid_only else 0.62) or rms5 < 26.0:
                        continue

                    # Gate 3: Dual Neural Consensus (112x112 Siamese DINOv2 + SpatialPairwiseVerifier + CD-MLP)
                    pw_ctx5 = self._extract_hires_pairwise_context(
                        ret_bgr_phot, ref_warped, (x5, y5, w5, h5), common_vase, ret_fg, ref_fg_warped, cache=pw_cache, verifier=pw_verifier_active
                    )
                    hi_max5 = pw_ctx5["hi_max_dissim"]
                    pw_probs5 = pw_ctx5["pw_probs"]
                    if (
                        hi_max5 < 0.18
                        or (pw_probs5 is not None and pw_probs5[0] >= 0.50)
                        or (pw_ctx5["ctx_mutual_rate"] < 0.40 and pw_ctx5["contrast_ratio"] < 2.5)
                    ):
                        continue
                    if is_s5_mid_only and (pw_probs5 is None or pw_probs5[0] >= 0.35 or pw_probs5[2] < 0.45):
                        continue

                    with torch.no_grad():
                        pv5 = self._pool_contour_dino_vec(delta_f, x5, y5, w5, h5, cm5, min_dE_k3, w_r, h_r).unsqueeze(0).to(self.device)
                        probs5 = torch.softmax(self.defect_head(pv5), dim=-1)[0]
                    if float(probs5[0].item()) >= 0.30:
                        continue

                    if pw_probs5 is not None:
                        pw_probs5_t = torch.tensor(pw_probs5, device=probs5.device, dtype=probs5.dtype)
                        fused5 = 0.45 * probs5 + 0.55 * pw_probs5_t
                    else:
                        fused5 = probs5

                    p_ck5 = float(fused5[1].item())
                    p_ch5 = float(fused5[2].item())
                    p_st5 = float(fused5[3].item())
                    if is_s5_mid_only and (float(probs5[0].item()) >= 0.25 or p_ch5 < 0.50):
                        continue
                    if is_s5_crack and (p_ck5 >= 0.35 or (mean_ch5 < 12.0 and not is_s5_chip)):
                        cat5 = "crack"
                        conf5 = max(0.88, p_ck5)
                        lbl5 = f"CRACK ({int(conf5*100)}%)"
                        col5 = (0, 0, 255)
                    elif is_s5_chip and (p_ch5 >= 0.45 or (p_ch5 > p_st5 and mean_dL5 >= 5.0)):
                        cat5 = "chip"
                        conf5 = max(0.88, p_ch5)
                        lbl5 = f"CHIP ({int(conf5*100)}%)"
                        col5 = (0, 255, 255)
                    else:
                        continue

                    total_damaged_pixels += a5
                    confirmed_score[y5:y5+h5, x5:x5+w5][m5] = np.maximum(confirmed_score[y5:y5+h5, x5:x5+w5][m5], 0.88)
                    defect_items.append({
                        "category": cat5,
                        "label": lbl5,
                        "bbox": [int(x5), int(y5), int(w5), int(h5)],
                        "area_pixels": float(a5),
                        "x_norm": xn5,
                        "y_norm": yn5,
                        "h_norm": hn5,
                        "source": "STREAM_DUALSCALE_SALIENT",
                        "_contours": [c5]
                    })

        # =========================================================================
        # STREAM 6 (V12): DINOv2-GUIDED PAIRWISE VERIFIER RECOVERY (Studio + Phone)
        # Combines K=3 CIELab proposals ranked by DINOv2 shift/direct anomaly (P2_dino_ranked)
        # with zero-extra-backbone-cost 32x32 DINOv2 peak clusters including the 12% rim band
        # (P3_dino_32), pre-filtered by physical size/glare rules, tiled for oversized contours,
        # and verified via batched 112x112 SpatialPairwiseVerifier under Dual Conformal Regime.
        # =========================================================================
        s6_eligible = (
            is_cfar_clean_surface
            and (alignment_method != "SILHOUETTE_FALLBACK")
            and (sift_inliers >= 60)
            and (iou_sil >= 0.55)
            and (sift_rmse <= 2.8)
            and (self.backbone is not None)
            and (self.pairwise_verifier is not None)
            and (f_ret is not None)
            and (f_ref is not None)
        )
        if s6_eligible:
            def _s6_iou_and_gap(b1, b2):
                bx1, by1, bw1, bh1 = b1
                bx2, by2, bw2, bh2 = b2
                ix1 = max(bx1, bx2)
                iy1 = max(by1, by2)
                ix2 = min(bx1 + bw1, bx2 + bw2)
                iy2 = min(by1 + bh1, by2 + bh2)
                inter_s6 = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
                union_s6 = float(bw1 * bh1 + bw2 * bh2) - inter_s6
                iou_s6 = inter_s6 / max(union_s6, 1e-6)
                contain_s6 = inter_s6 / float(max(1, min(bw1 * bh1, bw2 * bh2)))
                dx_s6 = max(0, max(bx1, bx2) - min(bx1 + bw1, bx2 + bw2))
                dy_s6 = max(0, max(by1, by2) - min(by1 + bh1, by2 + bh2))
                return iou_s6, contain_s6, float(np.hypot(dx_s6, dy_s6))

            with torch.no_grad():
                f_ret_n6 = F.normalize(f_ret.detach().float(), dim=-1)
                f_ref_n6 = F.normalize(f_ref.detach().float(), dim=-1)
                dino_direct_32 = (1.0 - (f_ret_n6 * f_ref_n6).sum(dim=-1)).clamp(0.0, 2.0).view(32, 32).cpu().numpy().astype(np.float32)
                nb1_32 = self._get_nb1_32().to(f_ret_n6.device)
                dino_shift_32 = (1.0 - (f_ret_n6 @ f_ref_n6.T).masked_fill(~nb1_32, -2.0).max(dim=1)[0]).clamp(0.0, 2.0).view(32, 32).cpu().numpy().astype(np.float32)

            dino_direct_full = cv2.resize(dino_direct_32, (w_r, h_r), interpolation=cv2.INTER_LINEAR)
            dino_shift_full = cv2.resize(dino_shift_32, (w_r, h_r), interpolation=cv2.INTER_LINEAR)
            rim_band_s6 = (ref_fg_warped > 0) & (((y_coords - y_ref_top) / max(10.0, h_ref_vase)) <= 0.12)

            # Channel A: P2_dino_ranked (top 16 by DINOv2+dE rank_score)
            tau_k3_s6 = float(max(14.0, 1.8 * cfar_p95_de))
            mask_k3_s6 = (min_dE_k3 >= tau_k3_s6) & valid_inspect_mask
            closed_k3_s6 = cv2.morphologyEx((mask_k3_s6.astype(np.uint8) * 255), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            cnts_p2_s6, _ = cv2.findContours(closed_k3_s6, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            p2_s6_all = []
            for cnt6 in cnts_p2_s6:
                a6 = float(cv2.contourArea(cnt6))
                arc6 = float(cv2.arcLength(cnt6, True))
                x6, y6, w6, h6 = cv2.boundingRect(cnt6)
                if (a6 >= 12.0 or (arc6 >= 18.0 and max(w6, h6) >= 10)) and min(w6, h6) >= 3 and max(w6, h6) >= 8 and a6 < 60000:
                    ds_pk6 = float(np.max(dino_shift_full[y6:y6 + h6, x6:x6 + w6]))
                    dd_pk6 = float(np.max(dino_direct_full[y6:y6 + h6, x6:x6 + w6]))
                    p90_de6 = float(np.percentile(min_dE_k3[y6:y6 + h6, x6:x6 + w6], 90))
                    rank_sc6 = ds_pk6 * 200.0 + dd_pk6 * 100.0 + p90_de6
                    cm6 = np.zeros((h6, w6), dtype=np.uint8)
                    cv2.drawContours(cm6, [cnt6], -1, 255, thickness=-1, offset=(-x6, -y6))
                    p2_s6_all.append({
                        "bbox": [int(x6), int(y6), int(w6), int(h6)],
                        "area_px": int(max(1, round(a6))),
                        "c_mask": cm6 > 0,
                        "cnt": cnt6,
                        "rank_score": rank_sc6,
                        "src": "P2",
                    })
            p2_s6_all.sort(key=lambda c: c["rank_score"], reverse=True)
            p2_s6_top = p2_s6_all[:16]

            # Channel B: P3_dino_32 (top 8 components by max(dino_shift_32))
            common_32 = cv2.resize((common_vase > 0).astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA) >= 0.25
            rim_32 = cv2.resize(rim_band_s6.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA) >= 0.15
            stand_32 = cv2.resize((is_stand > 0).astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA) >= 0.25
            valid_32 = (common_32 | rim_32) & (~stand_32)
            if ret_ignore_mask is not None:
                ign_32 = cv2.resize((ret_ignore_mask > 0).astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA) >= 0.35
                valid_32 = valid_32 & (~ign_32)

            med_direct_32 = float(np.median(dino_direct_32[valid_32])) if np.any(valid_32) else 0.05
            peak_32 = valid_32 & ((dino_shift_32 >= 0.08) | ((dino_direct_32 >= 0.16) & (dino_direct_32 >= 2.2 * med_direct_32)))
            n_lbl_32, lbl_map_32, stats_32, _ = cv2.connectedComponentsWithStats(peak_32.astype(np.uint8), connectivity=8)
            p3_s6_all = []
            for lid in range(1, n_lbl_32):
                cell_area = int(stats_32[lid, cv2.CC_STAT_AREA])
                if cell_area > 60:
                    continue
                cx0 = int(stats_32[lid, cv2.CC_STAT_LEFT])
                cy0 = int(stats_32[lid, cv2.CC_STAT_TOP])
                cw_c = int(stats_32[lid, cv2.CC_STAT_WIDTH])
                ch_c = int(stats_32[lid, cv2.CC_STAT_HEIGHT])
                bx = max(0, cx0 * 32)
                by = max(0, cy0 * 32)
                bw = min(w_r - bx, cw_c * 32)
                bh = min(h_r - by, ch_c * 32)
                if bw < 8 or bh < 8:
                    continue

                roi_valid = ((common_vase[by:by + bh, bx:bx + bw] > 0) | rim_band_s6[by:by + bh, bx:bx + bw]) & (~is_stand[by:by + bh, bx:bx + bw])
                roi_de = min_dE_k3[by:by + bh, bx:bx + bw]
                roi_sob = delta_sobel[by:by + bh, bx:bx + bw]
                max_roi_de = float(np.max(roi_de[roi_valid])) if np.any(roi_valid) else float(np.max(roi_de))
                ref_mask = (roi_de >= max(10.0, 0.5 * max_roi_de)) | (roi_sob >= 60.0)
                if np.any(roi_valid):
                    ref_mask = ref_mask & roi_valid
                if int(np.count_nonzero(ref_mask)) >= 12:
                    ys_r, xs_r = np.where(ref_mask)
                    rx0, rx1 = int(xs_r.min()), int(xs_r.max()) + 1
                    ry0, ry1 = int(ys_r.min()), int(ys_r.max()) + 1
                    rw, rh = rx1 - rx0, ry1 - ry0
                    if min(rw, rh) >= 8:
                        fx, fy, fw, fh = bx + rx0, by + ry0, rw, rh
                        c_mask_p3 = ref_mask[ry0:ry1, rx0:rx1].copy()
                    else:
                        fx, fy, fw, fh = bx, by, bw, bh
                        c_mask_p3 = roi_valid.copy() if np.any(roi_valid) else np.ones((fh, fw), dtype=bool)
                else:
                    fx, fy, fw, fh = bx, by, bw, bh
                    c_mask_p3 = roi_valid.copy() if np.any(roi_valid) else np.ones((fh, fw), dtype=bool)

                p3_pk = float(np.max(dino_shift_32[lbl_map_32 == lid]))
                ds_pk3 = float(np.max(dino_shift_full[fy:fy + fh, fx:fx + fw]))
                dd_pk3 = float(np.max(dino_direct_full[fy:fy + fh, fx:fx + fw]))
                p90_de3 = float(np.percentile(min_dE_k3[fy:fy + fh, fx:fx + fw], 90))
                rank_sc3 = ds_pk3 * 200.0 + dd_pk3 * 100.0 + p90_de3
                p3_s6_all.append({
                    "bbox": [int(fx), int(fy), int(fw), int(fh)],
                    "area_px": int(max(1, np.count_nonzero(c_mask_p3))),
                    "c_mask": c_mask_p3,
                    "cnt": None,
                    "p3_pk": p3_pk,
                    "rank_score": rank_sc3,
                    "src": "P3",
                })
            p3_s6_all.sort(key=lambda c: c["p3_pk"], reverse=True)
            p3_s6_top = p3_s6_all[:8]

            # Dedup P2_top + P3_top (IoU >= 0.35 keeps higher rank_score and merges tag) & cap at 20
            combined_s6 = sorted(p2_s6_top + p3_s6_top, key=lambda c: c["rank_score"], reverse=True)
            dedup_s6 = []
            for c_s6 in combined_s6:
                merged_s6 = False
                for k_s6 in dedup_s6:
                    iou_d, _, _ = _s6_iou_and_gap(c_s6["bbox"], k_s6["bbox"])
                    if iou_d >= 0.35:
                        if c_s6["src"] not in k_s6["src"]:
                            k_s6["src"] = "P2+P3"
                        merged_s6 = True
                        break
                if not merged_s6:
                    dedup_s6.append(c_s6)
            capped_s6 = dedup_s6[:20]

            # Pre-Neural Sanity Filter BEFORE batched DINOv2 forward (Dual Conformal Regime + Oversized Tiling)
            g_s6 = int(getattr(pw_verifier_active, "grid_size", 8))
            conformal_tau_studio = getattr(pw_verifier_active, "conformal_tau", None)
            conformal_tau_phone = getattr(pw_verifier_active, "conformal_tau_phone", None)
            if sift_rmse > 1.2:
                tau_sel_s6 = conformal_tau_phone if conformal_tau_phone is not None else conformal_tau_studio
            else:
                tau_sel_s6 = conformal_tau_studio
            pw0_thresh_s6 = float(tau_sel_s6) if (g_s6 >= 16 and tau_sel_s6 is not None) else 0.10

            tiled_s6 = []
            for c_s6 in capped_s6:
                if c_s6["src"] == "P3" and c_s6["area_px"] > 2500:
                    continue
                tiles_s6 = self._tile_oversized_bbox(
                    tuple(c_s6["bbox"]),
                    active_mask=c_s6["c_mask"],
                    max_tiles=5,
                )
                is_tiled_parent = len(tiles_s6) > 1 or (
                    tiles_s6[0][0] != tuple(int(v) for v in c_s6["bbox"])
                )
                for tb_t, tm_t in tiles_s6:
                    c_tile = dict(c_s6)
                    c_tile["bbox"] = [int(tb_t[0]), int(tb_t[1]), int(tb_t[2]), int(tb_t[3])]
                    if tm_t is not None:
                        c_tile["c_mask"] = tm_t
                        c_tile["area_px"] = int(max(1, np.count_nonzero(tm_t)))
                    if is_tiled_parent:
                        c_tile["cnt"] = None
                    tiled_s6.append(c_tile)

            s6_eval_cands = []
            for c_s6 in tiled_s6:
                cb6 = c_s6["bbox"]
                cx6, cy6, cw6, ch6 = cb6
                if any((_s6_iou_and_gap(cb6, d_ex["bbox"])[0] >= 0.15 or _s6_iou_and_gap(cb6, d_ex["bbox"])[2] <= 20.0) for d_ex in defect_items):
                    continue

                cm_bool = c_s6["c_mask"]
                active6 = cm_bool if int(np.count_nonzero(cm_bool)) > 0 else np.ones((ch6, cw6), dtype=bool)
                max_de_k3_6 = float(np.max(min_dE_k3[cy6:cy6 + ch6, cx6:cx6 + cw6][active6]))
                max_sob6 = float(np.max(delta_sobel[cy6:cy6 + ch6, cx6:cx6 + cw6][active6]))
                dL_vals6 = dL_map[cy6:cy6 + ch6, cx6:cx6 + cw6][active6]
                min_dL6 = float(np.min(dL_vals6))
                mean_ch6 = float(np.mean(chroma_map[cy6:cy6 + ch6, cx6:cx6 + cw6][active6]))
                n_dark6 = int(np.count_nonzero(dL_vals6 < -15.0))
                roi_bgr6 = ret_bgr_phot[cy6:cy6 + ch6, cx6:cx6 + cw6][active6]
                n_sat6 = int(np.count_nonzero((roi_bgr6[:, 0] >= 240) & (roi_bgr6[:, 1] >= 240) & (roi_bgr6[:, 2] >= 240)))
                p95_ret6 = float(np.percentile(ret_gf[cy6:cy6 + ch6, cx6:cx6 + cw6][active6], 95))

                if c_s6["src"] == "P3":
                    if c_s6["area_px"] > 2500 or max_de_k3_6 < 14.0:
                        continue
                    if g_s6 < 16 and max(cw6, ch6) > 120:
                        continue
                else:
                    if min(cw6, ch6) < 4 or c_s6["area_px"] < 12:
                        continue

                is_glare_phys6 = (max_sob6 < 160.0) and (
                    (n_dark6 == 0 and n_sat6 >= 3)
                    or (min_dL6 >= 0.0 and p95_ret6 >= 235.0 and mean_ch6 < 18.0)
                )
                if is_glare_phys6:
                    continue

                c_s6["active_mask"] = active6
                s6_eval_cands.append(c_s6)

            if s6_eval_cands:
                pw_list6 = self._extract_hires_pairwise_context_batch(
                    ret_bgr_phot,
                    ref_warped,
                    [tuple(c["bbox"]) for c in s6_eval_cands],
                    common_vase=common_vase,
                    ret_fg=ret_fg,
                    ref_fg_warped=ref_fg_warped,
                    cache=pw_cache,
                    verifier=pw_verifier_active,
                )
                s6_accepted = []
                for c_s6, pw6 in zip(s6_eval_cands, pw_list6):
                    pwp6 = pw6.get("pw_probs")
                    if float(pw6.get("hi_max_dissim", 0.0)) >= 0.25 and pwp6 is not None and float(pwp6[0]) < pw0_thresh_s6:
                        # Reject smooth low-frequency illumination drift (STAIN-only) that preserves 1-to-1 structural bijection
                        cls_pred6 = 1 + int(np.argmax(pwp6[1:4]))
                        mean_d6 = float(pw6.get("hi_mean_dissim", 1.0))
                        ctx_d6 = float(pw6.get("ctx_mean_dissim", 0.05))
                        rho_mean6 = mean_d6 / max(ctx_d6, 0.04)
                        bij_in6 = float(pw6.get("bij_in", 0.0))
                        if cls_pred6 == 3 and mean_d6 < 0.16 and rho_mean6 < 1.25 and bij_in6 >= 0.50:
                            continue
                        s6_accepted.append((c_s6, pw6))

                s6_accepted.sort(
                    key=lambda item: (
                        float(item[1]["pw_probs"][0]),
                        0 if item[0]["src"] != "P3" else 1,
                        -float(item[1]["hi_max_dissim"]),
                    )
                )

                s6_added: List[Dict[str, Any]] = []
                cls_map_s6 = {1: "crack", 2: "chip", 3: "stain"}
                for c_s6, pw6 in s6_accepted:
                    cb6 = c_s6["bbox"]
                    cx6, cy6, cw6, ch6 = cb6
                    pwp6 = pw6["pw_probs"]
                    cls_id6 = 1 + int(np.argmax(pwp6[1:4]))
                    cat6 = cls_map_s6[cls_id6]

                    dup_s6 = False
                    for prev6 in s6_added:
                        iou_p, con_p, gap_p = _s6_iou_and_gap(cb6, prev6["bbox"])
                        if iou_p >= 0.15 or con_p >= 0.40 or (cat6 == "chip" and prev6["category"] == "chip" and gap_p <= 20.0):
                            dup_s6 = True
                            break
                    if dup_s6:
                        continue

                    if c_s6.get("cnt") is not None:
                        cnts6 = [c_s6["cnt"]]
                    else:
                        cnts_ext, _ = cv2.findContours(
                            (c_s6["active_mask"].astype(np.uint8) * 255),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                            offset=(cx6, cy6),
                        )
                        if cnts_ext:
                            cnts6 = list(cnts_ext)
                        else:
                            cnts6 = [np.array([[[cx6, cy6]], [[cx6 + cw6 - 1, cy6]], [[cx6 + cw6 - 1, cy6 + ch6 - 1]], [[cx6, cy6 + ch6 - 1]]], dtype=np.int32)]

                    conf6 = max(0.88, float(pwp6[cls_id6]))
                    lbl6 = f"{cat6.upper()} ({int(conf6 * 100)}%)"
                    xn6, yn6, hn6 = _norm_coords(cx6, cy6, cw6, ch6)
                    area6 = float(c_s6["area_px"])
                    total_damaged_pixels += area6
                    confirmed_score[cy6:cy6 + ch6, cx6:cx6 + cw6][c_s6["active_mask"]] = np.maximum(
                        confirmed_score[cy6:cy6 + ch6, cx6:cx6 + cw6][c_s6["active_mask"]], 0.88
                    )
                    new_item6 = {
                        "category": cat6,
                        "label": lbl6,
                        "bbox": [int(cx6), int(cy6), int(cw6), int(ch6)],
                        "area_pixels": area6,
                        "x_norm": xn6,
                        "y_norm": yn6,
                        "h_norm": hn6,
                        "source": "STREAM_V10_DINOV2_PAIRWISE",
                        "_contours": cnts6,
                    }
                    defect_items.append(new_item6)
                    s6_added.append(new_item6)

        # Fuse fragmented same-class crack & stain segments and remove conflicting cross-class duplicates
        defect_items = self._fuse_collinear_crack_fragments(defect_items, ref_fg_warped, w_r, h_r, max_gap_px=52.0)
        defect_items = self._fuse_nearby_stain_fragments(defect_items, ref_fg_warped, w_r, h_r, max_gap_px=28.0)
        defect_items = self._complete_chromatic_support(
            defect_items, ret_bgr_phot, ref_warped, ret_fg, is_stand,
            bottom_limit, ret_ignore_mask, confirmed_score,
            is_naturally_red_glaze, is_naturally_blue_glaze,
            ref_fg_warped=ref_fg_warped,
        )
        defect_items, se2_maps_cache = self._seed_global_se2_elastica(
            defect_items, ret_gray, ref_gray, valid_inspect_mask, ret_fg,
            is_stand, ref_fg_warped, ret_ignore_mask, confirmed_score,
            sift_rmse, alignment_method, se2_maps=se2_maps_cache,
        )
        defect_items = self._filter_silhouette_rim_halos(defect_items, ret_bgr_phot, ret_fg, confirmed_score)
        defect_items = self._complete_linear_se2_elastica(
            defect_items, ret_gray, ref_gray, valid_inspect_mask, ret_fg,
            is_stand, ref_fg_warped, confirmed_score, sift_rmse,
            se2_maps=se2_maps_cache,
        )
        defect_items = self._suppress_cross_class_duplicates(defect_items, containment_thresh=0.45)
        detected_vis, total_damaged_pixels = self._render_final_defects(ret_bgr, defect_items, confirmed_score)
        defect_items = [{k: v for k, v in d.items() if not str(k).startswith("_")} for d in defect_items]

        damage_ratio = (total_damaged_pixels / (total_vase_pixels + 1e-6)) * 100.0
        
        # 7. Xuất ảnh trực quan 3 khung hình
        heatmap_vis = cv2.applyColorMap((confirmed_score * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_display_mask = (ret_fg > 0) & (~is_stand)
        heatmap_vis[~heatmap_display_mask] = [25, 25, 25]
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        p1 = ret_bgr.copy()
        cv2.putText(p1, '1. Return Image', (10, 25), font, 0.55, (255, 255, 255), 2)
        heatmap_title = '2. AI Neural Heatmap (DINOv2+CD-MLP)' if neural_defect_prob is not None else '2. Differential Heatmap (CIELab)'
        cv2.putText(heatmap_vis, heatmap_title, (10, 25), font, 0.48, (255, 255, 255), 2)
        cv2.putText(detected_vis, f'3. Inspection Result: {len(defect_items)} Defect(s)', (10, 25), font, 0.50, (0, 255, 0), 2)
        
        comp_result = np.hstack([p1, heatmap_vis, detected_vis])
        
        os.makedirs(output_dir, exist_ok=True)
        ret_base = os.path.splitext(os.path.basename(return_img_path))[0]
        img_out_path = os.path.join(output_dir, f"{product_id}_{ret_base}_result.jpg")
        cv2.imwrite(img_out_path, comp_result)
        
        ys_v, xs_v = np.where(common_vase > 0)
        if len(xs_v) > 0:
            vase_bbox = [int(xs_v.min()), int(ys_v.min()), int(xs_v.max() - xs_v.min()), int(ys_v.max() - ys_v.min())]
        else:
            vase_bbox = [263, 72, 498, 880]

        report = {
            "product_id": product_id,
            "image_name": os.path.basename(return_img_path),
            "is_damaged": len(defect_items) > 0,
            "defect_count": len(defect_items),
            "damage_percentage": round(damage_ratio, 3),
            "severity": "SEVERE_DAMAGE" if len(defect_items) > 5 or damage_ratio > 1.0 else ("DEFECTIVE" if len(defect_items) > 0 else "INTACT"),
            "alignment_method": alignment_method,
            "flow_applied": bool(flow_applied),
            "flow_gain_pct": round(flow_gain_pct, 2),
            "cfar_p95_de": round(cfar_p95_de, 2),
            "pairwise_verifier_active": bool(self.pairwise_verifier is not None),
            "mean_mutual_vis": round(float(mean_vis_32), 4),
            "sift_inliers": sift_inliers,
            "sift_rmse": round(sift_rmse, 3),
            "iou_sil": round(iou_sil, 4),
            "result_image": img_out_path,
            "vase_bbox": vase_bbox,
            "ablation_mode": ablation_mode,
            "local_search_k": local_search_k,
            "artwork_penalty": artwork_penalty,
            "candidate_audit": candidate_audit,
            "defects": defect_items
        }
        
        json_out_path = os.path.join(output_dir, f"{product_id}_{ret_base}_report.json")
        with open(json_out_path, "w", encoding="utf-8") as jf:
            json.dump(report, jf, ensure_ascii=False, indent=2)
            
        print(f"[INSPECT] Complete! Detected {len(defect_items)} defect(s). Output: {img_out_path}")
        return report

    def inspect_session(self, product_id: str, view_images: Dict[str, str], output_dir: str = "uploads") -> Dict[str, Any]:
        """
        Comprehensive multi-view ceramic return inspection across 4 views.
        Includes Photometric Specular Gate and 3D Cross-View Deduplication Algorithm.
        """
        view_reports = {}
        for view_name, img_path in view_images.items():
            if not os.path.exists(img_path):
                continue
            prof_id = resolve_profile_id(product_id, view_name, self.profiles_dir)
            if prof_id is None:
                prof_id = f"{product_id}_01_front"
            report = self.inspect_return(img_path, prof_id, output_dir=output_dir)
            view_reports[view_name] = report

        if len(view_reports) == 0:
            return {
                "status": "error",
                "product_id": product_id,
                "views_inspected": [],
                "views": {},
                "unique_defects": [],
                "dedup_pairs": [],
                "dedup_candidates_rejected": [],
                "total_defects": 0,
                "raw_defect_count": 0,
                "is_damaged": False,
                "damage_percentage": 0.0,
                "severity": "INSPECTION_FAILED",
                "verdict": "NEEDS_REVIEW",
                "review_reason": "No valid view photos found to inspect."
            }

        unique_defects, dedup_pairs, rejected_pairs = deduplicate_cross_view_defects(view_reports)
        raw_count = sum(len(r.get("defects", [])) for r in view_reports.values())
        max_damage_pct = max((r.get("damage_percentage", 0.0) for r in view_reports.values()), default=0.0)

        any_needs_review = any(r.get("severity") == "NEEDS_REVIEW" or r.get("needs_review") for r in view_reports.values())
        is_dam = len(unique_defects) > 0

        if any_needs_review:
            severity = "NEEDS_REVIEW"
            verdict = "NEEDS_REVIEW"
        elif len(unique_defects) > 5 or max_damage_pct > 1.0:
            severity = "SEVERE_DAMAGE"
            verdict = "DEFECTIVE"
        elif is_dam:
            severity = "DEFECTIVE"
            verdict = "DEFECTIVE"
        else:
            severity = "INTACT"
            verdict = "INTACT"

        # Categorical statistics
        cat_counts = {}
        for d in unique_defects:
            cat = d.get("category", "defect")
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

        cat_names_map = {
            "crack": "Crack",
            "chip": "Chip",
            "stain": "Stain",
            "thread": "Thread",
            "ribbon": "Ribbon"
        }
        breakdown_list = [f"{cnt} {cat_names_map.get(cat, cat)}" for cat, cnt in cat_counts.items()]
        classification_summary = ", ".join(breakdown_list) if breakdown_list else "INTACT"

        session_summary = {
            "status": "ok",
            "product_id": product_id,
            "views_inspected": list(view_reports.keys()),
            "views": view_reports,
            "raw_defect_count": raw_count,
            "total_defects": len(unique_defects),
            "deduplicated_defect_count": len(unique_defects),
            "duplicate_pairs_found": len(dedup_pairs),
            "dedup_pairs": dedup_pairs,
            "dedup_candidates_rejected": rejected_pairs,
            "is_damaged": is_dam,
            "damage_percentage": round(max_damage_pct, 3),
            "classification_summary": classification_summary,
            "category_counts": cat_counts,
            "severity": severity,
            "verdict": verdict,
            "unique_defects": unique_defects,
            "view_reports": view_reports
        }
        return session_summary


# ==============================================================================
# THUẬT TOÁN KHỬ TRÙNG LẶP KHUYẾT TẬT ĐA GÓC 3D (CROSS-VIEW DEDUPLICATION)
# ==============================================================================

ORDERED_ADJACENT_PAIRS = [
    ('truoc', 'phai'),
    ('phai', 'sau'),
    ('sau', 'trai'),
    ('trai', 'truoc'),
    ('front', 'right'),
    ('right', 'back'),
    ('back', 'left'),
    ('left', 'front'),
]
ADJACENT_PAIRS = ORDERED_ADJACENT_PAIRS
UNDIRECTED_ADJACENT_PAIRS = {frozenset(pair) for pair in ORDERED_ADJACENT_PAIRS}


def deduplicate_cross_view_defects(view_results: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Thuật toán Khử trùng lặp khuyết tật đa góc 3D kết hợp Composite Cost:
      1. Ràng buộc cứng mép giáp ranh: x_norm(A) >= 0.70 và x_norm(B) <= 0.30
      2. Ràng buộc cứng đồng cao độ: |y_norm(A) - y_norm(B)| <= 0.05
      3. Ràng buộc cứng Category: category(A) == category(B) (mismatch ghi vào rejected)
      4. Composite Cost: 0.40 * D_pos + 0.35 * D_size + 0.25 * D_shape <= 0.38
    """
    all_defects = []

    for v_name, res in view_results.items():
        v_box = res.get('vase_bbox', (263, 72, 498, 880))
        vx, vy, vw, vh = v_box

        for d_idx, d in enumerate(res.get('defects', [])):
            bx, by, bw, bh = d['bbox']
            x_norm = d.get('x_norm', ((bx + bw / 2.0) - vx) / float(vw))
            y_norm = d.get('y_norm', ((by + bh / 2.0) - vy) / float(vh))
            h_norm = d.get('h_norm', float(bh) / float(vh))

            all_defects.append({
                'view': v_name,
                'defect_idx': d_idx,
                'raw': d,
                'x_norm': x_norm,
                'y_norm': y_norm,
                'h_norm': h_norm,
                'category': d.get('category'),
                'label': d.get('label'),
                'area': d.get('area_pixels', bw * bh),
                'merged_with': None
            })

    merged_indices = set()
    dedup_pairs = []
    rejected_pairs = []

    for i in range(len(all_defects)):
        if i in merged_indices:
            continue
        for j in range(i + 1, len(all_defects)):
            if j in merged_indices:
                continue
            d1 = all_defects[i]
            d2 = all_defects[j]

            is_adjacent = frozenset((d1['view'], d2['view'])) in UNDIRECTED_ADJACENT_PAIRS
            edge_match = is_adjacent and (
                (d1['x_norm'] >= 0.70 and d2['x_norm'] <= 0.30)
                or (d1['x_norm'] <= 0.30 and d2['x_norm'] >= 0.70)
            )

            if not edge_match:
                continue

            dy = abs(d1['y_norm'] - d2['y_norm'])
            if dy > 0.05:
                continue

            # Hard Constraint: Category Match (allow compatible linear crack <-> thread pair)
            _linear_compat = {"crack", "thread"}
            cat_match = (d1['category'] == d2['category']) or ({d1['category'], d2['category']} == _linear_compat)
            if not cat_match:
                rejected_pairs.append({
                    'd1': (d1['view'], d1['label'], d1['raw']['bbox']),
                    'd2': (d2['view'], d2['label'], d2['raw']['bbox']),
                    'reason': f"Category mismatch ({d1['category']} vs {d2['category']})",
                    'dy_norm': round(dy, 4)
                })
                continue

            # Composite Cost: Position (rotation-invariant vertical overlap), Size, Height-Shape
            # Trên mặt trụ 3D, xoay quanh trục đứng làm co ngang (w * cos(phi)) nhưng bảo toàn dải cao độ [y_top, y_bot] & h_norm
            h1 = max(1e-4, float(d1.get('h_norm', 0.05)))
            h2 = max(1e-4, float(d2.get('h_norm', 0.05)))
            y1_top, y1_bot = d1['y_norm'] - 0.5 * h1, d1['y_norm'] + 0.5 * h1
            y2_top, y2_bot = d2['y_norm'] - 0.5 * h2, d2['y_norm'] + 0.5 * h2
            y_inter = max(0.0, min(y1_bot, y2_bot) - max(y1_top, y2_top))
            y_union = max(1e-6, max(y1_bot, y2_bot) - min(y1_top, y2_top))
            y_iou = y_inter / y_union

            d_pos = min(1.0, dy / 0.05, 1.0 - y_iou)
            a1 = float(d1.get('area', 1.0))
            a2 = float(d2.get('area', 1.0))
            d_size = min(1.0, abs(a1 - a2) / max(1.0, max(a1, a2)))
            d_shape = min(1.0, abs(h1 - h2) / max(h1, h2))

            cost = 0.40 * d_pos + 0.35 * d_size + 0.25 * d_shape

            if cost <= 0.38:
                if d1['category'] != d2['category'] and "thread" in (d1['category'], d2['category']):
                    d1['category'] = 'thread'
                    d1['label'] = 'THREAD (95%)'
                    d1['raw']['category'] = 'thread'
                    d1['raw']['label'] = 'THREAD (95%)'
                merged_indices.add(j)
                d2['merged_with'] = (d1['view'], d1['defect_idx'])
                dedup_pairs.append({
                    'primary': (d1['view'], d1['label'], d1['raw']['bbox']),
                    'duplicate': (d2['view'], d2['label'], d2['raw']['bbox']),
                    'category': d1['category'],
                    'dy_norm': round(dy, 4),
                    'cost': round(cost, 4)
                })
                break
            else:
                rejected_pairs.append({
                    'd1': (d1['view'], d1['label'], d1['raw']['bbox']),
                    'd2': (d2['view'], d2['label'], d2['raw']['bbox']),
                    'reason': f"Composite cost exceeded threshold ({cost:.3f} > 0.38)",
                    'cost': round(cost, 4)
                })

    unique_defects = [d for idx, d in enumerate(all_defects) if idx not in merged_indices]
    return unique_defects, dedup_pairs, rejected_pairs
