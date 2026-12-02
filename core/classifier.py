"""
core/classifier.py
==================
Định nghĩa kiến trúc mạng nơ-ron CeramicDefectHead (CD-MLP).
Nhận vector đặc trưng vi sai DINOv2 (384-dim), phân loại thành 4 lớp:
  0: Normal (Men lành / bóng mờ / không có lỗi)
  1: Crack (Vết rạn nứt kết cấu)
  2: Chip (Vết sứt mẻ vành miệng / đế bình)
  3: Stain (Vết ố vàng / loang mực)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any

CLASS_NAMES: Dict[int, str] = {
    0: "Normal",
    1: "Crack",
    2: "Chip",
    3: "Stain"
}

CLASS_NAMES_VI: Dict[int, str] = {
    0: "Men lành / Bình thường",
    1: "Vết nứt / Rạn vỡ",
    2: "Vết sứt mẻ",
    3: "Vết ố bẩn / Lem màu"
}


class CeramicDefectHead(nn.Module):
    """
    Tầng nơ-ron phân loại khuyết tật gốm sứ nhận đầu vào là vector đặc trưng DINOv2 (384 chiều).
    """

    def __init__(self, in_features: int = 384, num_classes: int = 4, dropout: float = 0.2):
        super(CeramicDefectHead, self).__init__()
        self.in_features = in_features
        self.num_classes = num_classes

        # Tầng 1: Chiếu giảm chiều và chuẩn hóa phân phối (384 -> 128)
        self.layer1 = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(p=dropout)
        )

        # Tầng 2: Cô đọng đặc tính khuyết tật vật lý (128 -> 32)
        self.layer2 = nn.Sequential(
            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(p=dropout / 2.0)
        )

        # Tầng 3: Phân loại đầu ra (32 -> 4)
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Đầu vào: Tensor (B, 384)
        Đầu ra: Logits (B, 4)
        """
        feat = self.layer1(x)
        feat = self.layer2(feat)
        logits = self.classifier(feat)
        return logits

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Dự đoán lớp và xác suất tin cậy Softmax.
        Trả về: (predicted_class_ids, confidence_scores)
        """
        self.eval()
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=-1)
        confs, preds = torch.max(probs, dim=-1)
        return preds, confs

    def count_parameters(self) -> int:
        """Tính tổng số tham số có thể huấn luyện"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_weights(self, path: str):
        """Lưu trọng số mô hình"""
        torch.save({
            "model_state_dict": self.state_dict(),
            "in_features": self.in_features,
            "num_classes": self.num_classes,
            "class_names": CLASS_NAMES,
            "class_names_vi": CLASS_NAMES_VI
        }, path)

    def load_weights(self, path: str, device: str = "cpu"):
        """Nạp trọng số từ file .pt"""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            self.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.load_state_dict(checkpoint)
        self.to(device)
        self.eval()


class SpatialPairwiseVerifier(nn.Module):
    """
    Lightweight Spatial Pairwise DINOv2 Verifier (V7 -> V11).
    Supports normalized GxGx384 (f_ref, f_ret) DINOv2 feature grids (G=8 at 112x112
    or G=16 at 224x224) paired with candidate mask M_cand, shift-tolerant similarity,
    mutual consistency, optional hard topological bijection map B(p), and optional dilated residual block.
    """

    def __init__(
        self,
        in_features: int = 384,
        proj_dim: int = 64,
        num_classes: int = 4,
        dropout: float = 0.20,
        grid_size: int = 8,
        use_bijective_channel: bool = False,
        use_dilated_block: bool = False,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.proj_dim = int(proj_dim)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)
        self.grid_size = int(grid_size)
        self.crop_size = self.grid_size * 14
        self.use_bijective_channel = bool(use_bijective_channel)
        self.use_dilated_block = bool(use_dilated_block)
        self.conformal_tau: Optional[float] = None
        self.conformal_tau_phone: Optional[float] = None
        # Stored in a plain list container so PyTorch nn.Module does not register it as a submodule in state_dict()
        self._phone_verifier_holder: List[Any] = []

        self.register_buffer("nb1_mask", self._build_nb_mask(self.grid_size, 1, torch.device("cpu")), persistent=False)
        bij_radius = 3 if self.grid_size >= 16 else 1
        self.register_buffer("nb_bij_mask", self._build_nb_mask(self.grid_size, bij_radius, torch.device("cpu")), persistent=False)

        in_ch = self.proj_dim * 3 + (6 if self.use_bijective_channel else 5)
        self.proj = nn.Sequential(
            nn.Linear(self.in_features, self.proj_dim),
            nn.LayerNorm(self.proj_dim),
            nn.GELU(),
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Dropout2d(p=self.dropout),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Dropout2d(p=self.dropout),
        )
        if self.use_dilated_block:
            self.spatial_conv_dil = nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=3, padding=2, dilation=2, groups=64, bias=False),
                nn.Conv2d(64, 64, kernel_size=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Dropout2d(p=self.dropout),
            )
        else:
            self.spatial_conv_dil = None

        self.head = nn.Sequential(
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(p=self.dropout + 0.05),
            nn.Linear(64, self.num_classes),
        )

    @staticmethod
    def _build_nb_mask(grid_size: int, radius: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(grid_size * grid_size, device=device)
        rows = torch.div(idx, grid_size, rounding_mode="floor")
        cols = idx % grid_size
        return (
            torch.maximum(
                torch.abs(rows.unsqueeze(1) - rows.unsqueeze(0)),
                torch.abs(cols.unsqueeze(1) - cols.unsqueeze(0)),
            )
            <= int(radius)
        )

    @staticmethod
    def _build_nb1_mask(device: torch.device, grid_size: int = 8) -> torch.Tensor:
        return SpatialPairwiseVerifier._build_nb_mask(grid_size, 1, device)

    @staticmethod
    def compute_pairwise_maps(
        f_ref: torch.Tensor,
        f_ret: torch.Tensor,
        nb1_mask: Optional[torch.Tensor] = None,
        nb_bij_mask: Optional[torch.Tensor] = None,
        return_bijective: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Compute vectorized pairwise geometry & correspondence maps on (B, G, G, D).
        Returns (direct_dissim, shift_dissim, mutual_match, shift_residual[, bij_hard]).
        """
        bsz = f_ref.shape[0]
        g = int(f_ref.shape[1])
        n_tok = g * g
        dev = f_ref.device
        f_ref_n = F.normalize(f_ref, dim=-1, eps=1e-6)
        f_ret_n = F.normalize(f_ret, dim=-1, eps=1e-6)

        ref_flat = f_ref_n.reshape(bsz, n_tok, -1)
        ret_flat = f_ret_n.reshape(bsz, n_tok, -1)
        sim = torch.bmm(ret_flat, ref_flat.transpose(1, 2))  # (B, N, N)

        mask = nb1_mask if (nb1_mask is not None and nb1_mask.shape[0] == n_tok) else SpatialPairwiseVerifier._build_nb_mask(g, 1, dev)
        if mask.device != dev:
            mask = mask.to(dev)
        sim_loc = sim.masked_fill(~mask.unsqueeze(0), -2.0)

        direct_dissim = (1.0 - sim.diagonal(dim1=1, dim2=2)).clamp(0.0, 2.0).view(bsz, 1, g, g)
        fwd_sim, fwd_idx = sim_loc.max(dim=2)
        shift_dissim = (1.0 - fwd_sim).clamp(0.0, 2.0).view(bsz, 1, g, g)

        _, bwd_idx = sim_loc.max(dim=1)
        i_back = bwd_idx.gather(1, fwd_idx)
        arange_n = torch.arange(n_tok, device=dev).unsqueeze(0)
        is_mutual = (i_back == arange_n).to(f_ref.dtype)
        mutual_match = (is_mutual * fwd_sim.clamp(min=0.0)).view(bsz, 1, g, g)
        shift_residual = (direct_dissim - shift_dissim).clamp(min=0.0)

        if not return_bijective:
            return direct_dissim, shift_dissim, mutual_match, shift_residual

        bij_rad = 3 if g >= 16 else 1
        bmask = nb_bij_mask if (nb_bij_mask is not None and nb_bij_mask.shape[0] == n_tok) else SpatialPairwiseVerifier._build_nb_mask(g, bij_rad, dev)
        if bmask.device != dev:
            bmask = bmask.to(dev)
        sim_bij = sim.masked_fill(~bmask.unsqueeze(0), -2.0)
        fwd_r = sim_bij.argmax(dim=2)
        bwd_r = sim_bij.argmax(dim=1)
        bij_hard = (bwd_r.gather(1, fwd_r) == arange_n).to(f_ref.dtype).view(bsz, 1, g, g)
        return direct_dissim, shift_dissim, mutual_match, shift_residual, bij_hard

    def forward_from_maps(
        self,
        f_ref_n: torch.Tensor,
        f_ret_n: torch.Tensor,
        pairwise_maps: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass accepting pre-normalized features (B, G, G, 384) and precomputed
        pairwise maps (B, 4 or 5, G, G) so multi-epoch training avoids redundant O(N^2) bmm.
        """
        z_ref = self.proj(f_ref_n).permute(0, 3, 1, 2).contiguous()
        z_ret = self.proj(f_ret_n).permute(0, 3, 1, 2).contiguous()
        z_diff = torch.abs(z_ret - z_ref)

        m_in = cand_mask
        if m_in.dim() == 3:
            m_in = m_in.unsqueeze(1)
        m_in = m_in.to(dtype=f_ref_n.dtype, device=f_ref_n.device).clamp(0.0, 1.0)

        u = torch.cat([z_ref, z_ret, z_diff, pairwise_maps, m_in], dim=1)
        h = self.spatial_conv(u)
        if self.spatial_conv_dil is not None:
            h = h + self.spatial_conv_dil(h)

        in_sum = m_in.sum(dim=(2, 3))
        has_in = in_sum > 0.5
        h_mean_all = h.mean(dim=(2, 3))
        h_max_all = h.amax(dim=(2, 3))

        h_in_mean_raw = (h * m_in).sum(dim=(2, 3)) / in_sum.clamp_min(1e-6)
        h_in_mean = torch.where(has_in, h_in_mean_raw, h_mean_all)

        h_in_max_raw = h.masked_fill(m_in < 0.5, -1e4).amax(dim=(2, 3))
        h_in_max = torch.where(has_in, h_in_max_raw, h_max_all)

        m_ctx = 1.0 - m_in
        ctx_sum = m_ctx.sum(dim=(2, 3))
        has_ctx = ctx_sum > 0.5
        h_ctx_mean_raw = (h * m_ctx).sum(dim=(2, 3)) / ctx_sum.clamp_min(1e-6)
        h_ctx_mean = torch.where(has_ctx, h_ctx_mean_raw, h_mean_all)

        feat = torch.cat([h_in_mean, h_in_max, h_in_mean - h_ctx_mean], dim=1)
        return self.head(feat)

    def forward(
        self,
        f_ref: torch.Tensor,
        f_ret: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        f_ref, f_ret: (B, G, G, 384)
        cand_mask: (B, 1, G, G) or (B, G, G) binary/soft mask in [0, 1]
        returns: Logits (B, 4)
        """
        f_ref_n = F.normalize(f_ref, dim=-1, eps=1e-6)
        f_ret_n = F.normalize(f_ret, dim=-1, eps=1e-6)

        if self.use_bijective_channel:
            direct_dissim, shift_dissim, mutual_match, shift_residual, bij_hard = self.compute_pairwise_maps(
                f_ref_n, f_ret_n, self.nb1_mask, self.nb_bij_mask, return_bijective=True
            )
            pairwise_maps = torch.cat(
                [direct_dissim, shift_dissim, mutual_match, shift_residual, bij_hard], dim=1
            )
        else:
            direct_dissim, shift_dissim, mutual_match, shift_residual = self.compute_pairwise_maps(
                f_ref_n, f_ret_n, self.nb1_mask
            )
            pairwise_maps = torch.cat(
                [direct_dissim, shift_dissim, mutual_match, shift_residual], dim=1
            )

        return self.forward_from_maps(f_ref_n, f_ret_n, pairwise_maps, cand_mask)

    @torch.no_grad()
    def predict(
        self,
        f_ref: torch.Tensor,
        f_ret: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (predicted_class_ids, full_softmax_probs)."""
        self.eval()
        logits = self.forward(f_ref, f_ret, cand_mask)
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)
        return preds, probs

    @property
    def phone_verifier(self) -> Optional["SpatialPairwiseVerifier"]:
        """Optional specialist SpatialPairwiseVerifier for coarse handheld phone captures (sift_rmse > 1.2)."""
        return self._phone_verifier_holder[0] if self._phone_verifier_holder else None

    def set_phone_verifier(self, phone_model: Optional["SpatialPairwiseVerifier"]):
        """Attach or clear specialist phone verifier without registering into nn.Module._modules."""
        self._phone_verifier_holder = [phone_model] if phone_model is not None else []

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_weights(self, path: str, meta: Optional[Dict[str, Any]] = None):
        """Save verifier weights and optional CV metadata (including dual-regime phone specialist if attached)."""
        payload = {
            "model_state_dict": self.state_dict(),
            "in_features": self.in_features,
            "proj_dim": self.proj_dim,
            "num_classes": self.num_classes,
            "dropout": self.dropout,
            "grid_size": self.grid_size,
            "crop_size": self.crop_size,
            "use_bijective_channel": self.use_bijective_channel,
            "use_dilated_block": self.use_dilated_block,
            "conformal_tau": self.conformal_tau,
            "conformal_tau_phone": self.conformal_tau_phone,
            "class_names": CLASS_NAMES,
            "class_names_vi": CLASS_NAMES_VI,
            "meta": meta or {},
        }
        if self.phone_verifier is not None:
            payload["phone_model_state_dict"] = self.phone_verifier.state_dict()
        torch.save(payload, path)

    @staticmethod
    def _build_phone_from_checkpoint(checkpoint: Dict[str, Any], device: str) -> Optional["SpatialPairwiseVerifier"]:
        phone_sd = checkpoint.get("phone_model_state_dict")
        if phone_sd is None:
            return None
        p_model = SpatialPairwiseVerifier(
            in_features=int(checkpoint.get("in_features", 384)),
            proj_dim=int(checkpoint.get("proj_dim", 64)),
            num_classes=int(checkpoint.get("num_classes", 4)),
            dropout=float(checkpoint.get("dropout", 0.20)),
            grid_size=int(checkpoint.get("grid_size", 8)),
            use_bijective_channel=bool(checkpoint.get("use_bijective_channel", False)),
            use_dilated_block=bool(checkpoint.get("use_dilated_block", False)),
        )
        p_model.load_state_dict(phone_sd)
        p_model.conformal_tau = checkpoint.get("conformal_tau_phone")
        p_model.conformal_tau_phone = checkpoint.get("conformal_tau_phone")
        p_model.to(device)
        p_model.eval()
        return p_model

    def load_weights(self, path: str, device: str = "cpu"):
        """Load verifier weights onto device."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.load_state_dict(checkpoint["model_state_dict"])
            self.conformal_tau = checkpoint.get("conformal_tau")
            self.conformal_tau_phone = checkpoint.get("conformal_tau_phone")
            self.set_phone_verifier(self._build_phone_from_checkpoint(checkpoint, device))
        else:
            self.load_state_dict(checkpoint)
            self.set_phone_verifier(None)
        self.to(device)
        self.eval()

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu") -> "SpatialPairwiseVerifier":
        """Instantiate matching SpatialPairwiseVerifier architecture from checkpoint metadata."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model = cls(
                in_features=int(checkpoint.get("in_features", 384)),
                proj_dim=int(checkpoint.get("proj_dim", 64)),
                num_classes=int(checkpoint.get("num_classes", 4)),
                dropout=float(checkpoint.get("dropout", 0.20)),
                grid_size=int(checkpoint.get("grid_size", 8)),
                use_bijective_channel=bool(checkpoint.get("use_bijective_channel", False)),
                use_dilated_block=bool(checkpoint.get("use_dilated_block", False)),
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.conformal_tau = checkpoint.get("conformal_tau")
            model.conformal_tau_phone = checkpoint.get("conformal_tau_phone")
            model.set_phone_verifier(cls._build_phone_from_checkpoint(checkpoint, device))
        else:
            model = cls()
            model.load_state_dict(checkpoint)
        model.to(device)
        model.eval()
        return model
