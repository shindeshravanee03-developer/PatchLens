"""
PatchLens Core ML Engine
------------------------
Zero-shot / few-shot visual anomaly detection powered by:
- DINOv2 self-supervised Vision Transformer (vit_small_patch14_dinov2.lvd142m)
- Multi-layer intermediate patch token fusion (PatchCore-inspired)
- Optional greedy coreset memory bank compression
- k-NN cosine distance scoring with leave-one-out reference calibration
- Exact patch-to-patch correspondence for interactive visual explainability
- DINOv2 PCA semantic feature visualization
- Connected-component defect localization & severity estimation
"""

from __future__ import annotations

import base64
import io
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from timm.data import resolve_model_data_config


MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
# Intermediate transformer block indices to fuse (early color/edge + texture + structure + semantics)
DEFAULT_FUSION_LAYERS = (2, 5, 8, 11)
DEFAULT_LAYER_WEIGHTS = (0.35, 0.45, 0.60, 1.0)
ALLOWED_IMG_SIZES = (224, 336, 518)


def _image_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=92)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _array_to_gray_png_url(arr_01: np.ndarray) -> str:
    """Encode a normalized [0,1] float array as an 8-bit grayscale PNG data URL."""
    u8 = np.clip(arr_01 * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(u8, mode="L")
    return _image_to_data_url(img, "PNG")


def _fit_pca_rgb(
    query_tokens: np.ndarray,
    grid_h: int,
    grid_w: int,
    ref_basis: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Compute iconic DINOv2 3-component PCA semantic visualization using pure NumPy SVD.
    If ref_basis (mean, Vt[:3]) is provided, projects query onto the same color space
    for visual consistency between reference and query images.
    """
    if ref_basis is None:
        mean = query_tokens.mean(axis=0, keepdims=True)
        centered = query_tokens - mean
        # Fast SVD via economy decomposition
        try:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            basis = vt[:3]  # (3, D)
        except np.linalg.LinAlgError:
            basis = np.eye(3, query_tokens.shape[1], dtype=np.float32)
    else:
        mean, basis = ref_basis

    proj = (query_tokens - mean) @ basis.T  # (N, 3)
    # Robust percentile normalization per channel for vivid contrast
    rgb = np.zeros_like(proj, dtype=np.float32)
    for c in range(3):
        lo = np.percentile(proj[:, c], 2)
        hi = np.percentile(proj[:, c], 98)
        span = max(float(hi - lo), 1e-6)
        rgb[:, c] = np.clip((proj[:, c] - lo) / span, 0.0, 1.0)

    rgb_img = rgb.reshape(grid_h, grid_w, 3)
    return rgb_img, (mean, basis)


def _greedy_coreset_subsample(
    embeddings: np.ndarray, keep_ratio: float, seed: int = 42
) -> np.ndarray:
    """
    PatchCore-style greedy farthest-point coreset subsampling.
    Uses a fast Johnson-Lindenstrauss random projection to 64 dims so it stays
    blazingly fast even on CPU.
    Returns selected indices into `embeddings`.
    """
    n, d = embeddings.shape
    keep_ratio = float(np.clip(keep_ratio, 0.1, 1.0))
    target = max(16, int(round(n * keep_ratio)))
    if target >= n:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    proj_dim = min(64, d)
    proj = rng.normal(0.0, 1.0 / np.sqrt(proj_dim), size=(d, proj_dim)).astype(
        np.float32
    )
    z = embeddings @ proj  # (N, proj_dim)
    z_norm = np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
    z = z / z_norm

    selected = np.empty(target, dtype=np.int64)
    first_idx = int(rng.integers(0, n))
    selected[0] = first_idx

    # Track minimum squared Euclidean distance to the selected set
    min_dists = np.sum((z - z[first_idx]) ** 2, axis=1)
    min_dists[first_idx] = -1.0

    for i in range(1, target):
        nxt = int(np.argmax(min_dists))
        selected[i] = nxt
        d_new = np.sum((z - z[nxt]) ** 2, axis=1)
        min_dists = np.minimum(min_dists, d_new)
        min_dists[nxt] = -1.0

    return np.sort(selected)


def _extract_defects(
    score_map_smooth: np.ndarray,
    threshold: float,
    min_area_ratio: float = 0.0018,
    max_defects: int = 12,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Find connected anomalous regions above `threshold` and return bounding boxes
    with normalized coordinates, area %, peak score, mean score, and severity.
    """
    h, w = score_map_smooth.shape
    total_px = float(h * w)
    mask = score_map_smooth >= threshold
    total_anom_pct = float(mask.sum() / total_px * 100.0)

    if not mask.any():
        return [], 0.0

    # Morphological cleanup: remove tiny single-pixel speckle & join close parts
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=2)

    labeled, num_features = ndimage.label(mask)
    if num_features == 0:
        return [], total_anom_pct

    min_pixels = max(8, int(total_px * min_area_ratio))
    defects: List[Dict[str, Any]] = []

    for label_id in range(1, num_features + 1):
        comp = labeled == label_id
        area_px = int(comp.sum())
        if area_px < min_pixels:
            continue
        ys, xs = np.where(comp)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        vals = score_map_smooth[comp]
        peak = float(vals.max())
        mean_val = float(vals.mean())

        rel_strength = peak / max(threshold, 1e-6)
        if rel_strength >= 1.45:
            severity = "high"
        elif rel_strength >= 1.15:
            severity = "medium"
        else:
            severity = "low"

        cy = float(ys.mean() / h)
        cx = float(xs.mean() / w)

        defects.append(
            {
                "id": 0,  # assigned after sorting
                "bbox": [
                    round(x0 / w, 4),
                    round(y0 / h, 4),
                    round((x1 - x0 + 1) / w, 4),
                    round((y1 - y0 + 1) / h, 4),
                ],
                "center": [round(cx, 4), round(cy, 4)],
                "area_pct": round(area_px / total_px * 100.0, 2),
                "peak_score": round(peak, 4),
                "mean_score": round(mean_val, 4),
                "severity": severity,
            }
        )

    defects.sort(key=lambda d: (d["peak_score"], d["area_pct"]), reverse=True)
    defects = defects[:max_defects]
    for i, d in enumerate(defects, start=1):
        d["id"] = i

    return defects, round(total_anom_pct, 2)


@dataclass
class ReferenceImage:
    id: str
    name: str
    pil_image: Image.Image
    thumbnail_url: str
    preview_url: str
    width: int
    height: int
    embeddings: Optional[np.ndarray] = None  # (grid_h * grid_w, D)
    grid_h: int = 0
    grid_w: int = 0


@dataclass
class MemoryBankState:
    img_size: int = 336
    fusion_mode: str = "multilayer"  # "multilayer" or "last"
    keep_ratio: float = 1.0
    k_neighbors: int = 3
    grid_h: int = 24
    grid_w: int = 24
    feature_dim: int = 1540
    references: List[ReferenceImage] = field(default_factory=list)
    # Full bank embeddings & source metadata after optional coreset compression
    bank_embeddings: Optional[np.ndarray] = None  # (M, D), L2-normalized float32
    bank_ref_idx: Optional[np.ndarray] = None  # (M,) int32
    bank_gy: Optional[np.ndarray] = None  # (M,) int32
    bank_gx: Optional[np.ndarray] = None  # (M,) int32
    total_raw_patches: int = 0
    pca_basis: Optional[Tuple[np.ndarray, np.ndarray]] = None
    # Calibration stats computed via leave-one-out when >= 2 references
    calibration: Dict[str, Any] = field(default_factory=dict)
    build_ms: float = 0.0
    version: int = 0
    active_dataset: Optional[str] = None


class AnomalyEngine:
    """
    Thread-safe wrapper around DINOv2 ViT-S/14 + PatchCore memory bank.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self._model: Optional[torch.nn.Module] = None
        self._mean: Optional[torch.Tensor] = None
        self._std: Optional[torch.Tensor] = None
        self._loaded_size: Optional[int] = None
        self._load_error: Optional[str] = None
        self._loading = False
        self.state = MemoryBankState()

    def is_ready(self) -> bool:
        return self._model is not None

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "device": str(self.device),
            "ready": self._model is not None,
            "loading": self._loading,
            "load_error": self._load_error,
            "img_size": self.state.img_size,
            "fusion_mode": self.state.fusion_mode,
            "keep_ratio": self.state.keep_ratio,
            "k_neighbors": self.state.k_neighbors,
            "reference_count": len(self.state.references),
            "memory_bank_size": (
                int(self.state.bank_embeddings.shape[0])
                if self.state.bank_embeddings is not None
                else 0
            ),
            "total_raw_patches": self.state.total_raw_patches,
            "grid_h": self.state.grid_h,
            "grid_w": self.state.grid_w,
            "feature_dim": self.state.feature_dim,
            "calibration": self.state.calibration,
            "build_ms": round(self.state.build_ms, 1),
            "version": self.state.version,
            "active_dataset": self.state.active_dataset,
        }

    def ensure_model(self, img_size: int = 336) -> None:
        """Lazy-load DINOv2 ViT-S/14 with dynamic image size support."""
        if img_size not in ALLOWED_IMG_SIZES:
            img_size = 336
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            self._loading = True
            self._load_error = None
            try:
                model = timm.create_model(
                    self.model_name,
                    pretrained=True,
                    num_classes=0,
                    dynamic_img_size=True,
                )
                model.eval()
                model.to(self.device)
                cfg = resolve_model_data_config(model)
                mean = torch.tensor(cfg["mean"], device=self.device).view(1, 3, 1, 1)
                std = torch.tensor(cfg["std"], device=self.device).view(1, 3, 1, 1)
                self._model = model
                self._mean = mean
                self._std = std
                self._loaded_size = img_size
            except Exception as exc:
                self._load_error = str(exc)
                raise
            finally:
                self._loading = False

    def _preprocess(self, img: Image.Image, img_size: int) -> torch.Tensor:
        rgb = img.convert("RGB")
        # Resize cleanly with bicubic interpolation keeping exact square patch grid
        resized = rgb.resize((img_size, img_size), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        assert self._mean is not None and self._std is not None
        return (tensor - self._mean) / self._std

    def extract_patches(
        self,
        img: Image.Image,
        img_size: int = 336,
        fusion_mode: str = "multilayer",
    ) -> Tuple[np.ndarray, int, int, float]:
        """
        Extract L2-normalized dense patch embeddings from DINOv2.
        Returns: (embeddings [H*W, D], grid_h, grid_w, elapsed_ms)
        """
        self.ensure_model(img_size)
        assert self._model is not None

        t0 = time.perf_counter()
        x = self._preprocess(img, img_size)
        patch_size = 14
        grid_h = img_size // patch_size
        grid_w = img_size // patch_size
        num_patches = grid_h * grid_w

        captured: Dict[int, torch.Tensor] = {}
        handles = []

        target_layers = (
            DEFAULT_FUSION_LAYERS if fusion_mode == "multilayer" else (11,)
        )
        weights = (
            DEFAULT_LAYER_WEIGHTS if fusion_mode == "multilayer" else (1.0,)
        )

        def _make_hook(layer_idx: int):
            def _hook(_module, _inp, out):
                captured[layer_idx] = out

            return _hook

        for idx in target_layers:
            if idx < len(self._model.blocks):
                handles.append(self._model.blocks[idx].register_forward_hook(_make_hook(idx)))

        try:
            with torch.inference_mode():
                _ = self._model.forward_features(x)
        finally:
            for h in handles:
                h.remove()

        parts: List[torch.Tensor] = []
        for idx, w in zip(target_layers, weights):
            feat = captured[idx]  # (1, num_prefix + H*W, C)
            # DINOv2 ViT-S/14 has 1 CLS token (prefix tokens = total - H*W)
            patch_tokens = feat[0, -num_patches:, :]  # (H*W, C)
            patch_tokens = F.normalize(patch_tokens, p=2, dim=-1) * float(w)
            parts.append(patch_tokens)

        fused = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

        # Append a compact lighting-invariant patch chromaticity descriptor in multilayer mode
        # so hue/color contamination defects (e.g., wrong-color pills, oxidation) pop clearly.
        if fusion_mode == "multilayer":
            rgb_small = F.interpolate(
                torch.from_numpy(
                    np.asarray(
                        img.convert("RGB").resize((img_size, img_size), Image.Resampling.BICUBIC),
                        dtype=np.float32,
                    )
                    / 255.0
                )
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device),
                size=(grid_h, grid_w),
                mode="area",
            )  # (1, 3, gh, gw)
            rgb_flat = rgb_small[0].permute(1, 2, 0).reshape(num_patches, 3)
            # Normalized chromaticity (r, g, b) / (r+g+b+eps) resists brightness shifts
            chroma = rgb_flat / (rgb_flat.sum(dim=-1, keepdim=True) + 0.15)
            # Also include gentle centered luminance contrast
            lum = rgb_flat.mean(dim=-1, keepdim=True) - rgb_flat.mean()
            color_feat = torch.cat([chroma, lum], dim=-1)
            color_feat = F.normalize(color_feat, p=2, dim=-1) * 0.72
            fused = torch.cat([fused, color_feat], dim=-1)

        fused = F.normalize(fused, p=2, dim=-1)
        emb = fused.detach().cpu().numpy().astype(np.float32)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return emb, grid_h, grid_w, elapsed_ms

    def clear_references(self) -> Dict[str, Any]:
        with self._lock:
            self.state.references = []
            self.state.bank_embeddings = None
            self.state.bank_ref_idx = None
            self.state.bank_gy = None
            self.state.bank_gx = None
            self.state.total_raw_patches = 0
            self.state.pca_basis = None
            self.state.calibration = {}
            self.state.build_ms = 0.0
            self.state.active_dataset = None
            self.state.version += 1
        return self.get_status()

    def _rebuild_bank_unlocked(self) -> None:
        """Rebuild the PatchCore memory bank from current references (caller holds lock)."""
        t0 = time.perf_counter()
        refs = self.state.references
        if not refs:
            self.state.bank_embeddings = None
            self.state.bank_ref_idx = None
            self.state.bank_gy = None
            self.state.bank_gx = None
            self.state.total_raw_patches = 0
            self.state.pca_basis = None
            self.state.calibration = {}
            self.state.build_ms = 0.0
            self.state.version += 1
            return

        # Re-extract only if missing or settings changed
        all_embs: List[np.ndarray] = []
        all_ref_idx: List[np.ndarray] = []
        all_gy: List[np.ndarray] = []
        all_gx: List[np.ndarray] = []

        for r_idx, ref in enumerate(refs):
            if (
                ref.embeddings is None
                or ref.grid_h != self.state.img_size // 14
                or ref.grid_w != self.state.img_size // 14
            ):
                emb, gh, gw, _ = self.extract_patches(
                    ref.pil_image,
                    img_size=self.state.img_size,
                    fusion_mode=self.state.fusion_mode,
                )
                ref.embeddings = emb
                ref.grid_h = gh
                ref.grid_w = gw

            gh, gw = ref.grid_h, ref.grid_w
            yy, xx = np.meshgrid(
                np.arange(gh, dtype=np.int32),
                np.arange(gw, dtype=np.int32),
                indexing="ij",
            )
            all_embs.append(ref.embeddings)
            all_ref_idx.append(np.full(gh * gw, r_idx, dtype=np.int32))
            all_gy.append(yy.ravel())
            all_gx.append(xx.ravel())

        raw_embs = np.concatenate(all_embs, axis=0)
        raw_ref_idx = np.concatenate(all_ref_idx, axis=0)
        raw_gy = np.concatenate(all_gy, axis=0)
        raw_gx = np.concatenate(all_gx, axis=0)

        self.state.grid_h = refs[0].grid_h
        self.state.grid_w = refs[0].grid_w
        self.state.feature_dim = int(raw_embs.shape[1])
        self.state.total_raw_patches = int(raw_embs.shape[0])

        # Fit shared PCA basis from up to 2000 sampled reference patches
        rng = np.random.default_rng(7)
        sample_n = min(2000, raw_embs.shape[0])
        sample_idx = rng.choice(raw_embs.shape[0], size=sample_n, replace=False)
        sample = raw_embs[sample_idx]
        mean = sample.mean(axis=0, keepdims=True)
        try:
            _, _, vt = np.linalg.svd(sample - mean, full_matrices=False)
            basis = vt[:3].astype(np.float32)
        except np.linalg.LinAlgError:
            basis = np.eye(3, raw_embs.shape[1], dtype=np.float32)
        self.state.pca_basis = (mean.astype(np.float32), basis)

        # Optional greedy coreset compression
        if self.state.keep_ratio < 0.999 and raw_embs.shape[0] > 64:
            keep_idx = _greedy_coreset_subsample(raw_embs, self.state.keep_ratio)
            self.state.bank_embeddings = raw_embs[keep_idx]
            self.state.bank_ref_idx = raw_ref_idx[keep_idx]
            self.state.bank_gy = raw_gy[keep_idx]
            self.state.bank_gx = raw_gx[keep_idx]
        else:
            self.state.bank_embeddings = raw_embs
            self.state.bank_ref_idx = raw_ref_idx
            self.state.bank_gy = raw_gy
            self.state.bank_gx = raw_gx

        # Leave-one-out calibration across references when >= 2 normal images exist
        self.state.calibration = self._calibrate_leave_one_out(refs, raw_embs, raw_ref_idx)
        self.state.build_ms = (time.perf_counter() - t0) * 1000.0
        self.state.version += 1

    def _calibrate_leave_one_out(
        self,
        refs: List[ReferenceImage],
        raw_embs: np.ndarray,
        raw_ref_idx: np.ndarray,
    ) -> Dict[str, Any]:
        if len(refs) < 2:
            # Sensible single-shot default heuristic for DINOv2 multi-layer cosine distance
            return {
                "method": "single_shot_heuristic",
                "baseline_mean": 0.14,
                "baseline_std": 0.04,
                "baseline_p95": 0.21,
                "baseline_p99": 0.25,
                "baseline_max": 0.28,
                "recommended_threshold": 0.32,
                "image_scores": [],
            }

        k = max(1, min(self.state.k_neighbors, 5))
        all_patch_scores = []
        image_scores = []

        for r_idx, ref in enumerate(refs):
            assert ref.embeddings is not None
            other_mask = raw_ref_idx != r_idx
            other = raw_embs[other_mask]
            # Cosine similarity -> distance in [0, 2]
            sim = ref.embeddings @ other.T
            dist = 1.0 - np.clip(sim, -1.0, 1.0)
            k_eff = min(k, dist.shape[1])
            topk = np.partition(dist, k_eff - 1, axis=1)[:, :k_eff]
            patch_d = topk.mean(axis=1)
            all_patch_scores.append(patch_d)
            top_n = max(3, int(len(patch_d) * 0.015))
            img_s = float(np.sort(patch_d)[-top_n:].mean())
            image_scores.append(round(img_s, 4))

        flat = np.concatenate(all_patch_scores)
        b_mean = float(flat.mean())
        b_std = float(flat.std())
        b_p95 = float(np.percentile(flat, 95))
        b_p99 = float(np.percentile(flat, 99))
        b_max = float(flat.max())
        max_img = max(image_scores) if image_scores else b_p99

        # Robust threshold sitting safely above normal leave-one-out patch noise
        rec = float(
            np.clip(
                max(b_p99 * 1.48, max_img * 1.48, b_mean + 4.0 * b_std, 0.125),
                0.125,
                0.72,
            )
        )

        return {
            "method": "leave_one_out",
            "baseline_mean": round(b_mean, 4),
            "baseline_std": round(b_std, 4),
            "baseline_p95": round(b_p95, 4),
            "baseline_p99": round(b_p99, 4),
            "baseline_max": round(b_max, 4),
            "recommended_threshold": round(rec, 3),
            "image_scores": image_scores,
        }

    def add_references(
        self,
        images: List[Tuple[str, Image.Image]],
        replace: bool = False,
        dataset_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Pre-load model outside lock? ensure_model has its own lock handling
        self.ensure_model(self.state.img_size)
        with self._lock:
            if replace:
                self.state.references = []
                self.state.active_dataset = dataset_name
            elif dataset_name is not None:
                self.state.active_dataset = dataset_name

            for name, pil_img in images:
                rgb = pil_img.convert("RGB")
                w, h = rgb.size
                # Generate crisp UI preview and small thumbnail
                preview = rgb.copy()
                preview.thumbnail((720, 720), Image.Resampling.LANCZOS)
                thumb = rgb.copy()
                thumb.thumbnail((220, 220), Image.Resampling.LANCZOS)
                ref = ReferenceImage(
                    id=uuid.uuid4().hex[:10],
                    name=name,
                    pil_image=rgb,
                    thumbnail_url=_image_to_data_url(thumb, "JPEG"),
                    preview_url=_image_to_data_url(preview, "JPEG"),
                    width=w,
                    height=h,
                )
                self.state.references.append(ref)

            self._rebuild_bank_unlocked()
            return self.get_references_payload()

    def remove_reference(self, ref_id: str) -> Dict[str, Any]:
        with self._lock:
            self.state.references = [r for r in self.state.references if r.id != ref_id]
            self._rebuild_bank_unlocked()
            return self.get_references_payload()

    def update_config(
        self,
        img_size: Optional[int] = None,
        fusion_mode: Optional[str] = None,
        keep_ratio: Optional[float] = None,
        k_neighbors: Optional[int] = None,
    ) -> Dict[str, Any]:
        need_reextract = False
        need_rebuild = False

        with self._lock:
            if img_size is not None and img_size in ALLOWED_IMG_SIZES and img_size != self.state.img_size:
                self.state.img_size = img_size
                need_reextract = True
                need_rebuild = True
            if fusion_mode in ("multilayer", "last") and fusion_mode != self.state.fusion_mode:
                self.state.fusion_mode = fusion_mode
                need_reextract = True
                need_rebuild = True
            if keep_ratio is not None:
                kr = float(np.clip(keep_ratio, 0.1, 1.0))
                if abs(kr - self.state.keep_ratio) > 1e-4:
                    self.state.keep_ratio = kr
                    need_rebuild = True
            if k_neighbors is not None:
                kn = int(np.clip(k_neighbors, 1, 9))
                if kn != self.state.k_neighbors:
                    self.state.k_neighbors = kn
                    need_rebuild = True

            if need_reextract:
                for ref in self.state.references:
                    ref.embeddings = None

            if need_rebuild and self.state.references:
                self._rebuild_bank_unlocked()

        return self.get_status()

    def get_references_payload(self) -> Dict[str, Any]:
        return {
            "status": self.get_status(),
            "references": [
                {
                    "id": r.id,
                    "name": r.name,
                    "width": r.width,
                    "height": r.height,
                    "thumbnail_url": r.thumbnail_url,
                    "preview_url": r.preview_url,
                    "grid_h": r.grid_h,
                    "grid_w": r.grid_w,
                }
                for r in self.state.references
            ],
        }

    def inspect_image(
        self,
        name: str,
        pil_img: Image.Image,
        threshold: Optional[float] = None,
        smooth_sigma: float = 0.9,
    ) -> Dict[str, Any]:
        """
        Run full zero-shot anomaly inspection on a query image against the current
        PatchCore memory bank. Returns rich explainability payloads.
        """
        with self._lock:
            if not self.state.references or self.state.bank_embeddings is None:
                raise ValueError("No reference images loaded yet. Add at least 1 normal reference first.")
            img_size = self.state.img_size
            fusion_mode = self.state.fusion_mode
            k = max(1, min(self.state.k_neighbors, self.state.bank_embeddings.shape[0]))
            bank = self.state.bank_embeddings
            bank_ref = self.state.bank_ref_idx
            bank_gy = self.state.bank_gy
            bank_gx = self.state.bank_gx
            pca_basis = self.state.pca_basis
            rec_threshold = float(self.state.calibration.get("recommended_threshold", 0.32))
            b_mean = float(self.state.calibration.get("baseline_mean", 0.14))
            b_std = max(float(self.state.calibration.get("baseline_std", 0.04)), 1e-4)

        assert bank_ref is not None and bank_gy is not None and bank_gx is not None

        rgb = pil_img.convert("RGB")
        orig_w, orig_h = rgb.size
        # Keep display copy bounded for snappy UI
        disp = rgb.copy()
        disp.thumbnail((840, 840), Image.Resampling.LANCZOS)
        disp_w, disp_h = disp.size

        # 1. Extract dense DINOv2 patch tokens
        q_emb, gh, gw, extract_ms = self.extract_patches(
            rgb, img_size=img_size, fusion_mode=fusion_mode
        )

        # 2. Fast vectorized cosine distance search against memory bank
        t_match = time.perf_counter()
        sim = q_emb @ bank.T  # (H*W, M)
        dist = 1.0 - np.clip(sim, -1.0, 1.0)

        # Find exact nearest neighbor (for live patch-to-patch X-Ray correspondence)
        nn_idx = np.argmin(dist, axis=1)
        nn_dist = dist[np.arange(dist.shape[0]), nn_idx]

        # Top-k average distance for robust anomaly scoring
        if k > 1:
            topk_idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
            topk_dists = np.take_along_axis(dist, topk_idx, axis=1)
            patch_scores = topk_dists.mean(axis=1)
        else:
            patch_scores = nn_dist

        raw_grid = patch_scores.reshape(gh, gw).astype(np.float32)

        # 3. Gaussian smoothing on patch grid + smooth upsample to display resolution
        sigma = float(np.clip(smooth_sigma, 0.0, 3.0))
        if sigma > 0.05:
            smooth_grid = ndimage.gaussian_filter(raw_grid, sigma=sigma)
        else:
            smooth_grid = raw_grid

        zoom_y = disp_h / float(gh)
        zoom_x = disp_w / float(gw)
        upsampled = ndimage.zoom(smooth_grid, (zoom_y, zoom_x), order=3)
        upsampled = np.clip(upsampled, 0.0, 1.0).astype(np.float32)
        # Ensure exact dimensions match display image
        if upsampled.shape != (disp_h, disp_w):
            pil_tmp = Image.fromarray((upsampled * 255).astype(np.uint8), mode="L")
            pil_tmp = pil_tmp.resize((disp_w, disp_h), Image.Resampling.BICUBIC)
            upsampled = np.asarray(pil_tmp, dtype=np.float32) / 255.0

        # 4. Scoring & verdict
        eff_threshold = float(threshold) if threshold is not None else rec_threshold
        flat_sorted = np.sort(patch_scores)
        top_n = max(3, int(len(flat_sorted) * 0.015))
        image_score = float(flat_sorted[-top_n:].mean())
        max_score = float(flat_sorted[-1])
        mean_score = float(flat_sorted.mean())
        z_score = float((max_score - b_mean) / b_std)

        # 5. Connected-component defect localization
        defects, anom_area_pct = _extract_defects(upsampled, eff_threshold)

        # Robust verdict based on image-level score OR localized defect region
        if image_score >= eff_threshold or len(defects) >= 1:
            verdict = "DEFECT"
        elif image_score >= eff_threshold * 0.84 or max_score >= eff_threshold * 1.15:
            verdict = "WARNING"
        else:
            verdict = "PASS"

        # 6. DINOv2 PCA semantic feature visualization
        pca_rgb, _ = _fit_pca_rgb(q_emb, gh, gw, ref_basis=pca_basis)
        pca_img = Image.fromarray((pca_rgb * 255.0).astype(np.uint8), mode="RGB").resize(
            (disp_w, disp_h), Image.Resampling.BICUBIC
        )

        # 7. Patch correspondence lookup table for hover X-Ray
        matches_ref_idx = bank_ref[nn_idx].reshape(gh, gw).tolist()
        matches_ref_gy = bank_gy[nn_idx].reshape(gh, gw).tolist()
        matches_ref_gx = bank_gx[nn_idx].reshape(gh, gw).tolist()
        patch_dist_grid = np.round(raw_grid, 4).tolist()

        match_ms = (time.perf_counter() - t_match) * 1000.0

        # Continuous distance heatmap encoded linearly in [0, 1] for client-side live colormap & threshold!
        # Map real cosine distance [0.0, 1.0] directly into 0..255 (precision 0.0039)
        score_map_url = _array_to_gray_png_url(upsampled)

        # Also save a downsampled float grid for instant client-side re-thresholding stats
        return {
            "id": uuid.uuid4().hex[:10],
            "name": name,
            "width": orig_w,
            "height": orig_h,
            "display_width": disp_w,
            "display_height": disp_h,
            "image_url": _image_to_data_url(disp, "JPEG"),
            "score_map_url": score_map_url,
            "pca_map_url": _image_to_data_url(pca_img, "PNG"),
            "grid_h": gh,
            "grid_w": gw,
            "threshold_used": round(eff_threshold, 3),
            "recommended_threshold": round(rec_threshold, 3),
            "verdict": verdict,
            "image_score": round(image_score, 4),
            "max_score": round(max_score, 4),
            "mean_score": round(mean_score, 4),
            "z_score": round(z_score, 2),
            "anomaly_area_pct": anom_area_pct,
            "defect_count": len(defects),
            "defects": defects,
            "latency_ms": {
                "extract": round(extract_ms, 1),
                "match": round(match_ms, 1),
                "total": round(extract_ms + match_ms, 1),
            },
            "config_snapshot": {
                "img_size": img_size,
                "fusion_mode": fusion_mode,
                "k_neighbors": k,
                "memory_bank_size": int(bank.shape[0]),
            },
            "patch_xray": {
                "scores": patch_dist_grid,
                "ref_idx": matches_ref_idx,
                "ref_gy": matches_ref_gy,
                "ref_gx": matches_ref_gx,
            },
        }
