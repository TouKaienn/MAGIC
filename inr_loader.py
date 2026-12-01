from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from magic.checkpoint import load_checkpoint, reconstruct_volume


class INRModel(nn.Module):

    def __init__(self,
                 backbone: nn.Module,
                 fg_levels: list,
                 full_shape: tuple,
                 data_min: float,
                 data_max: float,
                 data_device: str,
                 mode: str = "mlp"):
        super().__init__()
        self.backbone = backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self._fg_levels = [level.detach() for level in fg_levels]
        self.full_shape = tuple(int(s) for s in full_shape)
        self.shape = self.full_shape

        self._min = torch.tensor([float(data_min)])
        self._max = torch.tensor([float(data_max)])
        self.data_device = data_device
        self._mode = "mlp"
        self._decoded = None
        self._grad = None
        if mode == "decoded":
            self.set_query_mode("decoded")

    def min(self) -> torch.Tensor:
        return self._min

    def max(self) -> torch.Tensor:
        return self._max

    def get_volume_extents(self) -> tuple:
        return self.full_shape

    def set_fg_levels(self, new_levels: list) -> None:
        self._fg_levels = [level.detach().to(self.data_device) for level in new_levels]
        self._grad = None
        if self._decoded is not None:
            self._decoded = None
            if self._mode == "decoded":
                self.set_query_mode("decoded")

    def set_minmax(self, lo: float, hi: float) -> None:
        self._min = torch.tensor([float(lo)])
        self._max = torch.tensor([float(hi)])

    @torch.no_grad()
    def set_query_mode(self, mode: str) -> None:
        assert mode in ("mlp", "decoded")
        if mode == "decoded" and self._decoded is None:
            self._decoded = self._decode_full_volume()

            self._min = self._decoded.flatten().min().detach().cpu().reshape(1)
            self._max = self._decoded.flatten().max().detach().cpu().reshape(1)
        self._mode = mode

    @torch.no_grad()
    def _decode_full_volume(self, batch: int = 2 ** 18) -> torch.Tensor:
        return reconstruct_volume(self.backbone, self._fg_levels, self.full_shape,
                                  self.data_device, batch=batch)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_device = x.device
        x = x.to(self.data_device)
        if self._mode == "decoded":

            x_flip = x.flip(-1)
            y = F.grid_sample(self._decoded,
                              x_flip.reshape(([1] * x_flip.shape[-1])
                                              + list(x_flip.shape)),
                              mode="bilinear",
                              align_corners=True).reshape(-1, 1)
        else:
            y = self.backbone(x, levels=self._fg_levels)
        return y.to(x_device)

    @torch.no_grad()
    def _ensure_grad(self):
        if self._grad is not None:
            return
        assert self._mode == "decoded", (
            "_ensure_grad() is the decoded-mode gradient. It used to silently "
            "flip the model into decoded mode when called from mlp mode, which "
            "meant --inr_mode mlp was a no-op the moment shading was on (the "
            "first gradient() call downgraded it) -- so 'network-level' timings "
            "were really measuring decode-once + grid_sample, the same code "
            "path as the GT render. mlp mode now finite-differences through the "
            "backbone instead; see gradient().")
        vol = self._decoded

        pad = (1, 1, 1, 1, 1, 1)
        vp = F.pad(vol, pad, mode="replicate")
        g0 = (vp[:, :, 2:, 1:-1, 1:-1] - vp[:, :, :-2, 1:-1, 1:-1]) * 0.5
        g1 = (vp[:, :, 1:-1, 2:, 1:-1] - vp[:, :, 1:-1, :-2, 1:-1]) * 0.5
        g2 = (vp[:, :, 1:-1, 1:-1, 2:] - vp[:, :, 1:-1, 1:-1, :-2]) * 0.5

        self._grad = torch.cat([g0, g1, g2], dim=1)

    @torch.no_grad()
    def _gradient_fd(self, x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        x = x.to(self.data_device)
        N = x.shape[0]
        offs = torch.zeros(6, 3, device=self.data_device, dtype=x.dtype)
        offs[0, 0], offs[1, 0] = eps, -eps
        offs[2, 1], offs[3, 1] = eps, -eps
        offs[4, 2], offs[5, 2] = eps, -eps
        pts = (x[None] + offs[:, None, :]).clamp_(-1.0, 1.0).reshape(-1, 3)
        v = self.backbone(
            pts, levels=self._fg_levels).view(6, N)
        return torch.stack([(v[0] - v[1]) / (2 * eps),
                            (v[2] - v[3]) / (2 * eps),
                            (v[4] - v[5]) / (2 * eps)], dim=-1)

    @torch.no_grad()
    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        if self._mode != "decoded":
            return self._gradient_fd(x).to(x.device)
        self._ensure_grad()
        x_device = x.device
        x = x.to(self.data_device)
        x_flip = x.flip(-1)
        g = F.grid_sample(self._grad,
                           x_flip.reshape(([1] * x_flip.shape[-1])
                                           + list(x_flip.shape)),
                           mode="bilinear",
                           align_corners=True)
        g = g.squeeze(-2).squeeze(-2).squeeze(0).T

        return g.to(x_device)

def load_inr(save_dir,
             device: str = "cuda:0",
             data_device: Optional[str] = None,
             mode: str = "mlp") -> INRModel:
    """Load the canonical MAGIC checkpoint behind the renderer's query interface."""
    data_device = data_device or device
    loaded = load_checkpoint(save_dir, device=data_device)
    opt = loaded.metadata["opt"]
    model = INRModel(
        backbone=loaded.model,
        fg_levels=loaded.levels,
        full_shape=tuple(opt["full_shape"]),
        data_min=float(opt["data_min"]),
        data_max=float(opt["data_max"]),
        data_device=data_device,
        mode=mode,
    )
    print(f"[inr_loader] loaded {Path(save_dir).name}: "
          f"full_shape={model.full_shape}  "
          f"data_range=[{model._min.item():.4f},{model._max.item():.4f}]  "
          f"features={loaded.feature_path.name}")
    return model
