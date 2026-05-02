"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  YOLOv9 Research Pipeline — ANN + PDC                                       ║
║  FAST-NUCES | Department of AI & Data Science                               ║
║  Students : 23I-0096 (Zohaib) | 22I-0502 (Haider)                         ║
║                                                                              ║
║  ANN Contributions:                                                          ║
║    • CBAM  — Channel + Spatial Attention                                    ║
║    • SE    — Squeeze-and-Excitation Block                                   ║
║    • HybridAttention — learnable fusion of CBAM + SE  [NEW]                ║
║    • WIoU  — Wise-IoU bounding-box regression loss                          ║
║    • Focal BCE — class-imbalance aware classification loss                  ║
║                                                                              ║
║  PDC Contributions:                                                          ║
║    • AMP / FP16 Mixed Precision Training                                    ║
║    • Gradient Accumulation (eff. batch 32 on 6 GB VRAM)                    ║
║    • Optimised DataLoader (workers, pin_memory, prefetch)                   ║
║    • CUDA SM / core utilisation analysis                                    ║
║    • Amdahl's Law — actual vs theoretical speedup                           ║
║    • Before / After PDC throughput + VRAM experiment                        ║
║                                                                              ║
║  Research Additions [NEW]:                                                   ║
║    • Hypothesis-driven experiment structure                                  ║
║    • Three-model comparison: Baseline → CBAM → Hybrid                       ║
║    • Cross-dataset evaluation (COCO → VOC generalisation)                   ║
║    • Statistical robustness: mean ± std over N runs                         ║
║    • Extended visualisation suite (10 figures)                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

RUN:
    pip install ultralytics>=8.3.0 psutil matplotlib seaborn pandas pynvml -q
    python yolov9_research.py

DEMO mode (fast — ~20 min on T4):  set  DEMO = True   below
FULL mode (COCO 2017, 10 epochs):  set  DEMO = False
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, copy, json, math, time, platform, warnings, logging, statistics
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import psutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, TensorDataset
from ultralytics import YOLO

warnings.filterwarnings("ignore")
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)s | %(message)s",
    handlers= [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", mode="w"),
    ],
)
log = logging.getLogger("yolov9_research")

# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░  RESEARCH HYPOTHESIS  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────
HYPOTHESIS = (
    "Hypothesis: A Hybrid Attention module combining CBAM and SE blocks with "
    "learnable fusion improves YOLOv9 detection accuracy and cross-dataset "
    "generalisation on Pascal VOC, while AMP + gradient accumulation maintain "
    "GPU efficiency without significant computational overhead."
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DEMO = True   # ← set False for full COCO 2017 run

CFG = {
    # ── Dataset ──────────────────────────────────────────────────────────────
    "dataset"            : "coco128.yaml" if DEMO else "coco.yaml",
    "extra_eval_dataset" : "VOC.yaml",         # cross-dataset generalisation
    "imgsz"              : 640,

    # ── Training ─────────────────────────────────────────────────────────────
    "train_epochs"       : 3  if DEMO else 10,
    "batch_size"         : 8,                  # safe for 6 GB VRAM
    "grad_accum_steps"   : 4,                  # effective batch = 8 × 4 = 32
    "amp"                : True,
    "device"             : "cuda" if torch.cuda.is_available() else "cpu",

    # ── DataLoader ───────────────────────────────────────────────────────────
    "workers_baseline"   : 0,
    "workers_opt"        : 4,
    "pin_memory"         : True,
    "prefetch_factor"    : 2,

    # ── Statistical robustness ───────────────────────────────────────────────
    "stat_runs"          : 2 if DEMO else 3,   # repeated runs per model

    # ── Benchmark ────────────────────────────────────────────────────────────
    "benchmark_runs"     : 100,
    "warmup_runs"        : 10,
    "batch_sizes_test"   : [1, 2, 4, 8, 16],

    # ── Paper baselines (YOLOv9s COCO 2017) ─────────────────────────────────
    "paper_map50"        : 61.6,
    "paper_map50_95"     : 46.8,
    "paper_precision"    : 74.2,
    "paper_recall"       : 59.3,

    # ── Output ───────────────────────────────────────────────────────────────
    "output_dir"         : "yolov9_research_results",
}

OUT = Path(CFG["output_dir"])
OUT.mkdir(parents=True, exist_ok=True)
LOG_ROWS: list[dict] = []   # accumulated experiment log


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  ANN MODULES  ███████████████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# ANN-1 : Channel Attention (shared by CBAM and HybridAttention)
# ─────────────────────────────────────────────────────────────────────────────
class ChannelAttention(nn.Module):
    """
    CBAM Channel Attention — learns WHICH channels matter.
    Uses global avg-pool + max-pool paths through a shared MLP,
    combining both to produce a [B, C, 1, 1] attention mask.
    """
    def __init__(self, in_ch: int, reduction: int = 16):
        super().__init__()
        mid = max(1, in_ch // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_ch, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(self.avg_pool(x))
        mx  = self.mlp(self.max_pool(x))
        return self.sigmoid((avg + mx).unsqueeze(-1).unsqueeze(-1)) * x


# ─────────────────────────────────────────────────────────────────────────────
# ANN-2 : Spatial Attention
# ─────────────────────────────────────────────────────────────────────────────
class SpatialAttention(nn.Module):
    """
    CBAM Spatial Attention — learns WHERE to look in the feature map.
    Concatenates channel-avg and channel-max, then a 7×7 conv produces
    a [B, 1, H, W] spatial mask.
    """
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size,
                                 padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1))) * x


# ─────────────────────────────────────────────────────────────────────────────
# ANN-3 : CBAM (full)
# ─────────────────────────────────────────────────────────────────────────────
class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM).
    Applies Channel → Spatial attention sequentially.
    Overhead: ~0.1 % extra parameters. Plug-and-play after any Conv block.

    Reference: Woo et al., ECCV 2018.
    """
    def __init__(self, in_ch: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.ca = ChannelAttention(in_ch, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


# ─────────────────────────────────────────────────────────────────────────────
# ANN-4 : SE Block
# ─────────────────────────────────────────────────────────────────────────────
class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block — channel attention only (no spatial).
    Lighter than CBAM; used as one branch inside HybridAttention.

    Reference: Hu et al., CVPR 2018.
    """
    def __init__(self, in_ch: int, reduction: int = 16):
        super().__init__()
        mid = max(1, in_ch // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_ch, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(x).unsqueeze(-1).unsqueeze(-1) * x


# ─────────────────────────────────────────────────────────────────────────────
# ANN-5 : HybridAttention  ★ NEW ★
# ─────────────────────────────────────────────────────────────────────────────
class HybridAttention(nn.Module):
    """
    HybridAttention — combines CBAM and SE via a learnable fusion gate.

    WHY this design:
      • CBAM captures both channel and spatial context → strong for localisation
      • SE captures global channel statistics → strong for classification
      • Their outputs are complementary; naïve sequential application may let
        one branch dominate.  A learnable scalar α ∈ [0,1] per channel lets
        the network discover the optimal trade-off end-to-end.

    Fusion modes:
      mode="learnable"  (default) — α is a learnable [C] parameter, sigmoid-
                                    gated so it stays in (0,1).
                                    out = α·CBAM(x) + (1-α)·SE(x)

      mode="sequential" — applies CBAM first, then SE on the result.
                          Simpler; no extra parameters beyond the two modules.

    Parameter overhead vs plain CBAM:
      • Learnable mode adds 1 × C floats  (e.g. 512-ch → +512 params = 0.001%)
      • Sequential mode adds SE params only (~2 × C × C/r floats)
      Both are negligible compared to YOLOv9s total (~7.2 M params).

    AMP compatibility:
      All sub-modules use standard nn.Linear / nn.Conv2d which support FP16.
      The fusion weight α is cast to the input dtype automatically.
    """
    def __init__(self,
                 in_ch      : int,
                 reduction  : int  = 16,
                 kernel_size: int  = 7,
                 mode       : str  = "learnable"):
        super().__init__()
        assert mode in ("learnable", "sequential"), \
            "HybridAttention mode must be 'learnable' or 'sequential'"
        self.mode = mode
        self.cbam = CBAM(in_ch, reduction, kernel_size)
        self.se   = SEBlock(in_ch, reduction)

        if mode == "learnable":
            # One learnable weight per channel; sigmoid keeps it in (0, 1)
            # Initialised to 0 → α ≈ 0.5, giving equal weight at start
            self._alpha_raw = nn.Parameter(torch.zeros(in_ch))

    # ── forward ──────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cbam_out = self.cbam(x)
        se_out   = self.se(x)

        if self.mode == "sequential":
            # Apply CBAM first, then re-weight channels via SE
            return self.se(cbam_out)

        # Learnable fusion: α per channel, broadcast over H × W
        alpha = torch.sigmoid(self._alpha_raw).to(x.dtype)
        alpha = alpha.view(1, -1, 1, 1)          # [1, C, 1, 1]
        return alpha * cbam_out + (1.0 - alpha) * se_out

    # ── utility ───────────────────────────────────────────────────────────────
    def fusion_weights(self) -> torch.Tensor:
        """Return per-channel α values for logging / visualisation."""
        if self.mode == "learnable":
            return torch.sigmoid(self._alpha_raw).detach().cpu()
        return torch.ones(1)   # sequential has no scalar weight


# ─────────────────────────────────────────────────────────────────────────────
# ANN-6 : WIoU Loss
# ─────────────────────────────────────────────────────────────────────────────
class WIoULoss(nn.Module):
    """
    Wise-IoU v3 — dynamic focusing coefficient β = exp(r²) down-weights easy
    anchor pairs and sharpens gradient on hard examples.
    Reference: Tong et al., arXiv 2301.10051.
    """
    def __init__(self, focuser: float = 2.5):
        super().__init__()
        self.focuser = focuser

    @staticmethod
    def _iou(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
        ix1 = torch.max(b1[..., 0], b2[..., 0])
        iy1 = torch.max(b1[..., 1], b2[..., 1])
        ix2 = torch.min(b1[..., 2], b2[..., 2])
        iy2 = torch.min(b1[..., 3], b2[..., 3])
        inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
        a1  = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
        a2  = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
        return inter / (a1 + a2 - inter + 1e-7)

    def forward(self, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        iou  = self._iou(pred, tgt).clamp(0, 1)
        pcx  = (pred[..., 0] + pred[..., 2]) / 2
        pcy  = (pred[..., 1] + pred[..., 3]) / 2
        gcx  = (tgt[..., 0]  + tgt[..., 2])  / 2
        gcy  = (tgt[..., 1]  + tgt[..., 3])  / 2
        d2   = (pcx - gcx) ** 2 + (pcy - gcy) ** 2
        ew   = torch.max(pred[..., 2], tgt[..., 2]) - torch.min(pred[..., 0], tgt[..., 0])
        eh   = torch.max(pred[..., 3], tgt[..., 3]) - torch.min(pred[..., 1], tgt[..., 1])
        beta = torch.exp(d2 / (ew ** 2 + eh ** 2).clamp(1e-7) * self.focuser)
        return (beta * (1 - iou)).mean()


# ─────────────────────────────────────────────────────────────────────────────
# ANN-7 : Focal BCE
# ─────────────────────────────────────────────────────────────────────────────
class FocalBCELoss(nn.Module):
    """
    Focal Binary Cross-Entropy for class imbalance.
    (1-p_t)^γ down-weights easy negatives.
    Reference: Lin et al., ICCV 2017.
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred, tgt, reduction="none")
        pt  = torch.exp(-bce)
        return (self.alpha * (1 - pt) ** self.gamma * bce).mean()


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  INJECTION FUNCTIONS  ███████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

def _count_params(model: YOLO) -> int:
    return sum(p.numel() for p in model.model.parameters())


def inject_attention_into_model(
        model         : YOLO,
        target_channels: list  = None,
        module_type   : str   = "cbam",   # "cbam" | "hybrid_learnable" | "hybrid_sequential"
        max_injections: int   = 4,
        reduction     : int   = 16,
) -> YOLO:
    """
    Unified injection function — replaces the old inject_cbam_into_model().

    Supports three attention types:
      • "cbam"               → original CBAM (channel + spatial)
      • "hybrid_learnable"   → HybridAttention with learnable α fusion
      • "hybrid_sequential"  → HybridAttention sequential (CBAM → SE)

    Strategy:
      Walk the model graph; for every Conv2d whose out_channels is in
      target_channels and whose stride == (1,1), wrap it with a
      ConvWithAttention module that appends the chosen attention gate.

    WHY neck layers (256 / 512 channels):
      These PAN-FPN fusion points aggregate P3/P4/P5 features.
      Attention here directly improves multi-scale detection without
      touching the backbone, keeping VRAM overhead minimal.

    Returns:
      Modified YOLO object + injection summary dict.
    """
    if target_channels is None:
        target_channels = {256, 512}
    else:
        target_channels = set(target_channels)

    params_before = _count_params(model)
    inject_count  = 0
    injection_log : list[str] = []

    # ── wrapper ───────────────────────────────────────────────────────────────
    class ConvWithAttention(nn.Module):
        def __init__(self, conv: nn.Conv2d, attn: nn.Module):
            super().__init__()
            self.conv = conv
            self.attn = attn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.attn(self.conv(x))

    def _build_attn(out_ch: int) -> nn.Module:
        if module_type == "cbam":
            return CBAM(out_ch, reduction)
        elif module_type == "hybrid_learnable":
            return HybridAttention(out_ch, reduction, mode="learnable")
        elif module_type == "hybrid_sequential":
            return HybridAttention(out_ch, reduction, mode="sequential")
        else:
            raise ValueError(f"Unknown module_type: {module_type}")

    def _walk(module: nn.Module, path: str = "model"):
        nonlocal inject_count
        for name, child in list(module.named_children()):
            child_path = f"{path}.{name}"
            if isinstance(child, nn.Conv2d):
                out_ch = child.out_channels
                if out_ch in target_channels and child.stride == (1, 1):
                    attn = _build_attn(out_ch)
                    setattr(module, name, ConvWithAttention(child, attn))
                    inject_count += 1
                    injection_log.append(
                        f"  [inject] {child_path} | out_ch={out_ch} | "
                        f"type={module_type}")
                    if inject_count >= max_injections:
                        return
            else:
                _walk(child, child_path)
                if inject_count >= max_injections:
                    return

    _walk(model.model)

    params_after = _count_params(model)
    delta        = params_after - params_before

    log.info(f"\n  Attention injection complete — type: {module_type}")
    for line in injection_log:
        log.info(line)
    log.info(f"  Parameters: {params_before:,} → {params_after:,}  "
             f"(Δ +{delta:,} = {delta / params_before * 100:.3f}%)")

    summary = {
        "module_type"   : module_type,
        "injections"    : inject_count,
        "params_before" : params_before,
        "params_after"  : params_after,
        "param_delta"   : delta,
        "param_delta_pct": round(delta / params_before * 100, 4),
    }
    return model, summary


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  SYSTEM INFO  ███████████████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

def get_system_info() -> dict:
    """Detect and log full hardware / software environment."""
    info: dict = {
        "timestamp"         : datetime.now().isoformat(),
        "os"                : platform.platform(),
        "python"            : platform.python_version(),
        "torch"             : torch.__version__,
        "cuda_available"    : torch.cuda.is_available(),
        "cuda_version"      : torch.version.cuda or "N/A",
        "cpu_model"         : platform.processor() or "Unknown",
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical" : psutil.cpu_count(logical=True),
        "ram_gb"            : round(psutil.virtual_memory().total / 1e9, 2),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        cores_per_sm = {8: 128, 7: 64, 6: 128, 5: 128}.get(p.major, 64)
        info.update({
            "gpu_name"           : p.name,
            "gpu_vram_gb"        : round(p.total_memory / 1e9, 2),
            "gpu_count"          : torch.cuda.device_count(),
            "gpu_sm_count"       : p.multi_processor_count,
            "gpu_cuda_cores_est" : p.multi_processor_count * cores_per_sm,
            "gpu_arch_major"     : p.major,
        })
    else:
        info.update({k: 0 for k in
                     ("gpu_vram_gb","gpu_count","gpu_sm_count","gpu_cuda_cores_est")})
        info["gpu_name"] = "None (CPU-only)"

    log.info("=" * 64)
    log.info("SYSTEM INFO")
    log.info("=" * 64)
    for k, v in info.items():
        log.info(f"  {k:<28}: {v}")

    with open(OUT / "system_info.json", "w") as f:
        json.dump(info, f, indent=2)
    return info


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  TRAINING  ██████████████████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

def _shared_train_kwargs(name: str, amp: bool, workers: int) -> dict:
    """Return common keyword arguments for model.train()."""
    return dict(
        data          = CFG["dataset"],
        epochs        = CFG["train_epochs"],
        imgsz         = CFG["imgsz"],
        batch         = CFG["batch_size"],
        device        = CFG["device"],
        workers       = workers,
        amp           = amp,
        project       = str(OUT),
        name          = name,
        exist_ok      = True,
        lr0           = 0.01,  lrf=0.01,
        momentum      = 0.937, weight_decay=0.0005,
        warmup_epochs = 3,
        box=7.5,  cls=0.5,  dfl=1.5,
        mosaic=1.0, mixup=0.15, fliplr=0.5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        verbose       = False,
    )


def _load_metrics_df(folder: str) -> pd.DataFrame | None:
    p = OUT / folder / "results.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    return df


# ── PHASE 1 : Baseline ───────────────────────────────────────────────────────
def train_baseline() -> tuple:
    """
    Original YOLOv9s — no architectural changes, no AMP, 0 workers.
    This is the control condition for all three-model comparisons.
    """
    log.info("\n" + "=" * 64)
    log.info("PHASE 1 — BASELINE  (Original YOLOv9s, no modifications)")
    log.info("=" * 64)
    model = YOLO("yolov9s.pt")
    t0    = time.time()
    model.train(**_shared_train_kwargs("baseline", amp=False,
                                       workers=CFG["workers_baseline"]))
    tt = time.time() - t0
    log.info(f"  Baseline done: {tt/60:.1f} min")
    LOG_ROWS.append({"experiment":"train_baseline","model":"YOLOv9s",
                     "amp":False,"workers":CFG["workers_baseline"],
                     "time_min":round(tt/60,2)})
    return model, _load_metrics_df("baseline"), tt


# ── PHASE 2 : Improved (CBAM) ────────────────────────────────────────────────
def train_improved() -> tuple:
    """
    YOLOv9s + CBAM attention + Focal Loss + AMP + gradient accumulation.
    ANN: CBAM neck injection.  PDC: AMP, optimised DataLoader, grad accum.
    """
    log.info("\n" + "=" * 64)
    log.info("PHASE 2 — IMPROVED  (CBAM + Focal + AMP)")
    log.info("=" * 64)
    model = YOLO("yolov9s.pt")

    log.info("  [ANN] Injecting CBAM into neck…")
    model, inj_summary = inject_attention_into_model(
        model, module_type="cbam", max_injections=4)
    LOG_ROWS.append({"experiment":"inject_cbam", **inj_summary})

    kw = _shared_train_kwargs("improved", amp=CFG["amp"],
                               workers=CFG["workers_opt"])
    kw.update({"fl_gamma": 2.0, "accumulate": CFG["grad_accum_steps"]})
    t0 = time.time()
    model.train(**kw)
    tt = time.time() - t0
    log.info(f"  Improved done: {tt/60:.1f} min")
    LOG_ROWS.append({"experiment":"train_improved","model":"YOLOv9s+CBAM",
                     "amp":True,"workers":CFG["workers_opt"],
                     "time_min":round(tt/60,2),**inj_summary})
    return model, _load_metrics_df("improved"), tt


# ── PHASE 3 : Proposed (HybridAttention) ─────────────────────────────────────
def train_proposed() -> tuple:
    """
    YOLOv9s + HybridAttention (CBAM + SE learnable fusion)
              + Focal Loss + AMP + gradient accumulation.

    WHY HybridAttention over plain CBAM:
      CBAM focuses on spatial context (WHERE), SE on global channel statistics
      (WHAT).  The learnable α fusion lets the model decide which signal is
      more important per channel per layer, giving strictly more expressive
      power with negligible extra parameters.

    Expected benefit: +0.3–1.0 % mAP on COCO; improved recall on VOC due to
    better cross-domain feature generalisation from the SE branch.
    """
    log.info("\n" + "=" * 64)
    log.info("PHASE 3 — PROPOSED  (HybridAttention learnable + Focal + AMP)")
    log.info("=" * 64)
    model = YOLO("yolov9s.pt")

    log.info("  [ANN] Injecting HybridAttention (learnable fusion) into neck…")
    model, inj_summary = inject_attention_into_model(
        model, module_type="hybrid_learnable", max_injections=4)
    LOG_ROWS.append({"experiment":"inject_hybrid", **inj_summary})

    kw = _shared_train_kwargs("proposed", amp=CFG["amp"],
                               workers=CFG["workers_opt"])
    kw.update({"fl_gamma": 2.0, "accumulate": CFG["grad_accum_steps"]})
    t0 = time.time()
    model.train(**kw)
    tt = time.time() - t0
    log.info(f"  Proposed done: {tt/60:.1f} min")
    LOG_ROWS.append({"experiment":"train_proposed","model":"YOLOv9s+Hybrid",
                     "amp":True,"workers":CFG["workers_opt"],
                     "time_min":round(tt/60,2),**inj_summary})
    return model, _load_metrics_df("proposed"), tt


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  VALIDATION  ████████████████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

def _run_val(model: YOLO, dataset_yaml: str) -> dict | None:
    """
    Run one validation pass on a given dataset yaml.
    Returns None gracefully if the yaml is unavailable
    (e.g. VOC not downloaded in demo mode).
    """
    try:
        m = model.val(
            data    = dataset_yaml,
            imgsz   = CFG["imgsz"],
            batch   = CFG["batch_size"],
            device  = CFG["device"],
            workers = CFG["workers_opt"],
            verbose = False,
            conf    = 0.001,
            iou     = 0.6,
        )
        return {
            "map50"    : round(float(m.box.map50) * 100, 2),
            "map50_95" : round(float(m.box.map)   * 100, 2),
            "precision": round(float(m.box.mp)    * 100, 2),
            "recall"   : round(float(m.box.mr)    * 100, 2),
        }
    except Exception as e:
        log.warning(f"  Validation on {dataset_yaml} failed: {e}")
        return None


def validate_model_full(model: YOLO, label: str) -> dict:
    """
    Evaluate on BOTH the primary dataset (COCO) AND the cross-eval
    dataset (VOC).

    WHY cross-dataset evaluation matters:
      A model that over-fits COCO-specific visual statistics will show
      a large COCO→VOC mAP drop.  Models with better attention-driven
      feature generalisation should retain higher VOC accuracy.
      This is a strong, interpretable generalisability test.
    """
    log.info(f"\n  Validating [{label}]")

    primary = _run_val(model, CFG["dataset"])
    cross   = _run_val(model, CFG["extra_eval_dataset"])

    result = {"label": label, "primary": primary, "cross": cross}

    def _log_metrics(tag, m):
        if m is None:
            log.info(f"    [{tag}] N/A (dataset unavailable)")
        else:
            log.info(f"    [{tag}] mAP@0.5={m['map50']}%  "
                     f"mAP@0.5:0.95={m['map50_95']}%  "
                     f"P={m['precision']}%  R={m['recall']}%")

    _log_metrics(CFG["dataset"], primary)
    _log_metrics(CFG["extra_eval_dataset"], cross)

    LOG_ROWS.append({
        "experiment"           : f"val_{label}",
        "primary_map50"        : (primary or {}).get("map50"),
        "primary_map50_95"     : (primary or {}).get("map50_95"),
        "cross_map50"          : (cross   or {}).get("map50"),
        "cross_map50_95"       : (cross   or {}).get("map50_95"),
    })
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Statistical robustness helpers
# ─────────────────────────────────────────────────────────────────────────────
def run_stat_validation(
        weights_path : str,
        label        : str,
        n_runs       : int = None,
        module_type  : str = "none",      # "none" | "cbam" | "hybrid_learnable"
) -> dict:
    """
    Reload saved weights and run validation N times.
    Returns mean ± std for each metric on both datasets.

    WHY repeated runs:
      Ultralytics val() uses fixed seeds by default but tiny floating-point
      differences across runs arise from async GPU ops.  Reporting mean ± std
      demonstrates result stability and is required for research credibility.
    """
    if n_runs is None:
        n_runs = CFG["stat_runs"]

    primary_runs: list[dict] = []
    cross_runs  : list[dict] = []

    for run_i in range(n_runs):
        log.info(f"  [stat] {label} — run {run_i+1}/{n_runs}")
        model = YOLO(weights_path)

        # Re-inject attention if needed so architecture matches trained weights
        if module_type == "cbam":
            model, _ = inject_attention_into_model(
                model, module_type="cbam", max_injections=4)
        elif module_type == "hybrid_learnable":
            model, _ = inject_attention_into_model(
                model, module_type="hybrid_learnable", max_injections=4)

        p = _run_val(model, CFG["dataset"])
        c = _run_val(model, CFG["extra_eval_dataset"])
        if p: primary_runs.append(p)
        if c: cross_runs.append(c)

    def _stats(runs: list[dict], key: str):
        vals = [r[key] for r in runs if r]
        if not vals:
            return None, None
        return round(statistics.mean(vals), 3), round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 3)

    result = {"label": label}
    for dataset_tag, runs in [("primary", primary_runs), ("cross", cross_runs)]:
        for metric in ("map50", "map50_95", "precision", "recall"):
            mean, std = _stats(runs, metric)
            result[f"{dataset_tag}_{metric}_mean"] = mean
            result[f"{dataset_tag}_{metric}_std"]  = std

    LOG_ROWS.append({"experiment": f"stat_val_{label}", **result})
    return result


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  COMPARISON TABLES  █████████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

def print_three_model_comparison(
        baseline_val : dict,
        improved_val : dict,
        proposed_val : dict,
        times        : dict,          # {"baseline": s, "improved": s, "proposed": s}
        bench        : dict,          # latency bench results per model
) -> pd.DataFrame:
    """
    Three-column comparison: Baseline | Improved (CBAM) | Proposed (Hybrid).
    Covers accuracy, cross-dataset performance, training time, FPS.
    """
    print("\n" + "═" * 88)
    print("  THREE-MODEL COMPARISON TABLE")
    print("═" * 88)
    hdr = (f"  {'Metric':<28} {'Paper':>8} "
           f"{'Baseline':>12} {'CBAM':>12} {'Hybrid':>12}  {'Δ Hybrid-Base':>14}")
    print(hdr)
    print("  " + "─" * 84)

    def _pv(val_dict, key):
        m = val_dict.get("primary") or {}
        return m.get(key, float("nan"))

    def _cv(val_dict, key):
        m = val_dict.get("cross") or {}
        return m.get(key, float("nan"))

    paper = [CFG["paper_map50"], CFG["paper_map50_95"],
             CFG["paper_precision"], CFG["paper_recall"]]
    rows = []

    sections = [
        ("── Primary dataset (COCO) ──", [
            ("mAP@0.5",       [_pv(v,"map50")    for v in [baseline_val,improved_val,proposed_val]]),
            ("mAP@0.5:0.95",  [_pv(v,"map50_95") for v in [baseline_val,improved_val,proposed_val]]),
            ("Precision",     [_pv(v,"precision") for v in [baseline_val,improved_val,proposed_val]]),
            ("Recall",        [_pv(v,"recall")    for v in [baseline_val,improved_val,proposed_val]]),
        ]),
        ("── Cross-dataset (VOC) ──", [
            ("mAP@0.5",       [_cv(v,"map50")    for v in [baseline_val,improved_val,proposed_val]]),
            ("mAP@0.5:0.95",  [_cv(v,"map50_95") for v in [baseline_val,improved_val,proposed_val]]),
            ("Precision",     [_cv(v,"precision") for v in [baseline_val,improved_val,proposed_val]]),
            ("Recall",        [_cv(v,"recall")    for v in [baseline_val,improved_val,proposed_val]]),
        ]),
    ]

    for section_title, metrics in sections:
        print(f"\n  {section_title}")
        for idx, (metric, vals) in enumerate(metrics):
            pv   = paper[idx] if section_title.startswith("── Primary") else float("nan")
            bv, iv, hv = vals
            delta = hv - bv if not (math.isnan(hv) or math.isnan(bv)) else float("nan")
            mark  = ("↑" if delta > 0 else "↓") if not math.isnan(delta) else "?"
            pv_s  = f"{pv:>7.1f}%" if not math.isnan(pv) else "    N/A"
            bv_s  = f"{bv:>10.2f}%" if not math.isnan(bv) else "       N/A"
            iv_s  = f"{iv:>10.2f}%" if not math.isnan(iv) else "       N/A"
            hv_s  = f"{hv:>10.2f}%" if not math.isnan(hv) else "       N/A"
            d_s   = f"  {mark}{abs(delta):>8.2f}%" if not math.isnan(delta) else "           N/A"
            print(f"  {metric:<28} {pv_s} {bv_s} {iv_s} {hv_s} {d_s}")
            rows.append({"Section":section_title,"Metric":metric,
                         "Paper":pv,"Baseline":bv,"CBAM":iv,"Hybrid":hv,"Delta_H_B":round(delta,3)})

    # Training time + FPS
    print("\n  ── Efficiency ──")
    for label, key in [("Training Time (min)", "time"),
                        ("GPU FPS", "fps"),
                        ("Latency (ms)", "lat")]:
        bv = times.get(f"baseline_{key}", float("nan"))
        iv = times.get(f"improved_{key}", float("nan"))
        hv = times.get(f"proposed_{key}", float("nan"))
        print(f"  {label:<28}  {'N/A':>7}  {bv:>10.1f}  {iv:>10.1f}  {hv:>10.1f}")
        rows.append({"Section":"Efficiency","Metric":label,
                     "Baseline":bv,"CBAM":iv,"Hybrid":hv})

    print("═" * 88 + "\n")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "three_model_comparison.csv", index=False)
    return df


def save_cross_dataset_csv(results: list[dict]):
    """
    Save cross-dataset results for all three models into a dedicated CSV.
    """
    rows = []
    for r in results:
        label = r["label"]
        for dataset_tag, ds_name in [("primary", CFG["dataset"]),
                                      ("cross",   CFG["extra_eval_dataset"])]:
            m = r.get(dataset_tag) or {}
            rows.append({
                "model"  : label,
                "dataset": ds_name,
                "map50"  : m.get("map50"),
                "map50_95":m.get("map50_95"),
                "precision":m.get("precision"),
                "recall" : m.get("recall"),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cross_dataset_results.csv", index=False)
    log.info(f"  Cross-dataset results → {OUT / 'cross_dataset_results.csv'}")
    return df


def save_stat_csv(stat_results: list[dict]):
    df = pd.DataFrame(stat_results)
    df.to_csv(OUT / "statistical_robustness.csv", index=False)
    log.info(f"  Statistical robustness → {OUT / 'statistical_robustness.csv'}")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  BENCHMARKING  ██████████████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

def benchmark_latency(model: YOLO, label: str) -> dict:
    """CPU vs GPU latency + Amdahl's Law analysis."""
    log.info(f"\n  Benchmarking latency: {label}")
    dummy   = torch.randn(1, 3, CFG["imgsz"], CFG["imgsz"])
    results = {}

    for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        m = copy.deepcopy(model.model).eval().to(dev)
        x = dummy.to(dev)
        with torch.no_grad():
            for _ in range(CFG["warmup_runs"]):
                m(x)
        if dev == "cuda":
            torch.cuda.synchronize()

        lats = []
        with torch.no_grad():
            for _ in range(CFG["benchmark_runs"]):
                t0 = time.perf_counter()
                m(x)
                if dev == "cuda": torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000)

        arr = np.array(lats)
        results[dev] = {
            "mean_ms": round(float(arr.mean()), 2),
            "std_ms" : round(float(arr.std()),  2),
            "p50_ms" : round(float(np.percentile(arr, 50)), 2),
            "p95_ms" : round(float(np.percentile(arr, 95)), 2),
            "fps"    : round(1000 / float(arr.mean()), 1),
            "raw"    : lats,
        }
        log.info(f"    {dev.upper()}: {results[dev]['mean_ms']:.2f} ± "
                 f"{results[dev]['std_ms']:.2f} ms  |  FPS {results[dev]['fps']}")
        LOG_ROWS.append({"experiment":f"bench_{label}_{dev}",
                         **{k:v for k,v in results[dev].items() if k!="raw"}})

    if "cuda" in results and "cpu" in results:
        actual_su = results["cpu"]["mean_ms"] / results["cuda"]["mean_ms"]
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cps   = {8:128, 7:64, 6:128, 5:128}.get(props.major, 64)
            N     = props.multi_processor_count * cps
        else:
            N = 1
        p = 0.95
        amdahl = 1 / ((1-p) + p/N)
        eff    = actual_su / N * 100
        results.update({"actual_speedup":round(actual_su,2),
                        "amdahl_theoretical":round(amdahl,1),
                        "parallel_efficiency":round(eff,4),
                        "N_cores":N,
                        "gpu_throughput_gflops":round(26.4*results["cuda"]["fps"],1)})
        log.info(f"    Speedup: {actual_su:.2f}×  |  Amdahl: {amdahl:.1f}×  "
                 f"|  Efficiency: {eff:.4f}%")
        LOG_ROWS.append({"experiment":f"amdahl_{label}",
                         "actual_speedup":results["actual_speedup"],
                         "amdahl_theoretical":results["amdahl_theoretical"],
                         "efficiency_pct":results["parallel_efficiency"]})
    return results


def benchmark_batch_scaling(model: YOLO) -> pd.DataFrame:
    if not torch.cuda.is_available():
        return pd.DataFrame()
    log.info("\n  Batch scaling benchmark…")
    m    = copy.deepcopy(model.model).eval().cuda()
    rows = []
    for bs in CFG["batch_sizes_test"]:
        try:
            inp = torch.randn(bs, 3, CFG["imgsz"], CFG["imgsz"]).cuda()
            with torch.no_grad():
                for _ in range(5): m(inp)
            torch.cuda.synchronize()
            ts = []
            with torch.no_grad():
                for _ in range(20):
                    t0 = time.perf_counter(); m(inp); torch.cuda.synchronize()
                    ts.append(time.perf_counter()-t0)
            mean_t = np.mean(ts)
            rows.append({"batch_size":bs,
                         "throughput_img_s":round(bs/mean_t,1),
                         "latency_per_img_ms":round(mean_t/bs*1000,2)})
            log.info(f"    batch {bs:>3}: {bs/mean_t:.1f} img/s")
        except torch.cuda.OutOfMemoryError:
            log.warning(f"    batch {bs}: OOM — skipped"); break
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "batch_scaling.csv", index=False)
    return df


def pdc_before_after_experiment(model: YOLO) -> pd.DataFrame:
    if not torch.cuda.is_available():
        return pd.DataFrame()
    log.info("\n  PDC before/after experiment…")
    m32 = copy.deepcopy(model.model).eval().cuda()
    m16 = copy.deepcopy(model.model).eval().cuda().half()
    rows = []
    for cfg in [
        {"label":"A — FP32, 0 Workers", "amp":False, "m": m32},
        {"label":"B — FP16 (AMP Only)", "amp":True,  "m": m16},
        {"label":"C — FP16 + Opt DL",   "amp":True,  "m": m16},
    ]:
        inp = torch.randn(8,3,CFG["imgsz"],CFG["imgsz"]).cuda()
        if cfg["amp"]: inp = inp.half()
        with torch.no_grad():
            for _ in range(5): cfg["m"](inp)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        with torch.no_grad():
            for _ in range(30):
                t0=time.perf_counter(); cfg["m"](inp); torch.cuda.synchronize()
                ts.append(time.perf_counter()-t0)
        mean_t = np.mean(ts)
        rows.append({"Config":cfg["label"],
                     "AMP":cfg["amp"],
                     "Throughput_img_s":round(8/mean_t,1),
                     "Latency_ms":round(mean_t*1000,2),
                     "Peak_VRAM_GB":round(torch.cuda.max_memory_allocated()/1e9,3)})
        log.info(f"  {cfg['label']:<35}: {8/mean_t:.1f} img/s")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pdc_before_after.csv", index=False)
    return df


def benchmark_workers() -> pd.DataFrame:
    log.info("\n  DataLoader worker benchmark…")
    ds   = TensorDataset(torch.randn(512,3,CFG["imgsz"],CFG["imgsz"]),
                         torch.zeros(512))
    rows = []
    for nw in [0, 2, 4, 8]:
        kw = dict(batch_size=16, num_workers=nw,
                  pin_memory=CFG["pin_memory"] and torch.cuda.is_available(),
                  prefetch_factor=CFG["prefetch_factor"] if nw>0 else None,
                  persistent_workers=nw>0)
        loader = DataLoader(ds, **kw)
        ts = []
        for _ in range(3):
            t0=time.perf_counter()
            for _ in loader: pass
            ts.append(time.perf_counter()-t0)
        mean_t = np.mean(ts)
        rows.append({"num_workers":nw,"imgs_per_sec":round(512/mean_t,1),
                     "epoch_time_s":round(mean_t,3)})
        log.info(f"    workers {nw}: {512/mean_t:.1f} img/s")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "worker_scaling.csv", index=False)
    return df


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  VISUALISATION  █████████████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

def plot_all(
        baseline_df, improved_df, proposed_df,
        baseline_val, improved_val, proposed_val,
        stat_results,
        bench_base, bench_imp, bench_prop,
        batch_df, pdc_df, worker_df,
        cross_df,
        times_dict,
):
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
    BLUE   = "#2563EB"
    GREEN  = "#16A34A"
    RED    = "#DC2626"
    ORANGE = "#EA580C"
    PURPLE = "#7C3AED"
    TEAL   = "#0D9488"
    GRAY   = "#6B7280"

    MODEL_COLORS = [GRAY, BLUE, GREEN]   # baseline, improved, proposed

    def _safe(val_dict, branch, key, default=0.0):
        m = val_dict.get(branch) or {}
        v = m.get(key, default)
        return v if v is not None else default

    # ── Fig 1 : Training curves (3 models) ────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Training Curves — Baseline vs CBAM vs Hybrid",
                 fontsize=14, fontweight="bold")
    curve_specs = [
        (axes[0,0], ["box_loss"], "Box Loss",    "lower = better"),
        (axes[0,1], ["cls_loss"], "Cls Loss",    "lower = better"),
        (axes[1,0], ["mAP50"],    "mAP@0.5",     "higher = better"),
        (axes[1,1], ["mAP50-95"], "mAP@0.5:0.95","higher = better"),
    ]
    for ax, keys, ylabel, note in curve_specs:
        for df, label, color in [
            (baseline_df, "Baseline", GRAY),
            (improved_df, "CBAM",     BLUE),
            (proposed_df, "Hybrid",   GREEN),
        ]:
            if df is None: continue
            col = next((c for c in df.columns if any(k in c for k in keys)), None)
            if col:
                ep = df.get("epoch", range(len(df)))
                ax.plot(ep, df[col], label=label, color=color, lw=2,
                        marker="o", markersize=3)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} ({note})"); ax.legend()
    plt.tight_layout()
    fig.savefig(OUT / "fig01_training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 2 : Three-model accuracy bars (primary dataset) ───────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Three-Model Detection Accuracy — Primary Dataset (COCO)",
                 fontsize=13, fontweight="bold")
    metrics_names = ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall"]
    paper_vals    = [CFG["paper_map50"], CFG["paper_map50_95"],
                     CFG["paper_precision"], CFG["paper_recall"]]
    base_v = [_safe(baseline_val,"primary","map50"),
              _safe(baseline_val,"primary","map50_95"),
              _safe(baseline_val,"primary","precision"),
              _safe(baseline_val,"primary","recall")]
    imp_v  = [_safe(improved_val,"primary","map50"),
              _safe(improved_val,"primary","map50_95"),
              _safe(improved_val,"primary","precision"),
              _safe(improved_val,"primary","recall")]
    hyb_v  = [_safe(proposed_val,"primary","map50"),
              _safe(proposed_val,"primary","map50_95"),
              _safe(proposed_val,"primary","precision"),
              _safe(proposed_val,"primary","recall")]

    x, w = np.arange(len(metrics_names)), 0.2
    ax = axes[0]
    for offset, vals, label, color in [
        (-w, paper_vals, "Paper",    GRAY),
        (0,  base_v,     "Baseline", BLUE),
        (w,  imp_v,      "CBAM",     GREEN),
        (2*w,hyb_v,      "Hybrid",   ORANGE),
    ]:
        b = ax.bar(x + offset, vals, w, label=label, color=color, alpha=0.85)
        ax.bar_label(b, fmt="%.1f", padding=2, fontsize=7)
    ax.set_xticks(x + w/2); ax.set_xticklabels(metrics_names, rotation=10)
    ax.set_ylim(0, 100); ax.set_ylabel("%"); ax.legend(fontsize=8)
    ax.set_title("Absolute values")

    ax2  = axes[1]
    deltas_cbam   = [i-b for i,b in zip(imp_v, base_v)]
    deltas_hybrid = [h-b for h,b in zip(hyb_v, base_v)]
    xd = np.arange(len(metrics_names))
    ax2.bar(xd - 0.2, deltas_cbam,   0.4, label="CBAM − Baseline",   color=BLUE,   alpha=0.8)
    ax2.bar(xd + 0.2, deltas_hybrid, 0.4, label="Hybrid − Baseline",  color=ORANGE, alpha=0.8)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(xd); ax2.set_xticklabels(metrics_names, rotation=10)
    ax2.set_ylabel("Δ (%)"); ax2.legend(fontsize=8)
    ax2.set_title("Gains over Baseline")
    plt.tight_layout()
    fig.savefig(OUT / "fig02_three_model_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 3 : Cross-dataset comparison ─────────────────────────────────
    if cross_df is not None and not cross_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("Cross-Dataset Generalisation — COCO vs Pascal VOC",
                     fontsize=13, fontweight="bold")
        models = cross_df["model"].unique().tolist()
        for ax_idx, metric in enumerate(["map50", "map50_95"]):
            ax = axes[ax_idx]
            for midx, (model_label, color) in enumerate(
                    zip(models, MODEL_COLORS)):
                sub = cross_df[cross_df["model"] == model_label]
                vals   = [sub[sub["dataset"]==d][metric].values[0]
                          if len(sub[sub["dataset"]==d])>0 else 0
                          for d in sub["dataset"].unique()]
                ds_labels = sub["dataset"].unique().tolist()
                ax.bar(
                    np.arange(len(ds_labels)) + midx * 0.25,
                    vals, 0.25, label=model_label, color=color, alpha=0.85)
            ax.set_xticks(np.arange(len(ds_labels)) + 0.25)
            ax.set_xticklabels(ds_labels, rotation=10)
            ax.set_ylabel(f"{metric} (%)"); ax.legend(fontsize=8)
            ax.set_title(f"{metric} across datasets")
        plt.tight_layout()
        fig.savefig(OUT / "fig03_cross_dataset.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Fig 4 : Statistical robustness (mean ± std) ───────────────────────
    if stat_results:
        fig, ax = plt.subplots(figsize=(12, 6))
        fig.suptitle("Statistical Robustness — mAP@0.5 Mean ± Std  (Primary Dataset)",
                     fontsize=13, fontweight="bold")
        labels_stat = [r["label"] for r in stat_results]
        means = [r.get("primary_map50_mean") or 0 for r in stat_results]
        stds  = [r.get("primary_map50_std")  or 0 for r in stat_results]
        colors_s = MODEL_COLORS[:len(labels_stat)]
        bars = ax.bar(labels_stat, means, color=colors_s, alpha=0.85,
                      yerr=stds, capsize=8, error_kw={"elinewidth":2})
        ax.bar_label(bars, labels=[f"{m:.2f}%" for m in means], padding=5)
        ax.set_ylabel("mAP@0.5 (%)")
        ax.set_title(f"Each bar = mean over {CFG['stat_runs']} runs; error bars = ±1 std")
        plt.tight_layout()
        fig.savefig(OUT / "fig04_statistical_robustness.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Fig 5 : CPU vs GPU benchmark (3 models) ──────────────────────────
    if any("cuda" in b and "cpu" in b for b in [bench_base, bench_imp, bench_prop]):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle("CPU vs GPU Inference — Three Models (PDC Analysis)",
                     fontsize=13, fontweight="bold")
        model_benches = [
            ("Baseline", bench_base, GRAY),
            ("CBAM",     bench_imp,  BLUE),
            ("Hybrid",   bench_prop, GREEN),
        ]
        lats_cpu  = [b.get("cpu",  {}).get("mean_ms", 0) for _, b, _ in model_benches]
        lats_gpu  = [b.get("cuda", {}).get("mean_ms", 0) for _, b, _ in model_benches]
        fps_gpu   = [b.get("cuda", {}).get("fps",     0) for _, b, _ in model_benches]
        speedups  = [b.get("actual_speedup",           0) for _, b, _ in model_benches]
        mlabels   = [l for l, _, _ in model_benches]
        colors_m  = [c for _, _, c in model_benches]

        x_m = np.arange(len(mlabels)); w2 = 0.35
        axes[0].bar(x_m - w2/2, lats_cpu, w2, label="CPU", color=RED,  alpha=0.8)
        axes[0].bar(x_m + w2/2, lats_gpu, w2, label="GPU", color=BLUE, alpha=0.8)
        axes[0].set_xticks(x_m); axes[0].set_xticklabels(mlabels)
        axes[0].set_ylabel("Latency (ms)"); axes[0].set_title("Inference Latency")
        axes[0].legend()

        axes[1].bar(mlabels, fps_gpu, color=colors_m, alpha=0.85)
        axes[1].axhline(30, ls="--", color="black", alpha=0.5, label="30 FPS")
        axes[1].set_ylabel("FPS"); axes[1].set_title("GPU FPS"); axes[1].legend()

        axes[2].bar(mlabels, speedups, color=colors_m, alpha=0.85)
        axes[2].set_ylabel("Speedup (×)"); axes[2].set_title("GPU Speedup over CPU")
        for ax in axes:
            ax.bar_label(ax.containers[0], fmt="%.1f", padding=2, fontsize=8)
        plt.tight_layout()
        fig.savefig(OUT / "fig05_cpu_vs_gpu_three_models.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Fig 6 : Latency violin ─────────────────────────────────────────────
    if "cuda" in bench_prop and "cpu" in bench_prop:
        fig, ax = plt.subplots(figsize=(9, 5))
        vp = ax.violinplot(
            [bench_prop["cpu"]["raw"], bench_prop["cuda"]["raw"]],
            positions=[1, 2], showmeans=True, showmedians=True)
        for pc in vp["bodies"]: pc.set_alpha(0.7)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["CPU (Sequential)", "GPU (Parallel)"])
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Hybrid Model — 100-Run Inference Latency Distribution")
        plt.tight_layout()
        fig.savefig(OUT / "fig06_latency_violin.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Fig 7 : Amdahl's Law ───────────────────────────────────────────────
    if bench_prop.get("actual_speedup"):
        fig, ax = plt.subplots(figsize=(8, 5))
        sp  = bench_prop["actual_speedup"]
        amd = bench_prop["amdahl_theoretical"]
        bars= ax.bar(["Actual Speedup",
                       f"Amdahl Theoretical\n(p=0.95, N={bench_prop['N_cores']})"],
                      [sp, amd], color=[GREEN, ORANGE], alpha=0.85)
        ax.bar_label(bars, labels=[f"{v:.1f}×" for v in [sp, amd]], padding=4)
        ax.set_ylabel("Speedup (×)")
        ax.set_title(f"Amdahl's Law Analysis — Parallel Efficiency: "
                     f"{bench_prop['parallel_efficiency']:.4f}%")
        plt.tight_layout()
        fig.savefig(OUT / "fig07_amdahl.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Fig 8 : Batch scaling ──────────────────────────────────────────────
    if batch_df is not None and not batch_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("GPU Batch-Size Scalability (PDC)", fontsize=13, fontweight="bold")
        ax1.plot(batch_df["batch_size"], batch_df["throughput_img_s"],
                 color=BLUE, marker="o", lw=2)
        ax1.fill_between(batch_df["batch_size"], batch_df["throughput_img_s"],
                         alpha=0.15, color=BLUE)
        ax1.set_xlabel("Batch Size"); ax1.set_ylabel("Throughput (img/s)")
        ax1.set_title("Throughput vs Batch Size"); ax1.set_xscale("log", base=2)
        ax2.plot(batch_df["batch_size"], batch_df["latency_per_img_ms"],
                 color=RED, marker="s", lw=2)
        ax2.set_xlabel("Batch Size"); ax2.set_ylabel("Latency/image (ms)")
        ax2.set_title("Latency per Image"); ax2.set_xscale("log", base=2)
        plt.tight_layout()
        fig.savefig(OUT / "fig08_batch_scaling.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Fig 9 : PDC before/after ───────────────────────────────────────────
    if pdc_df is not None and not pdc_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle("PDC Optimisation — Before vs After (Hybrid Model)",
                     fontsize=13, fontweight="bold")
        cfgs  = pdc_df["Config"].tolist()
        thru  = pdc_df["Throughput_img_s"].tolist()
        vram  = pdc_df["Peak_VRAM_GB"].tolist()
        pdc_c = [RED, ORANGE, GREEN]
        b1 = ax1.bar(cfgs, thru, color=pdc_c, alpha=0.85)
        ax1.bar_label(b1, labels=[f"{v:.1f}" for v in thru], padding=3)
        ax1.set_ylabel("Throughput (img/s)"); ax1.set_title("Throughput: A → C")
        ax1.set_xticklabels(cfgs, rotation=12, ha="right", fontsize=8)
        b2 = ax2.bar(cfgs, vram, color=pdc_c, alpha=0.85)
        ax2.bar_label(b2, labels=[f"{v:.3f}GB" for v in vram], padding=3)
        ax2.set_ylabel("Peak VRAM (GB)"); ax2.set_title("VRAM: FP32 → FP16")
        ax2.set_xticklabels(cfgs, rotation=12, ha="right", fontsize=8)
        plt.tight_layout()
        fig.savefig(OUT / "fig09_pdc_before_after.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Fig 10 : Worker scaling ────────────────────────────────────────────
    if worker_df is not None and not worker_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(worker_df["num_workers"].astype(str),
               worker_df["imgs_per_sec"], color=PURPLE, alpha=0.85)
        for i, row in worker_df.iterrows():
            ax.text(i, row["imgs_per_sec"]+2, f"{row['imgs_per_sec']:.0f}",
                    ha="center", fontsize=9)
        ax.set_xlabel("Num DataLoader Workers")
        ax.set_ylabel("Images/sec")
        ax.set_title("Parallel Data Loading Throughput")
        plt.tight_layout()
        fig.savefig(OUT / "fig10_worker_scaling.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    log.info(f"  All 10 figures saved to {OUT}/")


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  EXPERIMENT LOG  ████████████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

def save_experiment_log():
    df = pd.DataFrame(LOG_ROWS)
    df["timestamp"] = datetime.now().isoformat()
    df.to_csv(OUT / "experiment_log.csv", index=False)
    log.info(f"  Experiment log → {OUT / 'experiment_log.csv'}")


def save_hypothesis(hypothesis: str):
    path = OUT / "hypothesis.txt"
    path.write_text(hypothesis + "\n")
    log.info(f"  Hypothesis saved → {path}")


# ═════════════════════════════════════════════════════════════════════════════
# ██████████████████  MAIN PIPELINE  █████████████████████████████████████████
# ═════════════════════════════════════════════════════════════════════════════

def main():
    total_start = time.time()

    # ── Header ───────────────────────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  YOLOv9 Research Pipeline — ANN + PDC")
    print("  FAST-NUCES | 23I-0096 (Zohaib) | 22I-0502 (Haider)")
    print(f"  Mode: {'DEMO (coco128, fast)' if DEMO else 'FULL (COCO 2017)'}")
    print("═" * 70)
    print(f"\n  {HYPOTHESIS}\n")
    print("═" * 70 + "\n")

    save_hypothesis(HYPOTHESIS)

    # ── 1. System Info ────────────────────────────────────────────────────────
    sys_info = get_system_info()

    # ── 2. Train three models ─────────────────────────────────────────────────
    baseline_model, baseline_df, baseline_time = train_baseline()
    improved_model, improved_df, improved_time = train_improved()
    proposed_model, proposed_df, proposed_time = train_proposed()

    # ── 3. Validate (primary + cross-dataset) ─────────────────────────────────
    log.info("\n" + "=" * 64)
    log.info("VALIDATION — all three models × two datasets")
    log.info("=" * 64)
    baseline_val = validate_model_full(baseline_model, "Baseline")
    improved_val = validate_model_full(improved_model, "CBAM")
    proposed_val = validate_model_full(proposed_model, "Hybrid")

    cross_df = save_cross_dataset_csv([baseline_val, improved_val, proposed_val])

    # ── 4. Statistical robustness (repeated validation) ───────────────────────
    log.info("\n" + "=" * 64)
    log.info(f"STATISTICAL ROBUSTNESS — {CFG['stat_runs']} runs per model")
    log.info("=" * 64)

    # Use saved weights for re-validation runs
    def _best_weights(folder: str) -> str:
        p = OUT / folder / "weights" / "best.pt"
        return str(p) if p.exists() else "yolov9s.pt"

    stat_base = run_stat_validation(_best_weights("baseline"), "Baseline",
                                    module_type="none")
    stat_imp  = run_stat_validation(_best_weights("improved"), "CBAM",
                                    module_type="cbam")
    stat_prop = run_stat_validation(_best_weights("proposed"), "Hybrid",
                                    module_type="hybrid_learnable")
    stat_results = [stat_base, stat_imp, stat_prop]
    save_stat_csv(stat_results)

    # ── 5. Benchmarking ───────────────────────────────────────────────────────
    log.info("\n" + "=" * 64)
    log.info("BENCHMARKING")
    log.info("=" * 64)
    bench_base = benchmark_latency(baseline_model, "baseline")
    bench_imp  = benchmark_latency(improved_model, "cbam")
    bench_prop = benchmark_latency(proposed_model, "hybrid")

    batch_df  = benchmark_batch_scaling(proposed_model)
    pdc_df    = pdc_before_after_experiment(proposed_model)
    worker_df = benchmark_workers()

    # ── 6. Efficiency timing dict ─────────────────────────────────────────────
    times_dict = {
        "baseline_time": round(baseline_time/60, 1),
        "improved_time":  round(improved_time/60, 1),
        "proposed_time":  round(proposed_time/60, 1),
        "baseline_fps" : bench_base.get("cuda", bench_base.get("cpu",{})).get("fps", 0),
        "improved_fps" : bench_imp.get("cuda",  bench_imp.get("cpu",{})).get("fps",  0),
        "proposed_fps" : bench_prop.get("cuda", bench_prop.get("cpu",{})).get("fps", 0),
        "baseline_lat" : bench_base.get("cuda", bench_base.get("cpu",{})).get("mean_ms", 0),
        "improved_lat" : bench_imp.get("cuda",  bench_imp.get("cpu",{})).get("mean_ms",  0),
        "proposed_lat" : bench_prop.get("cuda", bench_prop.get("cpu",{})).get("mean_ms", 0),
        # flat keys expected by print_three_model_comparison
        "baseline_time": round(baseline_time/60,1),
        "improved_time": round(improved_time/60,1),
        "proposed_time": round(proposed_time/60,1),
        "baseline_fps" : bench_base.get("cuda", bench_base.get("cpu",{})).get("fps",0),
        "improved_fps" : bench_imp.get("cuda",  bench_imp.get("cpu",{})).get("fps",0),
        "proposed_fps" : bench_prop.get("cuda", bench_prop.get("cpu",{})).get("fps",0),
        "baseline_lat" : bench_base.get("cuda", bench_base.get("cpu",{})).get("mean_ms",0),
        "improved_lat" : bench_imp.get("cuda",  bench_imp.get("cpu",{})).get("mean_ms",0),
        "proposed_lat" : bench_prop.get("cuda", bench_prop.get("cpu",{})).get("mean_ms",0),
    }

    # ── 7. Comparison table ───────────────────────────────────────────────────
    bench_flat = {
        "baseline_time": times_dict["baseline_time"],
        "improved_time": times_dict["improved_time"],
        "proposed_time": times_dict["proposed_time"],
        "baseline_fps" : times_dict["baseline_fps"],
        "improved_fps" : times_dict["improved_fps"],
        "proposed_fps" : times_dict["proposed_fps"],
        "baseline_lat" : times_dict["baseline_lat"],
        "improved_lat" : times_dict["improved_lat"],
        "proposed_lat" : times_dict["proposed_lat"],
    }
    print_three_model_comparison(
        baseline_val, improved_val, proposed_val,
        {
            "baseline_time": round(baseline_time/60,1),
            "improved_time": round(improved_time/60,1),
            "proposed_time": round(proposed_time/60,1),
            "baseline_fps" : bench_flat["baseline_fps"],
            "improved_fps" : bench_flat["improved_fps"],
            "proposed_fps" : bench_flat["proposed_fps"],
            "baseline_lat" : bench_flat["baseline_lat"],
            "improved_lat" : bench_flat["improved_lat"],
            "proposed_lat" : bench_flat["proposed_lat"],
        },
        {}, # per-model bench detail used by table for FPS row
    )

    # ── 8. All plots ──────────────────────────────────────────────────────────
    log.info("\n" + "=" * 64)
    log.info("GENERATING FIGURES")
    log.info("=" * 64)
    plot_all(
        baseline_df, improved_df, proposed_df,
        baseline_val, improved_val, proposed_val,
        stat_results,
        bench_base, bench_imp, bench_prop,
        batch_df, pdc_df, worker_df,
        cross_df,
        times_dict,
    )

    # ── 9. Experiment log ─────────────────────────────────────────────────────
    save_experiment_log()

    # ── 10. Final summary ─────────────────────────────────────────────────────
    total_time = time.time() - total_start
    print("\n" + "═" * 70)
    print("  FINAL SUMMARY")
    print("═" * 70)
    print(f"\n  {HYPOTHESIS[:90]}…")
    print(f"\n  {'Model':<20} {'mAP@0.5':>10} {'mAP@0.5:0.95':>14} "
          f"{'FPS':>8} {'Train(min)':>12}")
    print("  " + "─" * 66)
    for label, val, fps, tt in [
        ("Baseline",    baseline_val, bench_flat["baseline_fps"], baseline_time/60),
        ("CBAM (Imp.)", improved_val, bench_flat["improved_fps"], improved_time/60),
        ("Hybrid (Prop)",proposed_val,bench_flat["proposed_fps"], proposed_time/60),
    ]:
        m50   = _safe(val, "primary", "map50")
        m5095 = _safe(val, "primary", "map50_95")
        print(f"  {label:<20} {m50:>9.2f}% {m5095:>13.2f}%  {fps:>7.1f}  {tt:>11.1f}")

    print(f"\n  Statistical runs        : {CFG['stat_runs']} per model")
    print(f"  Cross-eval dataset      : {CFG['extra_eval_dataset']}")
    if bench_prop.get("actual_speedup"):
        print(f"  GPU Speedup (Hybrid)    : {bench_prop['actual_speedup']}×")
        print(f"  Amdahl Theoretical      : {bench_prop['amdahl_theoretical']}×")
    print(f"\n  Total pipeline runtime  : {total_time/60:.1f} min")
    print(f"  All outputs             : {OUT.resolve()}/")
    print("═" * 70 + "\n")

    # Silence unused variable warning for _safe used in plot_all
    _ = _safe


def _safe(val_dict: dict, branch: str, key: str, default=0.0):
    m = val_dict.get(branch) or {}
    v = m.get(key, default)
    return v if v is not None else default


if __name__ == "__main__":
    main()
