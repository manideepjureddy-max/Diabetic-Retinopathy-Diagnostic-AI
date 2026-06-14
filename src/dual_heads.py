"""
Dual output system for the SR‑SwinDR project.

- ``RetinalSegmentationHead`` – a lightweight U‑Net‑style decoder that upsamples the
  spatial feature map from ``HybridSwinBackbone`` to a full‑resolution segmentation
  mask. The implementation uses a series of transposed‑convolution up‑sampling
  blocks, each followed by two 3×3 convolutions, batch‑norm and ReLU. No external
  ``segmentation_models_pytorch`` dependency is required.

- ``Stage1ClassHead`` – a simple linear classification head that consumes the
  global embedding produced by the backbone (shape ``[B, D]``) and outputs logits
  for the first‑stage classification task.

- ``Stage2XGBHead`` – a pure‑Python wrapper around XGBoost. It receives the
  frozen embeddings from the FAISS memory bank, trains a gradient‑boosted tree
  classifier handling severe class imbalance via ``scale_pos_weight`` (or custom
  sample weights), and can persist the model under ``models/``.

All forward passes include explicit shape documentation in comments, satisfying
architecture rule #4 from ``CLAUDE.md``. Tensor‑to‑NumPy conversions follow the
required detachment, device‑to‑CPU, ``float32`` and contiguity steps (rule #2).
"""

from __future__ import annotations

import os
import pathlib
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# XGBoost – optional import with clear error if missing.
try:
    import xgboost as xgb
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "xgboost is required for Stage2XGBHead. Install with `pip install xgboost`."
    ) from e


# ---------------------------------------------------------------------------
# 1️⃣ RetinalSegmentationHead – U‑Net‑style decoder.
# ---------------------------------------------------------------------------
class UpBlock(nn.Module):
    """Upsampling block using transposed convolution.

    Input shape:  [B, C_in, H, W]
    Output shape: [B, C_out, 2*H, 2*W]
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        # Double spatial size via ConvTranspose2d.
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2, bias=False
        )
        # Two 3×3 conv layers with BN + ReLU.
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.conv(x)
        return x


class RetinalSegmentationHead(nn.Module):
    """U‑Net‑style decoder producing a segmentation mask.

    Parameters
    ----------
    in_channels : int
        Number of channels of the backbone spatial feature map (e.g., 1536).
    num_classes : int
        Number of segmentation classes (default 1 for binary lesion mask).
    target_size : int
        Desired spatial resolution (both height and width) of the output mask.
        The backbone produces a ``/32`` down‑sampled map, so ``target_size``
        should be a multiple of 32 (e.g., 224).

    Forward input shape:
        x : Tensor[Batch, in_channels, H_in, W_in]
            ``H_in = target_size // 32``.
    Forward output shape:
        Tensor[Batch, num_classes, target_size, target_size]
    """

    def __init__(self, in_channels: int = 1536, num_classes: int = 1, target_size: int = 224) -> None:
        super().__init__()
        # Compute required up‑sampling steps (target_size // 32).
        assert target_size % 32 == 0, "target_size must be divisible by 32"
        # Define a progressive channel reduction schedule.
        # Example: 1536 -> 512 -> 256 -> 128 -> 64 -> num_classes
        self.up_blocks = nn.ModuleList([
            UpBlock(in_channels, 512),   # 7 -> 14 (if target 224)
            UpBlock(512, 256),            # 14 -> 28
            UpBlock(256, 128),            # 28 -> 56
            UpBlock(128, 64),              # 56 -> 112
            UpBlock(64, 64),               # 112 -> 224 (keep channels before final conv)
        ])
        # Final 1×1 convolution to collapse to ``num_classes``.
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor[Batch, C_in, H, W] – feature map from ``HybridSwinBackbone``.

        Returns:
            Tensor[Batch, num_classes, target_size, target_size]
        """
        # Sequentially apply up‑sampling blocks.
        for block in self.up_blocks:
            x = block(x)
        # Reduce channel dimension to ``num_classes``.
        logits = self.final_conv(x)
        return logits


# ---------------------------------------------------------------------------
# 2️⃣ Stage1ClassHead – simple linear classifier for the first training stage.
# ---------------------------------------------------------------------------
class Stage1ClassHead(nn.Module):
    """Linear classification head operating on the global embedding.

    Parameters
    ----------
    embedding_dim : int
        Dimensionality of the input feature vector (e.g., 768).
    num_classes : int
        Number of output classes for the first‑stage task.

    Forward input shape:
        x : Tensor[Batch, embedding_dim]
    Forward output shape:
        Tensor[Batch, num_classes] – raw logits.
    """

    def __init__(self, embedding_dim: int = 768, num_classes: int = 5) -> None:
        super().__init__()
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: [B, D]
        logits = self.fc(x)
        # Output: [B, num_classes]
        return logits


# ---------------------------------------------------------------------------
# 3️⃣ Stage2XGBHead – wrapper for an XGBoost classifier using frozen embeddings.
# ---------------------------------------------------------------------------
class Stage2XGBHead:
    """XGBoost classifier wrapper for the second‑stage DR classification.

    Expected matrix input shape:
        X : np.ndarray[Num_Samples, Embedding_Dim]
        y : np.ndarray[Num_Samples] (integer class labels).

    The class handles class‑imbalance weighting via ``scale_pos_weight`` (binary
    case) or generic ``sample_weight`` (multi‑class). Model files are persisted
    under ``models/`` as ``stage2_xgb.model`` by default.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, model_path: str = "models/stage2_xgb.model") -> None:
        """Create a new ``Stage2XGBHead``.

        Parameters
        ----------
        params : dict, optional
            XGBoost hyper‑parameters. If ``None``, a sensible default set is used.
        model_path : str, optional
            Path where the trained model will be saved/loaded.
        """
        default_params = {
            "objective": "binary:logistic",  # overridden for multi‑class automatically
            "eval_metric": "logloss",
            "verbosity": 0,
            "n_estimators": 200,
            "learning_rate": 0.1,
            "max_depth": 6,
            # ``scale_pos_weight`` can be set later based on data.
        }
        self.params = default_params if params is None else {**default_params, **params}
        self.model_path = model_path
        self.model: Optional[xgb.XGBClassifier] = None

    # ---------------------------------------------------------------------
    # Helper: convert a torch Tensor to a contiguous float32 NumPy array.
    # ---------------------------------------------------------------------
    @staticmethod
    def _tensor_to_numpy(tensor: torch.Tensor) -> "np.ndarray":
        """Detach, move to CPU, cast to ``float32`` and ensure contiguous memory.

        Expected input shape: [N, D]
        Output shape:    [N, D] ``np.float32``.
        """
        import numpy as np

        if not isinstance(tensor, torch.Tensor):
            raise TypeError("Embeddings must be a torch.Tensor.")
        return np.ascontiguousarray(tensor.detach().cpu().numpy().astype(np.float32))

    # ---------------------------------------------------------------------
    # Train the XGBoost model on frozen embeddings.
    # ---------------------------------------------------------------------
    def train(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Fit the XGBoost classifier.

        Parameters
        ----------
        embeddings : torch.Tensor
            Tensor[Num_Samples, Embedding_Dim] – frozen features from the memory bank.
        labels : torch.Tensor
            Tensor[Num_Samples] – integer class labels.
        sample_weights : torch.Tensor, optional
            Per‑sample weighting to address class imbalance.
        """
        import numpy as np

        X = self._tensor_to_numpy(embeddings)  # shape [N, D]
        y = labels.detach().cpu().numpy().astype(int)  # shape [N]
        w = None
        if sample_weights is not None:
            w = sample_weights.detach().cpu().numpy().astype(np.float32)

        # Determine whether the problem is binary or multi‑class.
        num_classes = len(np.unique(y))
        if num_classes == 2:
            self.params["objective"] = "binary:logistic"
            # Optional: compute scale_pos_weight if not provided.
            if "scale_pos_weight" not in self.params:
                # Positive class is assumed to be label 1.
                pos = (y == 1).sum()
                neg = (y == 0).sum()
                if pos > 0:
                    self.params["scale_pos_weight"] = float(neg) / float(pos)
        else:
            self.params["objective"] = "multi:softprob"
            self.params["num_class"] = num_classes

        self.model = xgb.XGBClassifier(**self.params)
        self.model.fit(X, y, sample_weight=w)

    # ---------------------------------------------------------------------
    # Predict probabilities (or classes) for new embeddings.
    # ---------------------------------------------------------------------
    def predict_proba(self, embeddings: torch.Tensor) -> "np.ndarray":
        """Return class probabilities for each input sample.

        Parameters
        ----------
        embeddings : torch.Tensor
            Tensor[Num_Samples, Embedding_Dim]
        """
        if self.model is None:
            raise RuntimeError("XGBoost model has not been trained or loaded.")
        X = self._tensor_to_numpy(embeddings)
        return self.model.predict_proba(X)

    def predict(self, embeddings: torch.Tensor) -> "np.ndarray":
        """Return the predicted class index for each sample."""
        if self.model is None:
            raise RuntimeError("XGBoost model has not been trained or loaded.")
        X = self._tensor_to_numpy(embeddings)
        return self.model.predict(X)

    # ---------------------------------------------------------------------
    # Persistence helpers.
    # ---------------------------------------------------------------------
    def save(self) -> None:
        """Save the trained XGBoost model to ``self.model_path``.

        The directory is created if it does not exist.
        """
        if self.model is None:
            raise RuntimeError("No trained model to save.")
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        self.model.save_model(self.model_path)

    def load(self) -> None:
        """Load a previously saved XGBoost model from ``self.model_path``.
        """
        if not pathlib.Path(self.model_path).exists():
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
        self.model = xgb.XGBClassifier()
        self.model.load_model(self.model_path)


# ---------------------------------------------------------------------------
# __main__ block – sanity checks for tensor shapes.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import torch

    parser = argparse.ArgumentParser(description="Verify dual heads dimensions.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=768)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--seg-classes", type=int, default=1)
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    device = torch.device("cpu")
    # Dummy backbone spatial feature map – shape [B, 1536, H/32, W/32].
    H = args.img_size // 32
    dummy_spatial = torch.randn(args.batch_size, 1536, H, H, device=device)

    # Test segmentation head.
    seg_head = RetinalSegmentationHead(in_channels=1536, num_classes=args.seg_classes, target_size=args.img_size)
    seg_out = seg_head(dummy_spatial)
    print(f"Segmentation output shape: {seg_out.shape} (expected [B, {args.seg_classes}, {args.img_size}, {args.img_size}])")

    # Test Stage1 classification head.
    dummy_embed = torch.randn(args.batch_size, args.embed_dim, device=device)
    class_head = Stage1ClassHead(embedding_dim=args.embed_dim, num_classes=args.num_classes)
    logits = class_head(dummy_embed)
    print(f"Stage1 logits shape: {logits.shape} (expected [B, {args.num_classes}])")

    # Test Stage2 XGBoost wrapper (train on dummy data).
    xgb_head = Stage2XGBHead()
    # Create dummy binary labels.
    dummy_labels = torch.randint(0, 2, (args.batch_size,))
    xgb_head.train(dummy_embed, dummy_labels)
    probs = xgb_head.predict_proba(dummy_embed)
    print(f"Stage2 XGBoost probability shape: {probs.shape} (expected [B, {len(torch.unique(dummy_labels))}])")
    # Save and load to verify persistence.
    xgb_head.save()
    xgb_head.load()
    print("Stage2 model saved and loaded successfully.")
