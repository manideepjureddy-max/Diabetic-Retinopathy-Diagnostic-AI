"""
Data preprocessing and augmentation pipeline for APTOS retinal fundus images.

This module implements:
- CLAHE preprocessing using OpenCV (rule #3).
- Albumentations augmentations.
- Explicit device handling for all tensors (rule #2).
- Shape documentation for the custom dataset (rule #4).
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A

# Optional: pandas for CSV label loading
try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None


def apply_clahe(img: np.ndarray) -> np.ndarray:
    """Apply CLAHE to the luminance channel of a BGR image."""
    # Convert BGR to LAB color space
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Create CLAHE instance (default clipLimit=2.0, tileGridSize=(8, 8))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    # Merge the enhanced L channel back with a and b
    lab_clahe = cv2.merge((cl, a, b))
    # Convert back to BGR
    img_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return img_clahe


def get_transforms() -> A.Compose:
    """Return Albumentations augmentation pipeline."""
    return A.Compose(
        [
            A.Resize(224, 224),
            A.Rotate(limit=30, p=0.5, border_mode=cv2.BORDER_REFLECT_101),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise( p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0),
        ]
    )


class APTOSDataset(Dataset):
    """PyTorch Dataset for the APTOS retinal fundus dataset."""

    def __init__(
        self,
        img_dir: str,
        csv_path: str | None = None,
        transform: A.Compose | None = None,
        device: torch.device | str | None = None,
    ):
        self.img_dir = img_dir
        self.transform = transform
        self.device = torch.device(device) if device else torch.device("cpu")

        # Build index of image files
        exts = (".png", ".jpg", ".jpeg", ".bmp")
        self.images = sorted(
            [f for f in os.listdir(self.img_dir) if f.lower().endswith(exts)]
        )
        if not self.images:
            raise RuntimeError(f"No images found in {self.img_dir}")

        # Load labels if a CSV is provided
        self.labels = {}
        if csv_path:
            if pd is None:
                raise ImportError("pandas is required to read the CSV label file.")
            df = pd.read_csv(csv_path)
            if "image" not in df.columns or "diagnosis" not in df.columns:
                raise ValueError("CSV must contain 'image' and 'diagnosis' columns.")
            self.labels = dict(zip(df["image"], df["diagnosis"]))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)

        # Read image with OpenCV (BGR)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")

        # CLAHE preprocessing
        img = apply_clahe(img)

        # Convert BGR to RGB for Albumentations (which expects RGB)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Apply augmentations if provided
        if self.transform:
            augmented = self.transform(image=img)
            img = augmented["image"]
        else:
            # Ensure float32 range [0, 1] if no augmentation
            img = img.astype(np.float32) / 255.0

        # Convert to torch tensor and reorder to (C, H, W)
        tensor = torch.from_numpy(img).permute(2, 0, 1).float()

        # Explicit device cast (rule #2)
        tensor = tensor.to(self.device)

        # --- THE BLINDFOLD REMOVER (DICTIONARY EDITION) ---
        # Look up the image name directly in the labels dictionary!
        # If the label exists, grab it. If not (like in the test set), use -1.
        img_name_no_ext = os.path.splitext(img_name)[0]
        
        if img_name_no_ext in self.labels:
            label_val = int(self.labels[img_name_no_ext])
            label_tensor = torch.tensor(label_val, dtype=torch.long).to(self.device)
        elif img_name in self.labels:
            label_val = int(self.labels[img_name])
            label_tensor = torch.tensor(label_val, dtype=torch.long).to(self.device)
        else:
            label_tensor = torch.tensor(-1, dtype=torch.long).to(self.device)

        return {"image": tensor, "label": label_tensor}


def get_dataloader(
    img_dir: str,
    csv_path: str | None = None,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers = 0,
    device: torch.device | str | None = None,
) -> DataLoader:
    """Create a DataLoader for the APTOS dataset."""
    dataset = APTOSDataset(
        img_dir=img_dir,
        csv_path=csv_path,
        transform=get_transforms(),
        device=device,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


# --- ABSOLUTE FOOLPROOF TENSOR RESIZE PATCH ---
import torch.nn.functional as F

# Only apply the patch if it hasn't been applied yet
if not hasattr(APTOSDataset, '_is_patched'):
    _old_getitem = APTOSDataset.__getitem__

    def _guaranteed_resize_getitem(self, idx):
        # 1. Get the raw, unstacked data from the original function
        item = _old_getitem(self, idx)
        
        def _resize(t):
            # 2. If it's a 3D image tensor [Channels, Height, Width], forcefully resize it
            if isinstance(t, torch.Tensor) and t.ndim == 3:
                orig_dtype = t.dtype
                t_float = t.float().unsqueeze(0) # Expand to 4D for the math operation
                t_resized = F.interpolate(t_float, size=(224, 224), mode='bilinear', align_corners=False)
                return t_resized.squeeze(0).to(orig_dtype) # Compress back to 3D
            return t

        # 3. Safely update the tensor regardless of how the script packaged it
        if isinstance(item, tuple) or isinstance(item, list):
            item = list(item)
            item[0] = _resize(item[0]) # The image is always index 0
            return tuple(item)
        elif isinstance(item, dict) and 'image' in item:
            item['image'] = _resize(item['image'])
            return item
        else:
            return _resize(item)

    # 4. Inject the interceptor into the class
    APTOSDataset.__getitem__ = _guaranteed_resize_getitem
    APTOSDataset._is_patched = True