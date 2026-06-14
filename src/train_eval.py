import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import argparse
from torch.utils.data import DataLoader
from tqdm import tqdm

print("🚨 STARTING IMPORTS...")
from src.data_preprocessing import get_dataloader
from src.hybrid_backbone import HybridSwinBackbone
from src.dual_heads import RetinalSegmentationHead, Stage1ClassHead
print("🎉 ALL IMPORTS SUCCESSFUL! ESCAPED THE GHOST!")

# --- 🎯 UPGRADED FOCAL LOSS (Supports Soft MixUp Labels) ---
class FocalLoss(nn.Module):
    """
    Focal Loss mathematically forces the model to pay attention to hard-to-classify examples.
    Upgraded to handle both 1D integer targets and 2D blended probability targets from MixUp.
    """
    def __init__(self, gamma=2.0, ignore_index=-1):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        if targets.ndim == 1:
            # Standard integer labels
            ce_loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=self.ignore_index)
            valid_mask = (targets != self.ignore_index)
        else:
            # Soft probability labels from MixUp/CutMix
            ce_loss = F.cross_entropy(inputs, targets, reduction='none')
            valid_mask = torch.ones(targets.size(0), dtype=torch.bool, device=inputs.device)

        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if valid_mask.sum() > 0:
            return focal_loss[valid_mask].mean()
        else:
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)

# --- 🧬 CUSTOM DUAL-HEAD DATA SYNTHESIZER ---
def apply_mixup_cutmix(images, labels, masks=None, alpha=0.8):
    """
    Applies MixUp or CutMix synchronously to the Image, the Label, and the Segmentation Mask
    to ensure the dual-head architecture remains perfectly aligned.
    """
    batch_size = images.size(0)
    index = torch.randperm(batch_size).to(images.device)
    
    # 50% chance for MixUp, 50% chance for CutMix
    use_cutmix = torch.rand(1).item() > 0.5
    
    # Convert labels to one-hot probabilities
    labels_onehot = F.one_hot(labels, num_classes=5).float()

    if use_cutmix:
        lam = np.random.beta(alpha, alpha)
        cx = np.random.randint(images.size(3))
        cy = np.random.randint(images.size(2))
        w = images.size(3) * np.sqrt(1 - lam)
        h = images.size(2) * np.sqrt(1 - lam)
        
        x1 = int(np.round(max(cx - w / 2, 0)))
        x2 = int(np.round(min(cx + w / 2, images.size(3))))
        y1 = int(np.round(max(cy - h / 2, 0)))
        y2 = int(np.round(min(cy + h / 2, images.size(2))))
        
        # Splice the image and the mask
        images[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
        if masks is not None:
            masks[:, :, y1:y2, x1:x2] = masks[index, :, y1:y2, x1:x2]
        
        # Calculate exact pixel ratio for the label math
        lam = 1 - ((x2 - x1) * (y2 - y1) / (images.size(3) * images.size(2)))
        mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[index, :]
        
    else:
        lam = np.random.beta(alpha, alpha)
        # Crossfade the image and the mask
        images = lam * images + (1 - lam) * images[index, :]
        if masks is not None:
            masks = lam * masks + (1 - lam) * masks[index, :]
            
        mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[index, :]
        
    return images, mixed_labels, masks

# --- 🚀 PROGRESSIVE RESIZING ENGINE ---
# --- 🚀 PROGRESSIVE RESIZING ---
def update_resolution(dataloader, size):
    print(f"\n🔄 PROGRESSIVE RESIZING: Scaling data pipeline to {size}x{size}...")
    new_transform = A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        # <-- I deleted ToTensorV2() from right here!
    ])
    
    # Safely inject the new HD transforms into the active dataset
    dataset = dataloader.dataset
    if hasattr(dataset, 'dataset'): 
        dataset.dataset.transform = new_transform
    else:
        dataset.transform = new_transform

# --- 🏁 CORE TRAINING LOOP ---
def train_stage1_joint(train_loader, val_loader, device, cfg):
    print("🚀 Initializing model architectures...")
    backbone = HybridSwinBackbone().to(device)
    seg_head = RetinalSegmentationHead(in_channels=1536).to(device)
    cls_head = Stage1ClassHead(embedding_dim=768, num_classes=5).to(device)

    from src.sam import SAM

    # Replace your current optimizer setup with this:
    base_optimizer = torch.optim.Adam
    optimizer = SAM(list(backbone.parameters()) + 
                list(seg_head.parameters()) + 
                list(cls_head.parameters()), 
                base_optimizer, lr=cfg.get('lr', 1e-5), rho=0.05)
                           
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-7)

    bce_loss = nn.BCEWithLogitsLoss()
    ce_loss = FocalLoss(gamma=2.0, ignore_index=-1)
    
    save_dir = 'models'
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, 'latest_checkpoint.pth')

    start_epoch = 0
    start_batch = 0

    if os.path.exists(checkpoint_path):
        print(f"🔄 Timeout detected! Waking up from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        backbone.load_state_dict(checkpoint['backbone'])
        seg_head.load_state_dict(checkpoint['seg_head'])
        cls_head.load_state_dict(checkpoint['cls_head'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch']
        start_batch = checkpoint['batch_idx'] + 1
        print(f"✅ Brain fully restored. Resuming at Epoch {start_epoch}, Batch {start_batch}...")

    print("🏁 Starting the Ultra-Marathon with Advanced Data Engineering...")
    for epoch in range(start_epoch, 50):
        
        # ==========================================
        # 📈 PHASE 1 OPTIMIZATION: PROGRESSIVE RESIZING
        # ==========================================
        if epoch == 0 or (epoch == start_epoch and epoch < 20):
            update_resolution(train_loader, 128)  # Speed Phase
        elif epoch == 20:
            update_resolution(train_loader, 224)  # Refinement Phase
        elif epoch == 40:
            update_resolution(train_loader, 384)  # HD Microaneurysm Phase
            
        backbone.train()
        seg_head.train()
        cls_head.train()
        
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/49")
        
        for batch_idx, batch in enumerate(pbar):
            if epoch == start_epoch and batch_idx < start_batch:
                continue

            images = batch['image'].to(device)
            if torch.isnan(images).any():
                continue
                
            masks = batch['mask'].to(device).float() if 'mask' in batch else None
            labels = batch['label'].to(device) if 'label' in batch else None

            # ==========================================
            # 🧬 PHASE 1 OPTIMIZATION: MIXUP / CUTMIX
            # ==========================================
            if labels is not None and images.size(0) > 1:
                # Isolate valid labels before mixing
                valid_idx = (labels != -1)
                if valid_idx.sum() > 1:
                    images = images[valid_idx]
                    labels = labels[valid_idx]
                    if masks is not None:
                        masks = masks[valid_idx]
                        
                    # Splice the math!
                    images, labels, masks = apply_mixup_cutmix(images, labels, masks, alpha=0.8)

            optimizer.zero_grad()
            
            features = backbone(images)
            seg_features = features[0] if isinstance(features, tuple) else features
            cls_features = features[1] if isinstance(features, tuple) else features
            
            loss = 0.0
            skip_batch = False
            
            if masks is not None:
                masks = torch.clamp(masks, 0.0, 1.0) 
                pred_masks = seg_head(seg_features)
                m_loss = bce_loss(pred_masks, masks)
                if torch.isnan(m_loss):
                    skip_batch = True
                else:
                    loss += m_loss
                    
            if labels is not None:
                pred_labels = cls_head(cls_features)
                c_loss = ce_loss(pred_labels, labels)
                if type(c_loss) != float and torch.isnan(c_loss):
                    skip_batch = True
                else:
                    loss += c_loss
                    
            if skip_batch or type(loss) == float or torch.isnan(loss):
                optimizer.zero_grad() 
                continue 
                
            loss.backward(retain_graph=True)
            
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(seg_head.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(cls_head.parameters(), max_norm=1.0)
            
            # --- REPLACE YOUR CURRENT optimizer.step() WITH THIS ---
            loss.backward(retain_graph=True)
            optimizer.first_step(zero_grad=True)
            
            # The Second Forward Pass (calculating the flatness of the valley)
            features_2 = backbone(images.clone())
            seg_features_2 = features_2[0] if isinstance(features_2, tuple) else features_2
            cls_features_2 = features_2[1] if isinstance(features_2, tuple) else features_2
            
            loss_2 = 0.0
            if masks is not None:
                pred_masks_2 = seg_head(seg_features_2)
                loss_2 += bce_loss(pred_masks_2, masks)
            if labels is not None:
                pred_labels_2 = cls_head(cls_features_2)
                loss_2 += ce_loss(pred_labels_2, labels)
                
            loss_2.backward()
            optimizer.second_step(zero_grad=True)
            # --------------------------------------------------------
            
            if batch_idx % 200 == 0 and batch_idx > 0:
                torch.save({
                    'epoch': epoch,
                    'batch_idx': batch_idx,
                    'backbone': backbone.state_dict(),
                    'seg_head': seg_head.state_dict(),
                    'cls_head': cls_head.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict()
                }, checkpoint_path)
                
        start_batch = 0
            
        print(f"\n💾 Epoch {epoch} complete. Securing milestone checkpoints...")
        torch.save(backbone.state_dict(), os.path.join(save_dir, 'hybrid_backbone_best.pth'))
        torch.save(seg_head.state_dict(), os.path.join(save_dir, 'segmentation_head_best.pth'))
        torch.save(cls_head.state_dict(), os.path.join(save_dir, 'classification_head_best.pth'))
        
        torch.save({
            'epoch': epoch + 1,
            'batch_idx': -1,
            'backbone': backbone.state_dict(),
            'seg_head': seg_head.state_dict(),
            'cls_head': cls_head.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict()
        }, checkpoint_path)
        print("✅ Milestone successfully backed up to Drive!")
        
        scheduler.step()

# --- THE IGNITION SWITCH ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img-dir', type=str, required=True)
    parser.add_argument('--csv-path', type=str, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Using device: {device}")

    print("📦 Loading dataset...")
    dataset_output = get_dataloader(args.img_dir, args.csv_path, batch_size=args.batch_size)

    if isinstance(dataset_output, (tuple, list)):
        train_loader = dataset_output[0]
        val_loader = dataset_output[1] if len(dataset_output) > 1 else dataset_output[0]
    else:
        train_loader = dataset_output
        val_loader = dataset_output

    cfg = {'lr': 1e-5}
    train_stage1_joint(train_loader, val_loader, device, cfg)