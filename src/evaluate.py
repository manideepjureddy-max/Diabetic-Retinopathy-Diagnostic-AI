import os
import torch
import argparse
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from data_preprocessing import get_dataloader
from hybrid_backbone import HybridSwinBackbone
from dual_heads import RetinalSegmentationHead, Stage1ClassHead

def calculate_dice(pred_logits, true_masks, smooth=1e-6):
    """Calculates the Dice Score for segmentation accuracy."""
    pred_masks = (torch.sigmoid(pred_logits) > 0.5).float()
    
    # Flatten tensors
    pred_flat = pred_masks.view(pred_masks.size(0), -1)
    true_flat = true_masks.view(true_masks.size(0), -1)
    
    intersection = (pred_flat * true_flat).sum(1)
    union = pred_flat.sum(1) + true_flat.sum(1)
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.mean().item()

def run_evaluation(test_loader, device):
    print("\n🚀 Waking up the trained architectures...")
    backbone = HybridSwinBackbone().to(device)
    seg_head = RetinalSegmentationHead(in_channels=1536).to(device)
    cls_head = Stage1ClassHead(embedding_dim=768).to(device)

    # 1. Load the Best Weights
    save_dir = 'models'
    print("🧠 Loading the trained brain weights...")
    backbone.load_state_dict(torch.load(os.path.join(save_dir, 'hybrid_backbone_best.pth'), map_location=device, weights_only=True))
    seg_head.load_state_dict(torch.load(os.path.join(save_dir, 'segmentation_head_best.pth'), map_location=device, weights_only=True))
    cls_head.load_state_dict(torch.load(os.path.join(save_dir, 'classification_head_best.pth'), map_location=device, weights_only=True))

    # 2. Lock the weights (Evaluation Mode)
    backbone.eval()
    seg_head.eval()
    cls_head.eval()

    all_true_labels = []
    all_pred_labels = []
    total_dice = 0.0
    total_seg_samples = 0

    print("📊 Beginning the Bulk Grading Process...")
    
    # 3. The No-Gradient Zone (Saves massive GPU memory)
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Grading Images")
        
        for batch in pbar:
            images = batch['image'].to(device)
            
            # Skip corrupted images
            if torch.isnan(images).any():
                continue

            masks = batch['mask'].to(device).float() if 'mask' in batch else None
            labels = batch['label'].to(device) if 'label' in batch else None
            
            # Run the forward pass
            features = backbone(images)
            seg_features = features[0] if isinstance(features, tuple) else features
            cls_features = features[1] if isinstance(features, tuple) else features

            # --- Grade Segmentation ---
            if masks is not None:
                # Same safety clamp as training
                if masks.max() > 1.0:
                    masks = masks / 255.0
                masks = torch.clamp(masks, 0.0, 1.0)
                
                pred_masks = seg_head(seg_features)
                dice_score = calculate_dice(pred_masks, masks)
                total_dice += dice_score * images.size(0)
                total_seg_samples += images.size(0)

            # --- Grade Classification ---
            if labels is not None:
                labels = labels.long()
                # Filter out the empty/ignored -1 labels just like training
                valid_mask = labels != -1
                
                if valid_mask.any():
                    valid_labels = labels[valid_mask].cpu().numpy()
                    pred_logits = cls_head(cls_features)
                    
                    # Convert raw numbers to class predictions
                    pred_classes = torch.argmax(pred_logits, dim=1)
                    valid_preds = pred_classes[valid_mask].cpu().numpy()
                    
                    all_true_labels.extend(valid_labels)
                    all_pred_labels.extend(valid_preds)

    # 4. Calculate Final Report Card
    print("\n" + "="*50)
    print("🏆 FINAL MODEL REPORT CARD")
    print("="*50)
    
    if total_seg_samples > 0:
        avg_dice = total_dice / total_seg_samples
        print(f"🎯 Segmentation Dice Score: {avg_dice:.4f} (1.0 is a perfect mask)")
    else:
        print("🎯 Segmentation: No masks found in test set.")

    if len(all_true_labels) > 0:
        acc = accuracy_score(all_true_labels, all_pred_labels)
        prec = precision_score(all_true_labels, all_pred_labels, average='macro', zero_division=0)
        rec = recall_score(all_true_labels, all_pred_labels, average='macro', zero_division=0)
        f1 = f1_score(all_true_labels, all_pred_labels, average='macro', zero_division=0)
        
        print(f"✅ Classification Accuracy:  {acc * 100:.2f}%")
        print(f"🔍 Precision (False Positive immunity): {prec * 100:.2f}%")
        print(f"📡 Recall (False Negative immunity):    {rec * 100:.2f}%")
        print(f"⚖️  F1-Score (Overall Balance):         {f1 * 100:.2f}%")
    else:
        print("✅ Classification: No valid labels found in test set.")
    print("="*50 + "\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img-dir', type=str, required=True)
    parser.add_argument('--csv-path', type=str, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load the specific TEST data
    dataset_output = get_dataloader(args.img_dir, args.csv_path, batch_size=args.batch_size)
    
    # If your dataloader returns (train, val), grab the val/test loader
    # Safely unpack the dataloader whether it's a tuple, list, or single object
    if isinstance(dataset_output, (tuple, list)):
        test_loader = dataset_output[1] if len(dataset_output) > 1 else dataset_output[0]
    else:
        test_loader = dataset_output

    run_evaluation(test_loader, device)