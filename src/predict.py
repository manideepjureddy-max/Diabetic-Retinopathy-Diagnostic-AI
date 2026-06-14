
import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import os
import random
import pandas as pd
import numpy as np

from src.hybrid_backbone import HybridSwinBackbone
from src.dual_heads import RetinalSegmentationHead

def run_diagnostic_inference(csv_path, img_dir, num_samples=2):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    backbone = HybridSwinBackbone().to(device)
    seg_head = RetinalSegmentationHead(in_channels=1536).to(device)
    
    backbone.load_state_dict(torch.load("models/hybrid_backbone_best.pth", map_location=device, weights_only=True))
    seg_head.load_state_dict(torch.load("models/segmentation_head_best.pth", map_location=device, weights_only=True))
    
    backbone.eval()
    seg_head.eval()
    
    df = pd.read_csv(csv_path)
    img_col = 'image_id' if 'image_id' in df.columns else df.columns[0]
    sample_images = random.sample(list(df[img_col]), min(num_samples, len(df)))
    
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
    if num_samples == 1: axes = [axes]
        
    for idx, img_name in enumerate(sample_images):
        if not img_name.endswith('.png') and not img_name.endswith('.jpg'):
            img_name = f"{img_name}.png"
            
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path): continue
            
        raw_img = Image.open(img_path).convert('RGB')
        input_tensor = transform(raw_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            backbone_out = backbone(input_tensor)
            seg_features = backbone_out[0] if isinstance(backbone_out, tuple) else backbone_out
            raw_logits = seg_head(seg_features)
            
            # Get RAW probabilities (0.0 to 1.0) before applying the strict threshold
            if raw_logits.shape[1] > 1:
                probs = torch.softmax(raw_logits, dim=1)[0, 1].cpu().numpy()
            else:
                probs = torch.sigmoid(raw_logits).squeeze().cpu().numpy()
                
            # Print the math to the console
            print(f"📊 Image: {img_name}")
            print(f"   -> Max Vessel Confidence: {probs.max() * 100:.2f}%")
            print(f"   -> Min Vessel Confidence: {probs.min() * 100:.2f}%")
            
            # The strict mask (what was turning black)
            strict_mask = (probs > 0.5).astype(float)
            
        # 1. Original
        axes[idx][0].imshow(raw_img)
        axes[idx][0].set_title(f"Original")
        axes[idx][0].axis('off')
        
        # 2. Raw Heatmap (The X-Ray)
        im2 = axes[idx][1].imshow(probs, cmap='jet')
        axes[idx][1].set_title("Raw Model Confidence (Heatmap)")
        axes[idx][1].axis('off')
        fig.colorbar(im2, ax=axes[idx][1], fraction=0.046, pad=0.04)
        
        # 3. Strict Mask
        axes[idx][2].imshow(strict_mask, cmap='gray')
        axes[idx][2].set_title("Strict > 50% Mask")
        axes[idx][2].axis('off')
        
    plt.tight_layout()
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/diagnostic_results.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    run_diagnostic_inference('data/train.csv', 'data/train_images', num_samples=2)
