import os
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt

from data_preprocessing import get_dataloader
from hybrid_backbone import HybridSwinBackbone
from dual_heads import Stage1ClassHead

# The Medical Dictionary
DIAGNOSIS_MAP = {
    0: "Healthy",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Prolif."
}

def unnormalize(tensor):
    """Reverses the Albumentations normalization so the image looks normal to humans."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    # Convert tensor to numpy [H, W, C]
    img = tensor.permute(1, 2, 0).cpu().numpy()
    # Un-normalize
    img = std * img + mean
    # Clip to valid range [0, 1]
    img = np.clip(img, 0, 1)
    return img

def audit_model(loader, device):
    print("\n🧠 Waking up the trained brain...")
    backbone = HybridSwinBackbone().to(device)
    cls_head = Stage1ClassHead(embedding_dim=768, num_classes=5).to(device)

    # Load the Best Weights
    save_dir = 'models'
    backbone.load_state_dict(torch.load(os.path.join(save_dir, 'hybrid_backbone_best.pth'), map_location=device, weights_only=True))
    cls_head.load_state_dict(torch.load(os.path.join(save_dir, 'classification_head_best.pth'), map_location=device, weights_only=True))

    backbone.eval()
    cls_head.eval()

    print("📸 Grabbing a random batch of patients...")
    # Grab exactly ONE batch of data
    batch = next(iter(loader))
    images = batch['image'].to(device)
    labels = batch['label'].to(device)
    
    # Filter out any corrupted/empty labels just in case
    valid_mask = labels != -1
    images = images[valid_mask]
    labels = labels[valid_mask]

    print("⚕️ AI is making diagnoses...")
    with torch.no_grad():
        features = backbone(images)
        cls_features = features[1] if isinstance(features, tuple) else features
        pred_logits = cls_head(cls_features)
        pred_classes = torch.argmax(pred_logits, dim=1)

    # --- BUILD THE VISUAL DASHBOARD ---
    # We will display up to 9 images in a 3x3 grid
    num_to_show = min(9, len(images))
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    fig.suptitle("Diabetic Retinopathy AI - Visual Audit", fontsize=18, fontweight='bold')
    
    axes = axes.flatten()

    for i in range(9):
        ax = axes[i]
        if i < num_to_show:
            img_display = unnormalize(images[i])
            true_label = labels[i].item()
            pred_label = pred_classes[i].item()
            
            # Translate math back to English
            true_text = DIAGNOSIS_MAP[true_label]
            pred_text = DIAGNOSIS_MAP[pred_label]
            
            # Check if the AI was correct
            is_correct = (true_label == pred_label)
            color = 'green' if is_correct else 'red'
            title = f"AI: {pred_text}\nReal: {true_text}"
            
            ax.imshow(img_display)
            ax.set_title(title, color=color, fontweight='bold', fontsize=12)
            ax.axis('off')
            
            # Add a colored border
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(3)
                spine.set_visible(True)
        else:
            # Hide empty grid slots if we have fewer than 9 images
            ax.axis('off')

    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img-dir', type=str, required=True)
    parser.add_argument('--csv-path', type=str, required=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # We force a batch size of 9 and SHUFFLE so we get new patients every time we run it!
    dataset_output = get_dataloader(args.img_dir, args.csv_path, batch_size=9, shuffle=True)
    
    # Safely unpack the dataloader whether it's a tuple, list, or single object
    if isinstance(dataset_output, (tuple, list)):
        test_loader = dataset_output[1] if len(dataset_output) > 1 else dataset_output[0]
    else:
        # Safely unpack the dataloader whether it's a tuple, list, or single object
        if isinstance(dataset_output, (tuple, list)):
            test_loader = dataset_output[1] if len(dataset_output) > 1 else dataset_output[0]
        else:
            test_loader = dataset_output

        # --- 🛡️ THE CLEAN VISION PATCH ---
        # Strip the training noise off the dataset and apply ONLY Resize and Normalize
        import albumentations as A
        clean_transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0)
        ])
        test_loader.dataset.transform = clean_transform

    audit_model(test_loader, device)