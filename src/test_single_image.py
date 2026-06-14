import os
import cv2
import torch
import numpy as np
import argparse
import matplotlib.pyplot as plt
import albumentations as A

from hybrid_backbone import HybridSwinBackbone
from dual_heads import Stage1ClassHead

# The Medical Dictionary
DIAGNOSIS_MAP = {
    0: "Healthy (No DR)",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}

def apply_clahe(img: np.ndarray) -> np.ndarray:
    """Applies the exact same visual enhancement the model trained on."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

def get_test_transform():
    """Resizes and normalizes the image exactly how the model expects."""
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0)
    ])

def test_image(image_path, device):
    print(f"🔍 Inspecting: {image_path}")
    
    # 1. Load and Preprocess the Image
    raw_img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if raw_img is None:
        raise FileNotFoundError(f"Could not find or open the image at {image_path}")
    
    # Save a copy for the final display
    display_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    
    # Apply Pipeline
    img_clahe = apply_clahe(raw_img)
    img_rgb = cv2.cvtColor(img_clahe, cv2.COLOR_BGR2RGB)
    
    transform = get_test_transform()
    tensor_img = transform(image=img_rgb)["image"]
    
    # Convert to PyTorch Tensor [1, C, H, W]
    input_tensor = torch.from_numpy(tensor_img).permute(2, 0, 1).float().unsqueeze(0).to(device)

    # 2. Wake up the Model
    print("🧠 Waking up the trained brain...")
    backbone = HybridSwinBackbone().to(device)
    cls_head = Stage1ClassHead(embedding_dim=768, num_classes=5).to(device)

    # Load Weights
    backbone.load_state_dict(torch.load('models/hybrid_backbone_best.pth', map_location=device, weights_only=True))
    cls_head.load_state_dict(torch.load('models/classification_head_best.pth', map_location=device, weights_only=True))
    
    backbone.eval()
    cls_head.eval()

    # 3. Make the Diagnosis
    print("⚕️ Diagnosing patient...")
    with torch.no_grad():
        features = backbone(input_tensor)
        cls_features = features[1] if isinstance(features, tuple) else features
        pred_logits = cls_head(cls_features)
        
        # Calculate confidence percentages
        probabilities = torch.nn.functional.softmax(pred_logits, dim=1)[0]
        predicted_class = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class].item() * 100

    diagnosis_text = DIAGNOSIS_MAP[predicted_class]
    print(f"\n" + "="*40)
    print(f"🩺 FINAL DIAGNOSIS: {diagnosis_text}")
    print(f"📊 CONFIDENCE:      {confidence:.2f}%")
    print("="*40 + "\n")

    # 4. Display the Results visually
    plt.figure(figsize=(8, 8))
    plt.imshow(display_img)
    plt.title(f"AI Diagnosis: {diagnosis_text}\nConfidence: {confidence:.2f}%", fontsize=14, fontweight='bold', color='darkblue')
    plt.axis('off')
    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img', type=str, required=True, help="Path to the image you want to test.")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_image(args.img, device)