import torch
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from hybrid_backbone import HybridSwinBackbone
# Fix: Importing the correct class from the correct file
from dual_heads import RetinalSegmentationHead 

def run_inference(image_path, backbone_path, head_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Initialize Architecture
    backbone = HybridSwinBackbone().to(device)
    # Fix: Using the correct class name
    seg_head = RetinalSegmentationHead().to(device)
    
    # 2. Load the Weights
    backbone.load_state_dict(torch.load(backbone_path, map_location=device), strict=False)
    seg_head.load_state_dict(torch.load(head_path, map_location=device))
    
    backbone.eval()
    seg_head.eval()
    
    # 3. Preprocess
    transform = A.Compose([A.Resize(224, 224), A.Normalize(), ToTensorV2()])
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not find image at {image_path}")
        return
        
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    input_tensor = transform(image=image)['image'].unsqueeze(0).to(device)
    
    # 4. Predict
    with torch.no_grad():
        feat, _ = backbone(input_tensor)
        output = seg_head(feat)
        prediction = torch.sigmoid(output)
        
    print(f"🚀 Prediction for {image_path}: {prediction.cpu().numpy()}")

if __name__ == "__main__":
    run_inference(
        image_path='data/test_image.jpg', 
        backbone_path='/content/drive/MyDrive/SR-SwinDR-Development/models/hybrid_backbone_best.pth',
        head_path='/content/drive/MyDrive/SR-SwinDR-Development/models/segmentation_head_best.pth'
    )