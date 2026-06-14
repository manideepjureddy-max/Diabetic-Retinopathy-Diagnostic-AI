import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import gradio as gr
import albumentations as A
from torchvision.models import resnet18
from torchvision import transforms

from hybrid_backbone import HybridSwinBackbone
from dual_heads import Stage1ClassHead

# --- 1. THE MEDICAL DICTIONARY ---
MEDICAL_KNOWLEDGE = {
    0: {
        "title": "Healthy (No DR)",
        "condition": "✅ **Patient Condition:** The retina shows no visible signs of vascular damage or fluid leakage. The blood vessels are structurally sound.\n\n🩺 **Recommended Action:** Continue standard annual routine eye exams."
    },
    1: {
        "title": "Mild Diabetic Retinopathy",
        "condition": "⚠️ **Patient Condition:** Microscopic balloon-like swelling (microaneurysms) has begun to form in the retina's blood vessels. This is the earliest stage of disease.\n\n🩺 **Recommended Action:** Strict blood sugar and blood pressure control. Follow up with an ophthalmologist in 6 to 12 months."
    },
    2: {
        "title": "Moderate Diabetic Retinopathy",
        "condition": "🚨 **Patient Condition:** The disease is progressing. Blood vessels are swelling and distorting, losing their ability to transport blood. The AI is likely detecting dot-and-blot hemorrhages or hard exudates (lipid deposits) on the retina.\n\n🩺 **Recommended Action:** Requires a comprehensive dilated eye exam. Immediate endocrinology review for diabetes management."
    },
    3: {
        "title": "Severe Diabetic Retinopathy",
        "condition": "🆘 **Patient Condition:** A massive portion of the blood supply to the retina has been blocked. The eye is currently starved of oxygen, preparing to grow new, fragile blood vessels to compensate.\n\n🩺 **Recommended Action:** Urgent referral to a retina specialist. The patient is at high risk for vision loss."
    },
    4: {
        "title": "Proliferative Diabetic Retinopathy",
        "condition": "⛔ **Patient Condition:** The most advanced and dangerous stage. The retina is actively growing abnormal, fragile new blood vessels (neovascularization) that can bleed into the eye or cause retinal detachment.\n\n🩺 **Recommended Action:** **EMERGENCY.** Immediate surgical intervention or laser treatment required to prevent permanent blindness."
    }
}

# --- 2. BOOT SEQUENCE (LOAD BOTH AIS) ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Booting System on {device}...")

print("🛡️ Loading Layer 1: Bouncer Shield (ResNet18)...")
bouncer_model = resnet18()
num_ftrs = bouncer_model.fc.in_features
bouncer_model.fc = nn.Linear(num_ftrs, 2)
bouncer_model.load_state_dict(torch.load('models/bouncer_resnet18.pth', map_location=device))
bouncer_model = bouncer_model.to(device)
bouncer_model.eval()

print("🧠 Loading Layer 2: Main Diagnostic Brain (Swin-Transformer)...")
backbone = HybridSwinBackbone().to(device)
cls_head = Stage1ClassHead(embedding_dim=768, num_classes=5).to(device)
backbone.load_state_dict(torch.load('models/hybrid_backbone_best.pth', map_location=device, weights_only=True))
cls_head.load_state_dict(torch.load('models/classification_head_best.pth', map_location=device, weights_only=True))
backbone.eval()
cls_head.eval()

# --- 3. PREPROCESSING PIPELINES ---
bouncer_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def apply_clahe(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

def get_transform():
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0)
    ])

# --- 4. THE CORE DIAGNOSTIC ENGINE ---
# --- 4. THE CORE DIAGNOSTIC ENGINE (NOW WITH TTA) ---
def analyze_retina(input_image):
    if input_image is None:
        return "No image uploaded.", "Please upload a valid retinal scan.", None
        
    if len(input_image.shape) == 3 and input_image.shape[2] == 4:
        input_image = cv2.cvtColor(input_image, cv2.COLOR_RGBA2RGB)

    # ==========================================
    # 🔥 SHIELD 1: THE BOUNCER CHECK
    # ==========================================
    bouncer_tensor = bouncer_transform(input_image).unsqueeze(0).to(device)
    with torch.no_grad():
        bouncer_outputs = bouncer_model(bouncer_tensor)
        bouncer_probs = torch.nn.functional.softmax(bouncer_outputs, dim=1)[0]
        bouncer_pred = torch.argmax(bouncer_probs).item()
    
    if bouncer_pred == 0:
        error_title = "🚨 REJECTED BY MEDICAL FIREWALL"
        error_details = (
            f"The entry bouncer model blocked this file with "
            f"{(bouncer_probs[0].item() * 100):.2f}% certainty.\n\n"
            f"**Reason:** The uploaded file does not contain the biological structures of a "
            f"human retinal fundus scan. Processing halted to protect system integrity."
        )
        return error_title, error_details, input_image

    # ==========================================
    # 👁️ PASSED: PROCEED TO SWIN-TRANSFORMER
    # ==========================================
    img_bgr = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
    img_clahe = apply_clahe(img_bgr)
    img_rgb = cv2.cvtColor(img_clahe, cv2.COLOR_BGR2RGB)
    
    transform = get_transform()
    tensor_img = transform(image=img_rgb)["image"]
    original_tensor = torch.from_numpy(tensor_img).permute(2, 0, 1).float().unsqueeze(0).to(device)

    # ==========================================
    # 🧬 ADVANCED: TEST-TIME AUGMENTATION (TTA)
    # ==========================================
    # Generate multiple geometric views of the same patient
    tta_tensors = [original_tensor]
    tta_tensors.append(torch.flip(original_tensor, dims=[3])) # Horizontal flip (Safe for CPUs)
    
    if torch.cuda.is_available():
        # If running on GPU, do a deep 4-pass clinical review
        tta_tensors.append(torch.flip(original_tensor, dims=[2]))    # Vertical flip
        tta_tensors.append(torch.flip(original_tensor, dims=[2, 3])) # 180-degree rotation

    tta_probs = []
    with torch.no_grad():
        for t in tta_tensors:
            features = backbone(t)
            cls_features = features[1] if isinstance(features, tuple) else features
            pred_logits = cls_head(cls_features)
            probs = torch.nn.functional.softmax(pred_logits, dim=1)[0]
            tta_probs.append(probs)
            
    # Mathematically average the predictions of all views
    averaged_probs = torch.stack(tta_probs).mean(dim=0)
    predicted_class = torch.argmax(averaged_probs).item()
    confidence = averaged_probs[predicted_class].item() * 100

    # ==========================================
    # 🔥 SHIELD 3: PARANOIA MATH CHECK
    # ==========================================
    if confidence < 65.0:
        error_msg = f"⚠️ INCONCLUSIVE SCAN (Confidence: {confidence:.2f}%)"
        error_cond = "The AI cannot make a confident medical determination. The image may be too blurry, badly lit, or out-of-domain (not a standard retina). **Action:** Please retake the scan or consult a human specialist."
        return error_msg, error_cond, input_image

    # ==========================================
    # ✅ PASSED ALL SHIELDS: GENERATE REPORT
    # ==========================================
    med_info = MEDICAL_KNOWLEDGE[predicted_class]
    diagnosis_report = f"DIAGNOSIS: {med_info['title']}  |  CONFIDENCE: {confidence:.2f}%"
    patient_condition = med_info['condition']
    
    # Heatmap Generator (Always uses the non-flipped original tensor to keep pixels aligned)
    heatmap = np.zeros((224, 224), dtype=np.float32)
    step = 16 if torch.cuda.is_available() else 32
    
    if predicted_class > 0:
        base_conf = averaged_probs[predicted_class].item()
        with torch.no_grad():
            for y in range(0, 224, step):
                for x in range(0, 224, step):
                    blocked_tensor = original_tensor.clone()
                    blocked_tensor[0, :, y:y+step, x:x+step] = 0 
                    b_features = backbone(blocked_tensor)
                    b_cls_features = b_features[1] if isinstance(b_features, tuple) else b_features
                    b_probs = torch.nn.functional.softmax(cls_head(b_cls_features), dim=1)[0]
                    drop = base_conf - b_probs[predicted_class].item()
                    heatmap[y:y+step, x:x+step] = max(0, drop)
                    
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        
        heatmap_resized = cv2.resize(heatmap, (input_image.shape[1], input_image.shape[0]))
        blur_kernel = 99 if torch.cuda.is_available() else 49
        heatmap_smoothed = cv2.GaussianBlur(heatmap_resized, (blur_kernel, blur_kernel), 0)
        
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_smoothed), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(input_image, 0.5, heatmap_color, 0.5, 0)
    else:
        overlay = input_image

    return diagnosis_report, patient_condition, overlay

# --- 5. THE GRADIO BLOCKS CUSTOM UI ---
custom_css = """
.gradio-container { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
.header-text { text-align: center; color: #1e3a8a; margin-bottom: 5px; }
.sub-text { text-align: center; color: #4b5563; margin-bottom: 20px; font-size: 1.1em; }
"""

with gr.Blocks() as demo:
    gr.Markdown("<h1 class='header-text'>👁️ Advanced Retinal Diagnostic AI</h1>")
    gr.Markdown("<p class='sub-text'>Powered by a Hybrid Swin-Transformer Neural Network</p>")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📥 Patient Upload")
            input_img = gr.Image(type="numpy", label="Upload Retinal Fundus Scan")
            analyze_btn = gr.Button("🔍 Run AI Diagnostics", variant="primary", size="lg")
            clear_btn = gr.ClearButton(components=[input_img])
            
        with gr.Column(scale=1):
            gr.Markdown("### 📋 Clinical Report")
            diag_box = gr.Textbox(label="AI Final Output", text_align="center")
            condition_box = gr.Markdown("Waiting for patient scan...", elem_id="condition_md")
            
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🔬 Explainable AI: Feature Occlusion Map")
            gr.Markdown("*Glowing red/orange areas indicate the specific pixels containing biological damage (hemorrhages/exudates) that triggered the AI's diagnosis.*")
            heatmap_img = gr.Image(label="Pathology Heatmap")
            
    analyze_btn.click(
        fn=analyze_retina,
        inputs=input_img,
        outputs=[diag_box, condition_box, heatmap_img]
    )
    clear_btn.click(lambda: ("", "Waiting for patient scan...", None), None, [diag_box, condition_box, heatmap_img])

if __name__ == "__main__":
    demo.launch(inbrowser=True, theme=gr.themes.Soft(primary_hue="blue"), css=custom_css)