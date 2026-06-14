# 👁️ Advanced Retinal Diagnostic AI (Dual-Layer Shield Architecture)

An enterprise-grade, Defense-in-Depth Machine Learning pipeline designed to detect, classify, and explain Diabetic Retinopathy (DR) from retinal fundus scans. 

This project goes beyond standard classification by implementing a **Dual-Layer Medical Firewall**, advanced data synthesis (MixUp/CutMix), and Test-Time Augmentation (TTA) to achieve extreme clinical robustness and drastically reduce false negatives.

## 🚀 Architectural Overview

### 1. The Medical Firewall (ResNet18 "Bouncer")
Neural networks assume a closed-world environment. To prevent out-of-distribution (OOD) errors where the model confidently misdiagnoses everyday objects as medical anomalies, this pipeline features a lightning-fast pre-filter. 
* **Mechanism:** A lightweight ResNet18 binary classifier intercepts every upload. If the structural biology of a human retina is not detected, processing is instantly halted, saving heavy GPU compute and ensuring system integrity.

### 2. Hybrid Swin-Transformer Backbone
The core diagnostic engine utilizes a **Vision Transformer (Swin)**. By leveraging shifted-window attention mechanisms, the model efficiently maps large-scale structural degradation (macular edema) while maintaining token-level precision to detect microscopic dot-and-blot hemorrhages.

### 3. Explainable AI (Occlusion Heatmapping)
Clinical trust requires transparency. The system dynamically generates an occlusion-based thermal overlay, highlighting the exact high-loss pixel clusters (hemorrhages and exudates) that triggered the AI's diagnostic confidence.

---

## 🧬 Advanced Data Engineering Pipeline

Medical imaging inherently suffers from data scarcity. To prevent pixel-level memorization and force the model to learn true biological variance, the training pipeline utilizes:

* **Dual-Head MixUp & CutMix Synchronization:** Dynamically blends patients mathematically during training ($x_{mix} = \lambda \cdot x_i + (1 - \lambda) \cdot x_j$), seamlessly synchronizing the image tensors, one-hot labels, and segmentation masks.
* **Progressive Resizing:** The Swin-Transformer initializes training at a rapid `128x128` resolution to establish global shapes, before progressively scaling to `224x224` and finally `384x384` HD resolution to hunt for microaneurysms.
* **Sharpness-Aware Minimization (SAM):** The optimizer bypasses standard narrow loss valleys, mathematically forcing convergence in flat, wide loss landscapes to maximize generalization across varied clinical camera hardware.

---

## 🔬 Test-Time Augmentation (TTA) & Paranoia Protocol

During real-time inference, the model mimics a human specialist taking multiple "looks" at a scan. 
* **Hardware-Aware TTA:** The image is geometrically transformed (flipped, rotated), passed through the model multiple times, and the confidence logits are mathematically averaged.
* **The Paranoia Shield:** If the final averaged confidence falls below a strict 65% threshold, the system triggers an `INCONCLUSIVE SCAN` safety override, demanding a clearer photograph rather than risking a medical misdiagnosis.

---

## 💻 Tech Stack & Deployment

* **Frameworks:** PyTorch, Torchvision, Albumentations, OpenCV
* **UI/Web:** Gradio (with dynamic CSS rendering)
* **Future Scope:** The lightweight architecture of the ResNet Bouncer layer and the Swin-Transformer is primed for ONNX export, paving the way for on-device machine learning deployment within Android environments.

## ⚙️ How to Run Locally

1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Launch the Gradio web interface:
```bash
python src/app.py