

https://github.com/user-attachments/assets/9feda747-000d-420f-bb90-0cb47953cb20

# EdgeVision: ResNet-18 Classification & 2D Keypoint Regression in PyTorch

A standalone PyTorch and OpenCV computer vision pipeline implementing **Transfer Learning with ResNet-18** for **Multi-Class Image Classification** and **2D Feature/Keypoint Localization Regression**, supporting both live webcam streams and headless inference.

## NVIDIA DLI Certification & Key Learnings

![NVIDIA DLI Certificate - Getting Started with AI on Jetson Nano](assets/Certificate_of_Competency.png)

Built after completing the **NVIDIA Deep Learning Institute (DLI) Certificate of Competency** — *Getting Started with AI on Jetson Nano* (Issued March 14, 2026 | Credential ID: `iCP1KsekSOe021E-Vx9V5g` — [Verify on NVIDIA DLI](https://learn.nvidia.com/certificates?id=iCP1KsekSOe021E-Vx9V5g)).

- **Edge AI & Headless Inference Pipelines:** Designed camera capture and headless execution workflows suitable for low-power Jetson devices and desktop environments.
- **Image Classification (`ResNet-18`):** Fine-tuned pretrained `ResNet-18` backbones with `CrossEntropyLoss` for gesture recognition (*Thumbs* workflow) and facial expression detection (*Emotions* workflow).
- **2D Keypoint Localization Regression (`Face XY`):** Adapted `ResNet-18` to predict continuous normalized $(x, y) ∈ [−1, 1]$ spatial coordinates trained with `MSELoss`.

## Quick Start

```bash
git clone https://github.com/Mxyur05/AI-on-Jetson-Edge-Vision-PyTorch.git
cd AI-on-Jetson-Edge-Vision-PyTorch
pip install -r requirements.txt

python train.py --task classification --data-dir dataset --epochs 5
python train.py --task regression --data-dir dataset_xy --epochs 10
python inference_live.py --checkpoint checkpoints/resnet18_classification.pt
```

## Inference HUD Preview (Classification & 2D Keypoint Regression)

![Inference HUD Preview](assets/demo_preview.png)

---

## License

Source code in this repository is licensed under the [MIT License](LICENSE). The NVIDIA DLI Certificate of Competency image (`assets/Certificate_of_Competency.png`) is a personal credential belonging to Mayur Bipin Mishra and is excluded from reuse or redistribution.
