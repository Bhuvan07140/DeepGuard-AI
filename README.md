# DeepGuard AI

### Explainable Deepfake Video Detection Framework

![Python](https://img.shields.io/badge/Python-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![OpenCV](https://img.shields.io/badge/OpenCV-green)
![Gradio](https://img.shields.io/badge/Gradio-orange)
![Status](https://img.shields.io/badge/Status-Research_Prototype-blue)

## Overview

DeepGuard AI is an academic research prototype for
detecting facial manipulations in videos using
fine-tuned MobileNetV2 and explainable AI.

## Features

- Automatic video frame extraction
- Face detection and cropping
- Transfer learning and fine-tuning
- Video-level classification
- Adjustable frame sampling
- Offline Grad-CAM explainability
- Interactive Gradio web application
- CPU and GPU support

## System Architecture

Video Upload → Frame Extraction → Face Detection
→ Face Cropping → MobileNetV2 → Score Aggregation
→ Classification Result

## Dataset

SDFVD - Small-scale Deepfake Forgery Video Dataset.

| Parameter | Count |
|---|---:|
| Total videos | 106 |
| Real videos | 53 |
| Fake videos | 53 |
| Extracted frames | 530 |
| Successful face crops | 473 |
| Training videos | 74 |
| Validation videos | 16 |
| Testing videos | 16 |

Matching real and fake video IDs were kept
within the same dataset split.

## Experimental Results

| Model | Frame Validation | Video Validation | Video Test |
|---|---:|---:|---:|
| Full-image MobileNetV2 | 61.25% | 56.25% | N/A |
| Face-based MobileNetV2 | 77.33% | 75.00% | 62.50% |
| Fine-tuned MobileNetV2 | 78.67% | 81.25% | 75.00% |

Test results for the fine-tuned model are exploratory
because the test set was reused.

## Explainable AI

Grad-CAM highlights facial regions contributing
to model predictions.

![Grad-CAM](results/gradcam_explanation.png)

## Installation

1. Clone the repository.
2. Create a Python virtual environment.
3. Run: pip install -r requirements.txt
4. Place the trained checkpoint inside the models folder.
5. Run: python app/app.py
6. Open the local Gradio URL.

Required checkpoint:

models/mobilenetv2_advanced_best.pth

Model weights are not currently distributed.

## Technologies

- Python
- PyTorch
- Torchvision
- MobileNetV2
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Grad-CAM
- Gradio

## Research Limitations

- Small training dataset
- Limited manipulation diversity
- Missed face detections
- Limited cross-dataset generalization
- Uncalibrated model scores
- No explicit temporal modeling
- Reused exploratory test set
- Potential false negative on an external video

## Future Work

- Larger datasets
- Temporal transformers
- Improved face detection
- Cross-dataset evaluation
- Model calibration
- Independent external testing

## Developer

**Bhuvan Ram**

## Disclaimer

This project is intended for academic research
and educational purposes. Predictions are not
definitive evidence of video authenticity.
