import os
from pathlib import Path

import cv2
import torch
import torch.nn as nn
import numpy as np
import gradio as gr
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models

# Configuration
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(os.environ.get(
    "DEEPGUARD_MODEL_PATH",
    str(ROOT / "models/mobilenetv2_advanced_best.pth")
))

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load trained model
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH}"
    )

model = models.mobilenet_v2(weights=None)

model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(1280, 2)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

transform = models.MobileNet_V2_Weights.DEFAULT.transforms()

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

def predict_video(video_path, num_frames):

    if video_path is None:
        return "Please upload a video.", {}, None

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        return "Unable to open video.", {}, None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        return "Invalid video.", {}, None

    indices = np.linspace(
        0, total - 1,
        min(int(num_frames), total),
        dtype=int
    )

    scores = []
    processed = 0

    try:
        for index in indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = cap.read()

            if not success:
                continue

            processed += 1

            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            faces = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )

            if len(faces) == 0:
                continue

            x, y, w, h = max(
                faces,
                key=lambda b: b[2] * b[3]
            )

            margin = int(max(w, h) * 0.30)

            crop = frame[
                max(0, y-margin):
                min(frame.shape[0], y+h+margin),
                max(0, x-margin):
                min(frame.shape[1], x+w+margin)
            ]

            if crop.size == 0:
                continue

            image = Image.fromarray(
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            )

            tensor = transform(image).unsqueeze(0).to(DEVICE)

            with torch.inference_mode():
                outputs = model(tensor)
                probs = torch.softmax(outputs, dim=1)
                scores.append(probs[0, 0].item())

    finally:
        cap.release()

    if not scores:
        return "Inconclusive: No faces detected.", {}, None

    fake = float(np.mean(scores))
    real = 1 - fake

    coverage = 100 * len(scores) / max(processed, 1)

    prediction = "FAKE" if fake >= 0.5 else "REAL"

    if len(scores) < 3 or coverage < 50:
        prediction = "INCONCLUSIVE"

    report = f"""
## Model prediction: {prediction}

| Metric | Result |
|---|---:|
| Fake score | {fake:.2%} |
| Real score | {real:.2%} |
| Frames processed | {processed} |
| Detected faces | {len(scores)} |
| Face coverage | {coverage:.2f}% |

Research prototype. Predictions are not proof
of video authenticity.
"""

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        range(1, len(scores)+1),
        np.array(scores)*100,
        marker="o",
        label="Fake score"
    )

    ax.axhline(
        50,
        linestyle="--",
        label="Decision threshold"
    )

    ax.set_ylim(0, 100)
    ax.set_xlabel("Detected face sample")
    ax.set_ylabel("Fake score (%)")
    ax.set_title("Frame-wise Deepfake Analysis")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    plt.close(fig)

    return report, {"Real": real, "Fake": fake}, fig


with gr.Blocks(title="DeepGuard AI") as demo:

    gr.Markdown("""
# DeepGuard AI

### Explainable Deepfake Video Detection

Developed by Bhuvan Ram

Powered by fine-tuned MobileNetV2.
""")

    with gr.Row():

        with gr.Column():

            video = gr.Video(label="Upload Video")

            frames = gr.Slider(
                5, 60,
                value=30,
                step=5,
                label="Frame Sampling"
            )

            button = gr.Button(
                "Analyse Video",
                variant="primary"
            )

        with gr.Column():

            report = gr.Markdown(
                "Upload a video to begin."
            )

            scores = gr.Label(
                label="Model Scores",
                num_top_classes=2
            )

    graph = gr.Plot(label="Frame-wise Analysis")

    gr.Markdown("""
### Research Performance

- Video validation accuracy: 81.25%
- Exploratory video test accuracy: 75%
- Dataset: SDFVD
- Architecture: MobileNetV2

### Disclaimer

Academic research prototype. Model scores are
not calibrated probabilities. External-video
generalization remains limited.
""")

    button.click(
        fn=predict_video,
        inputs=[video, frames],
        outputs=[report, scores, graph]
    )

if __name__ == "__main__":
    demo.queue().launch(share=False)
