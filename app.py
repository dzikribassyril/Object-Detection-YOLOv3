from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import urllib.error
import urllib.request

import cv2
import gradio as gr
import numpy as np

from src.yolo_detector import (
    DEFAULT_CFG,
    DEFAULT_CLASSES,
    DEFAULT_WEIGHTS,
    Detection,
    detect_image,
    load_detector_assets,
)


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGE = PROJECT_ROOT / "images" / "dog.jpg"
ASSETS = {
    "models/yolov3/yolov3.cfg": [
        "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    ],
    "models/yolov3/yolov3.weights": [
        "https://pjreddie.com/media/files/yolov3.weights",
        "https://sourceforge.net/projects/yolov3.mirror/files/v8/yolov3.weights/download",
    ],
    "images/dog.jpg": [
        "https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg",
    ],
}


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    with urllib.request.urlopen(request) as response, destination.open("wb") as file:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            file.write(chunk)


def download_from_any(urls: list[str], destination: Path) -> None:
    last_error: Exception | None = None

    for url in urls:
        try:
            download_file(url, destination)
            return
        except (urllib.error.URLError, OSError) as exc:
            last_error = exc
            if destination.exists():
                destination.unlink()

    raise gr.Error(f"Gagal download asset {destination.name}: {last_error}")


def ensure_assets_ready() -> None:
    required_paths = [
        PROJECT_ROOT / "models" / "yolov3" / "yolov3.cfg",
        PROJECT_ROOT / "models" / "yolov3" / "yolov3.weights",
        PROJECT_ROOT / "images" / "dog.jpg",
    ]

    for path in required_paths:
        if path.exists() and path.stat().st_size > 0:
            continue

        relative_path = path.relative_to(PROJECT_ROOT).as_posix()
        urls = ASSETS.get(relative_path)
        if not urls:
            raise gr.Error(f"Asset tidak ditemukan dan tidak punya URL download: {relative_path}")
        download_from_any(urls, path)


@lru_cache(maxsize=1)
def get_model():
    ensure_assets_ready()
    return load_detector_assets(DEFAULT_CFG, DEFAULT_WEIGHTS, DEFAULT_CLASSES)


def detections_to_rows(detections: list[Detection]) -> list[list[object]]:
    rows = []
    for index, detection in enumerate(detections, start=1):
        rows.append(
            [
                index,
                detection.label,
                round(detection.confidence * 100, 2),
                detection.left,
                detection.top,
                detection.width,
                detection.height,
            ]
        )
    return rows


def run_detection(image_rgb: np.ndarray | None, confidence: float, nms: float):
    if image_rgb is None:
        raise gr.Error("Upload gambar terlebih dahulu.")

    net, classes, colors = get_model()
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    annotated_bgr, detections, elapsed = detect_image(
        image=image_bgr,
        net=net,
        classes=classes,
        colors=colors,
        conf_threshold=confidence,
        nms_threshold=nms,
        width=416,
        height=416,
    )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    rows = detections_to_rows(detections)
    summary = f"Detected {len(detections)} object(s) in {elapsed:.2f} seconds."
    json_payload = {
        "inference_seconds": elapsed,
        "confidence_threshold": confidence,
        "nms_threshold": nms,
        "detections": [asdict(detection) for detection in detections],
    }

    return annotated_rgb, rows, summary, json_payload


def load_sample_image():
    ensure_assets_ready()
    image_bgr = cv2.imread(str(SAMPLE_IMAGE))
    if image_bgr is None:
        raise gr.Error(f"Sample image tidak ditemukan: {SAMPLE_IMAGE}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb, None, [], "", {}


with gr.Blocks(title="YOLOv3 Object Detection") as demo:
    gr.Markdown("# YOLOv3 Object Detection")
    gr.Markdown("Pakai sample dog.jpg atau upload gambar sendiri, atur threshold, lalu klik Detect.")

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(label="Upload Gambar", type="numpy", sources=["upload"])
            sample_button = gr.Button("Pakai Sample dog.jpg")
            confidence_slider = gr.Slider(
                minimum=0.1,
                maximum=0.95,
                value=0.5,
                step=0.05,
                label="Confidence Threshold",
            )
            nms_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.4,
                step=0.05,
                label="NMS Threshold",
            )
            detect_button = gr.Button("Detect", variant="primary")

        with gr.Column(scale=1):
            output_image = gr.Image(label="Hasil Bounding Box", type="numpy")
            summary_text = gr.Textbox(label="Ringkasan", interactive=False)

    detection_table = gr.Dataframe(
        headers=["No", "Label", "Confidence (%)", "Left", "Top", "Width", "Height"],
        datatype=["number", "str", "number", "number", "number", "number", "number"],
        label="Tabel Objek Terdeteksi",
        interactive=False,
        wrap=True,
    )
    detection_json = gr.JSON(label="Detail JSON")

    sample_button.click(
        fn=load_sample_image,
        inputs=[],
        outputs=[input_image, output_image, detection_table, summary_text, detection_json],
    )

    detect_button.click(
        fn=run_detection,
        inputs=[input_image, confidence_slider, nms_slider],
        outputs=[output_image, detection_table, summary_text, detection_json],
    )


if __name__ == "__main__":
    demo.launch()
