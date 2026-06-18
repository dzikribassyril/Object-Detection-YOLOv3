from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = PROJECT_ROOT / "models" / "yolov3" / "yolov3.cfg"
DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "yolov3" / "yolov3.weights"
DEFAULT_CLASSES = PROJECT_ROOT / "models" / "yolov3" / "coco_classes.txt"
DEFAULT_INPUT = PROJECT_ROOT / "images" / "dog.jpg"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "dog_yolov3.jpg"
DEFAULT_JSON = PROJECT_ROOT / "outputs" / "detections.json"


@dataclass
class Detection:
    label: str
    confidence: float
    left: int
    top: int
    width: int
    height: int


def load_classes(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Class file not found: {path}")
    classes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not classes:
        raise ValueError(f"Class file is empty: {path}")
    return classes


def build_colors(class_count: int) -> list[tuple[int, int, int]]:
    rng = np.random.default_rng(seed=42)
    colors = rng.integers(30, 256, size=(class_count, 3), dtype=np.uint8)
    return [tuple(int(value) for value in color) for color in colors]


def get_output_layers(net: cv2.dnn_Net) -> list[str]:
    layer_names = net.getLayerNames()
    output_layers = net.getUnconnectedOutLayers()
    output_layers = np.array(output_layers).reshape(-1)
    return [layer_names[int(layer_id) - 1] for layer_id in output_layers]


def load_network(cfg_path: Path, weights_path: Path) -> cv2.dnn_Net:
    if not cfg_path.exists():
        raise FileNotFoundError(f"YOLOv3 cfg not found: {cfg_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"YOLOv3 weights not found: {weights_path}")

    net = cv2.dnn.readNetFromDarknet(str(cfg_path), str(weights_path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def load_detector_assets(
    cfg_path: Path = DEFAULT_CFG,
    weights_path: Path = DEFAULT_WEIGHTS,
    classes_path: Path = DEFAULT_CLASSES,
) -> tuple[cv2.dnn_Net, list[str], list[tuple[int, int, int]]]:
    classes = load_classes(classes_path)
    colors = build_colors(len(classes))
    net = load_network(cfg_path, weights_path)
    return net, classes, colors


def draw_box(
    image: np.ndarray,
    detection: Detection,
    class_id: int,
    colors: list[tuple[int, int, int]],
) -> None:
    color = colors[class_id % len(colors)]
    left = max(0, detection.left)
    top = max(0, detection.top)
    right = min(image.shape[1] - 1, detection.left + detection.width)
    bottom = min(image.shape[0] - 1, detection.top + detection.height)

    thickness = max(2, round((image.shape[0] + image.shape[1]) / 600))
    cv2.rectangle(image, (left, top), (right, bottom), color, thickness)

    label = f"{detection.label}: {detection.confidence * 100:.2f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.8, image.shape[1] / 1200))
    text_thickness = max(1, thickness - 1)
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)

    label_top = max(0, top - text_height - baseline - 6)
    label_bottom = label_top + text_height + baseline + 6
    label_right = min(image.shape[1] - 1, left + text_width + 8)

    cv2.rectangle(image, (left, label_top), (label_right, label_bottom), color, cv2.FILLED)
    cv2.putText(
        image,
        label,
        (left + 4, label_bottom - baseline - 3),
        font,
        font_scale,
        (0, 0, 0),
        text_thickness,
        lineType=cv2.LINE_AA,
    )


def post_process(
    image: np.ndarray,
    outputs: list[np.ndarray],
    classes: list[str],
    colors: list[tuple[int, int, int]],
    conf_threshold: float,
    nms_threshold: float,
) -> list[Detection]:
    image_height, image_width = image.shape[:2]
    class_ids: list[int] = []
    confidences: list[float] = []
    boxes: list[list[int]] = []

    for output in outputs:
        for raw_detection in output:
            scores = raw_detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])

            if confidence <= conf_threshold:
                continue

            center_x = int(raw_detection[0] * image_width)
            center_y = int(raw_detection[1] * image_height)
            width = int(raw_detection[2] * image_width)
            height = int(raw_detection[3] * image_height)
            left = int(center_x - width / 2)
            top = int(center_y - height / 2)

            class_ids.append(class_id)
            confidences.append(confidence)
            boxes.append([left, top, width, height])

    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)
    selected_indices = np.array(indices).reshape(-1) if len(indices) else []
    detections: list[Detection] = []

    for index in selected_indices:
        class_id = class_ids[int(index)]
        left, top, width, height = boxes[int(index)]
        detection = Detection(
            label=classes[class_id],
            confidence=confidences[int(index)],
            left=left,
            top=top,
            width=width,
            height=height,
        )
        detections.append(detection)
        draw_box(image, detection, class_id, colors)

    return sorted(detections, key=lambda item: item.confidence, reverse=True)


def detect_image(
    image: np.ndarray,
    net: cv2.dnn_Net,
    classes: list[str],
    colors: list[tuple[int, int, int]],
    conf_threshold: float = 0.5,
    nms_threshold: float = 0.4,
    width: int = 416,
    height: int = 416,
) -> tuple[np.ndarray, list[Detection], float]:
    annotated = image.copy()
    blob = cv2.dnn.blobFromImage(
        annotated,
        scalefactor=1 / 255.0,
        size=(width, height),
        mean=(0, 0, 0),
        swapRB=True,
        crop=False,
    )

    start = time.perf_counter()
    net.setInput(blob)
    outputs = net.forward(get_output_layers(net))
    elapsed = time.perf_counter() - start

    detections = post_process(annotated, outputs, classes, colors, conf_threshold, nms_threshold)
    return annotated, detections, elapsed


def detect(args: argparse.Namespace) -> tuple[list[Detection], float]:
    net, classes, colors = load_detector_assets(args.cfg, args.weights, args.classes)

    image = cv2.imread(str(args.input))
    if image is None:
        raise FileNotFoundError(f"Input image could not be read: {args.input}")

    annotated, detections, elapsed = detect_image(
        image=image,
        net=net,
        classes=classes,
        colors=colors,
        conf_threshold=args.confidence,
        nms_threshold=args.nms,
        width=args.width,
        height=args.height,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), annotated):
        raise RuntimeError(f"Could not write output image: {args.output}")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input": str(args.input),
        "output": str(args.output),
        "inference_seconds": elapsed,
        "confidence_threshold": args.confidence,
        "nms_threshold": args.nms,
        "detections": [asdict(detection) for detection in detections],
    }
    args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return detections, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv3 object detection with OpenCV DNN.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="input image path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="annotated image path")
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON, help="detection summary JSON path")
    parser.add_argument("--cfg", type=Path, default=DEFAULT_CFG, help="YOLOv3 cfg path")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLOv3 weights path")
    parser.add_argument("--classes", type=Path, default=DEFAULT_CLASSES, help="COCO class names path")
    parser.add_argument("--confidence", type=float, default=0.5, help="confidence threshold")
    parser.add_argument("--nms", type=float, default=0.4, help="non-maximum suppression threshold")
    parser.add_argument("--width", type=int, default=416, help="network input width")
    parser.add_argument("--height", type=int, default=416, help="network input height")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detections, elapsed = detect(args)

    print(f"Input     : {args.input}")
    print(f"Output    : {args.output}")
    print(f"JSON      : {args.json}")
    print(f"Inference : {elapsed:.2f} seconds")
    print(f"Detected  : {len(detections)} object(s)")
    for detection in detections:
        print(
            f"- {detection.label:<12} {detection.confidence * 100:6.2f}% "
            f"bbox=({detection.left}, {detection.top}, {detection.width}, {detection.height})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
