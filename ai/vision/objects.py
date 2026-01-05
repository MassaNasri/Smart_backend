from ultralytics import YOLO
import cv2

# ======================================
# 🧠 YOLO Singleton (load once)
# ======================================
_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        _detector = YOLO("yolov8n.pt")
    return _detector


# ======================================
# 🧱 OBJECT DETECTION
# ======================================
def detect_objects(image_path: str):
    """
    Detect objects using YOLO.

    Returns:
    [
        {"label": str, "confidence": float},
        ...
    ]
    """

    model = _get_detector()

    image = cv2.imread(image_path)
    if image is None:
        print(f"[YOLO] Failed to load image: {image_path}")
        return []

    results = model(image, verbose=False)

    detected = {}

    for r in results:
        if r.boxes is None:
            continue

        for cls_id, conf in zip(
            r.boxes.cls.tolist(),
            r.boxes.conf.tolist()
        ):
            label = model.names[int(cls_id)]
            confidence = float(conf)

            # keep max confidence per label
            if label not in detected or confidence > detected[label]:
                detected[label] = confidence

    return [
        {"label": label, "confidence": conf}
        for label, conf in detected.items()
    ]
# ======================================
# 🔄 BACKWARD COMPATIBILITY ADAPTER
# ======================================
class ObjectDetector:
    """
    Adapter class for backward compatibility.
    Old code expects ObjectDetector().detect_objects(...)
    """

    def __init__(self, model_path="yolov8n.pt"):
        # model_path kept for compatibility (ignored)
        pass

    def detect_objects(self, image_path: str):
        return detect_objects(image_path)
