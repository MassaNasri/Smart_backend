import cv2
import numpy as np
import mediapipe as mp
import torch
from PIL import Image
from facenet_pytorch import InceptionResnetV1

# =====================================================
# 🧠 FACE EMBEDDER SINGLETON
# =====================================================
_face_embedder = None


def _get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_face_embedder():
    global _face_embedder
    if _face_embedder is None:
        _face_embedder = FaceEmbedder(device=_get_device())
    return _face_embedder


# =====================================================
# 🙂 PUBLIC FUNCTION (USED BY SEARCH PIPELINE)
# =====================================================
def extract_face_embedding(image_path: str):
    """
    Extract a single face embedding from image.
    Returns:
        np.ndarray (128,) | None
    """
    embedder = _get_face_embedder()
    embeddings = embedder.extract_faces(image_path)

    if not embeddings:
        return None

    # نأخذ أول وجه (أعلى ثقة)
    return embeddings[0]


# =====================================================
# 🔄 BACKWARD COMPATIBILITY ADAPTER
# =====================================================
class FaceExtractor:
    def init(self, device=None):
        self.embedder = FaceEmbedder(
            device=device or _get_device()
        )

    def extract_face_embedding(self, image_path: str):
        return extract_face_embedding(image_path)


# =====================================================
# 🧱 CORE FACE EMBEDDER
# =====================================================
class FaceEmbedder:
    def __init__(self, device="cpu"):
        self.device = device

        # -------------------------
        # MediaPipe Face Detector
        # -------------------------
        self.mp_face = mp.solutions.face_detection
        self.face_detector = self.mp_face.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.5
        )

        # -------------------------
        # FaceNet (128-dim)
        # -------------------------
        self.model = (
            InceptionResnetV1(pretrained="vggface2")
            .eval()
            .to(self.device)
        )

    def extract_faces(self, image_path: str):
        """
        Extract face embeddings from image.
        Returns:
            List[np.ndarray] of shape (128,)
        """

        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            print(f"[FaceEmbedder] Failed to load image: {image_path}")
            return []

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = image_rgb.shape

        results = self.face_detector.process(image_rgb)
        if not results.detections:
            return []

        embeddings = []

        for det in results.detections:
            box = det.location_data.relative_bounding_box

            x1 = max(0, int(box.xmin * w))
            y1 = max(0, int(box.ymin * h))
            x2 = min(w, int((box.xmin + box.width) * w))
            y2 = min(h, int((box.ymin + box.height) * h))

            if x2 <= x1 or y2 <= y1:
                continue

            face_img = image_rgb[y1:y2, x1:x2]
            if face_img.size == 0:
                continue

            # Preprocess for FaceNet
            face_pil = Image.fromarray(face_img).resize((160, 160))
            face_arr = np.array(face_pil).astype(np.float32) / 255.0
            face_tensor = (
                torch.from_numpy(face_arr)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device)
            )

            with torch.no_grad():
                emb = self.model(face_tensor)

            embeddings.append(
                emb.squeeze(0).cpu().numpy()
            )

        return embeddings