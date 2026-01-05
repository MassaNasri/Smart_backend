from ai.loader import AILoader
from ai.vector_db.store import (
    store_image_embedding,
    store_image_objects,
    store_face_embeddings
)


def process_event_image(event_id: int, uuid_str: str, image_path: str):
    """
    Process uploaded event image:
    - CLIP embedding (semantic search)
    - YOLO object detection (metadata + decision)
    - Face embeddings (ONLY if a person exists)
    """

    # =========================
    # 1️⃣ CLIP IMAGE EMBEDDING
    # =========================
    image_encoder = AILoader.get_image_encoder()
    clip_embedding = image_encoder.encode_image(image_path)

    store_image_embedding(
        event_id=event_id,
        uuid_str=uuid_str,
        embedding=clip_embedding,
        image_path=image_path
    )

    # =========================
    # 2️⃣ YOLO OBJECT DETECTION
    # =========================
    object_detector = AILoader.get_object_detector()
    objects = object_detector.detect_objects(image_path)

    store_image_objects(
        event_id=event_id,
        uuid_str=uuid_str,
        objects=objects,
        image_path=image_path
    )

    # =========================
    # 3️⃣ FACE EMBEDDINGS (Conditional)
    # =========================
    has_person = any(obj["label"] == "person" for obj in objects)

    if has_person:
        face_embedder = AILoader.get_face_embedder()
        face_embeddings = face_embedder.extract_faces(image_path)

        if face_embeddings:
            store_face_embeddings(
                event_id=event_id,
                uuid_str=uuid_str,
                embeddings=face_embeddings,
                image_path=image_path
            )