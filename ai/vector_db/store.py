import uuid
from qdrant_client.http import models
from .qdrant_client import qdrant


# =========================
# 📦 COLLECTION NAMES
# =========================
CLIP_COLLECTION = "clip_images"
FACE_COLLECTION = "faces"
OBJECT_COLLECTION = "image_objects"
FILE_COLLECTION = "file_texts"
EVENT_METADATA_COLLECTION = "event_metadata"


# =========================
# 🖼 CLIP IMAGE EMBEDDINGS
# =========================
def store_image_embedding(
    event_id: int,
    uuid_str: str,
    embedding,
    image_path: str
):
    if embedding is None:
        return

    qdrant.upsert(
        collection_name=CLIP_COLLECTION,
        points=[
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding.tolist(),
                payload={
                    "event_id": event_id,
                    "event_uuid": uuid_str,
                    "image_path": image_path,
                    "type": "clip_image"
                }
            )
        ]
    )

    print(f"Stored CLIP image embedding for event {event_id}")


# =========================
# 🧱 YOLO OBJECT METADATA
# =========================
def store_image_objects(
    event_id: int,
    uuid_str: str,
    objects: list,
    image_path: str
):
    if not objects:
        return

    qdrant.upsert(
        collection_name=OBJECT_COLLECTION,
        points=[
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=[0.0],  # dummy vector
                payload={
                    "event_id": event_id,
                    "event_uuid": uuid_str,
                    "objects": objects,
                    "image_path": image_path,
                    "type": "objects"
                }
            )
        ]
    )

    print(f"Stored object metadata for event {event_id}")


# =========================
# 🙂 FACE EMBEDDINGS (FIXED)
# =========================
def store_face_embeddings(
    event_id: int,
    uuid_str: str,
    embeddings: list,
    image_path: str
):
    """
    embeddings: List[np.ndarray] (128-d FaceNet)
    """

    if not embeddings:
        print("No faces detected")
        return

    points = []

    for emb in embeddings:
        if emb is None:
            continue

        points.append(
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=emb.tolist(),
                payload={
                    "event_id": event_id,
                    "event_uuid": uuid_str,
                    "image_path": image_path,
                    "type": "face"
                }
            )
        )

    if not points:
        return

    qdrant.upsert(
        collection_name=FACE_COLLECTION,
        points=points
    )

    print(f"Stored {len(points)} face embeddings for event {event_id}")


# =========================
# 📄 FILE TEXT EMBEDDINGS
# =========================
def store_file_embeddings(
    event_id: int,
    uuid_str: str,
    embeddings: list,
    chunks: list,
    file_path: str
):
    if not embeddings or not chunks:
        return

    points = []

    for i, emb in enumerate(embeddings):
        if emb is None or i >= len(chunks):
            continue

        points.append(
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=emb.tolist(),
                payload={
                    "event_id": event_id,
                    "event_uuid": uuid_str,
                    "chunk_index": i,
                    "text": chunks[i],
                    "file_path": file_path,
                    "type": "file_text"
                }
            )
        )

    if not points:
        return

    qdrant.upsert(
        collection_name=FILE_COLLECTION,
        points=points
    )

    print(f"Stored {len(points)} file text chunks for event {event_id}")
# =========================
# 📝 EVENT METADATA (TITLE + DESCRIPTION)
# =========================
def store_event_metadata(
    event_id: int,
    uuid_str: str,
    embedding,
    title: str,
    description: str
):
    if embedding is None:
        return

    qdrant.upsert(
        collection_name=EVENT_METADATA_COLLECTION,
        points=[
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding.tolist(),
                payload={
                    "event_id": event_id,
                    "event_uuid": uuid_str,
                    "title": title,
                    "description": description,
                    "type": "event_metadata"
                }
            )
        ]
    )

    print(f"Stored event metadata embedding for event {event_id}")