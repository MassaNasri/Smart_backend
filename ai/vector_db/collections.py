from qdrant_client.http import models
from .qdrant_client import qdrant


# =========================
# 📦 COLLECTION DEFINITIONS
# =========================
COLLECTIONS = {
    "clip_images": {
        "size": 512,
        "distance": models.Distance.COSINE
    },
    "faces": {
        "size": 128,   # FaceNet output = 128
        "distance": models.Distance.COSINE
    },
    "image_objects": {
        "size": 1,     # dummy vector
        "distance": models.Distance.COSINE
    },
    "file_texts": {
        "size": 512,
        "distance": models.Distance.COSINE
    },
    "event_metadata": {     # ✅ FIX: was missing
        "size": 512,
        "distance": models.Distance.COSINE
    }
}


# =========================
# 🧱 CREATE COLLECTIONS
# =========================
def create_collections(recreate: bool = False):
    """
    Create all required Qdrant collections.

    Args:
        recreate (bool): if True, drop & recreate collections (DEV ONLY)
    """

    existing = {c.name for c in qdrant.get_collections().collections}

    for name, cfg in COLLECTIONS.items():

        if name in existing:
            if recreate:
                qdrant.delete_collection(name)
                print(f"Collection deleted: {name}")
            else:
                print(f"Collection already exists: {name}")
                continue

        qdrant.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=cfg["size"],
                distance=cfg["distance"]
            )
        )

        print(f"Collection created: {name}")