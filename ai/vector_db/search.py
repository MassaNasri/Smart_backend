from .qdrant_client import qdrant

# =========================
# 📦 COLLECTION NAMES
# =========================
CLIP_COLLECTION = "clip_images"
FACE_COLLECTION = "faces"


# =========================
# 🔍 GENERIC VECTOR SEARCH
# =========================
def vector_search(
    vector,
    limit=10,
    collection=CLIP_COLLECTION,
    filters=None
):
    """
    Unified vector search supporting:
    - CLIP image/text embeddings
    - Face embeddings
    - Optional metadata filters

    Returns:
        List[ScoredPoint]  (Qdrant objects with .score and .payload)
    """

    search_kwargs = {
        "collection_name": collection,
        "query_vector": vector,
        "limit": limit,
        "with_payload": True,
        "with_vectors": False,   # مهم: لا نحتاج vectors
    }

    if filters:
        search_kwargs["query_filter"] = filters

    # =========================
    # 🟢 Qdrant modern client
    # =========================
    if hasattr(qdrant, "search"):
        results = qdrant.search(**search_kwargs)
        return results or []

    # =========================
    # 🟡 Very old qdrant fallback
    # =========================
    if hasattr(qdrant, "search_points"):
        results = qdrant.search_points(
            collection_name=collection,
            query_vector=vector,
            limit=limit,
            with_payload=True
        )
        return results or []

    # =========================
    # ❌ Unsupported client
    # =========================
    raise RuntimeError(
        "Qdrant client has no compatible search method. "
        "Check qdrant-client version."
    )