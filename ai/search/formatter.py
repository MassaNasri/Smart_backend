def format_results(results):
    """
    Format search results for API response.
    Supports BOTH:
    - dict results (from newer qdrant-client)
    - ScoredPoint objects (older style)
    """

    formatted = []

    for r in results:

        # =========================
        # 🛡 Safe payload & score
        # =========================
        if isinstance(r, dict):
            payload = r.get("payload", {}) or {}
            score = r.get("score", 0)
        else:
            payload = getattr(r, "payload", {}) or {}
            score = getattr(r, "score", 0)

        if not payload:
            continue

        formatted.append({
            "score": round(score, 4),
            "event_id": payload.get("event_id"),
            "event_uuid": payload.get("event_uuid"),
            "image_path": payload.get("image_path"),
            "file_path": payload.get("file_path"),
            "text": payload.get("text"),
        })

    return formatted
