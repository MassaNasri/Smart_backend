from ai.loader import AILoader
from ai.vector_db.store import store_event_metadata


def process_event_metadata(event_id: int, uuid_str: str, title: str, description: str):
    text = f"{title}\n{description}"
    encoder = AILoader.get_text_encoder()
    embedding = encoder.encode_text(text)
    store_event_metadata(event_id, uuid_str, embedding, title, description)