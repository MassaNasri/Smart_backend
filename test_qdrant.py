from qdrant_client import QdrantClient

# نفس الإعدادات التي تستخدمينها في مشروعك
client = QdrantClient(url="http://localhost:6333")

count = client.count(collection_name="events_multimodal")
print("Count =", count)
