from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser, JSONParser
from django.core.files.storage import default_storage
import os

from ai.search.pipeline import (
    search_by_image,
    search_by_text,
    search_by_file_name,
    search_by_event_name,
    search_by_date
)


class ImageSearchAPIView(APIView):
    """
    AI Image Search ONLY
    - CLIP (semantic)
    - YOLO (decision)
    - Face Embedder (if person exists)
    """

    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        image = request.FILES.get("image")

        if not image:
            return Response(
                {"error": "Image is required"},
                status=400
            )

        # =========================
        # 💾 Save temp image
        # =========================
        temp_path = default_storage.save(
            f"tmp/search_{image.name}",
            image
        )
        image_path = default_storage.path(temp_path)

        try:
            # =========================
            # 🧠 AI search pipeline
            # =========================
            results = search_by_image(image_path)

            return Response(
                {
                    "count": len(results),
                    "results": results
                },
                status=200
            )

        except Exception as e:
            # =========================
            # ❌ Safe error handling
            # =========================
            print(f"[ImageSearchAPIView] Error: {e}")

            return Response(
                {
                    "error": "Image search failed",
                    "details": str(e)
                },
                status=500
            )

        finally:
            # =========================
            # 🧹 Cleanup temp file
            # =========================
            try:
                if default_storage.exists(temp_path):
                    default_storage.delete(temp_path)
            except Exception as cleanup_error:
                print(
                    f"[ImageSearchAPIView] Cleanup failed: {cleanup_error}"
                )


class TextSearchAPIView(APIView):
    """
    AI Text Search - searches by text query using CLIP embeddings
    """
    parser_classes = [JSONParser]

    def post(self, request):
        query = request.data.get("query")

        if not query:
            return Response(
                {"error": "Query is required"},
                status=400
            )

        try:
            print(f"[TextSearchAPIView] Text search query: {query}")
            results = search_by_text(query)
            print(f"[TextSearchAPIView] Results count: {len(results)}")

            return Response(
                {
                    "count": len(results),
                    "results": results
                },
                status=200
            )

        except Exception as e:
            print(f"[TextSearchAPIView] Error: {e}")
            return Response(
                {
                    "error": "Text search failed",
                    "details": str(e)
                },
                status=500
            )


class FileNameSearchAPIView(APIView):
    """
    AI File Name Search - searches by file name using CLIP embeddings
    """
    parser_classes = [JSONParser]

    def post(self, request):
        query = request.data.get("query")

        if not query:
            return Response(
                {"error": "Query is required"},
                status=400
            )

        try:
            print(f"[FileNameSearchAPIView] File name search query: {query}")
            results = search_by_file_name(query)
            print(f"[FileNameSearchAPIView] Results count: {len(results)}")

            return Response(
                {
                    "count": len(results),
                    "results": results
                },
                status=200
            )

        except Exception as e:
            print(f"[FileNameSearchAPIView] Error: {e}")
            return Response(
                {
                    "error": "File name search failed",
                    "details": str(e)
                },
                status=500
            )


class EventNameSearchAPIView(APIView):
    """
    AI Event Name Search - searches by event name using CLIP embeddings
    """
    parser_classes = [JSONParser]

    def post(self, request):
        query = request.data.get("query")

        if not query:
            return Response(
                {"error": "Query is required"},
                status=400
            )

        try:
            print(f"[EventNameSearchAPIView] Event name search query: {query}")
            results = search_by_event_name(query)
            print(f"[EventNameSearchAPIView] Results count: {len(results)}")

            return Response(
                {
                    "count": len(results),
                    "results": results
                },
                status=200
            )

        except Exception as e:
            print(f"[EventNameSearchAPIView] Error: {e}")
            return Response(
                {
                    "error": "Event name search failed",
                    "details": str(e)
                },
                status=500
            )


class DateSearchAPIView(APIView):
    """
    AI Date Search - searches by date using CLIP embeddings
    """
    parser_classes = [JSONParser]

    def post(self, request):
        query = request.data.get("query")

        if not query:
            return Response(
                {"error": "Query is required"},
                status=400
            )

        try:
            print(f"[DateSearchAPIView] Date search query: {query}")
            results = search_by_date(query)
            print(f"[DateSearchAPIView] Results count: {len(results)}")

            return Response(
                {
                    "count": len(results),
                    "results": results
                },
                status=200
            )

        except Exception as e:
            print(f"[DateSearchAPIView] Error: {e}")
            return Response(
                {
                    "error": "Date search failed",
                    "details": str(e)
                },
                status=500
            )