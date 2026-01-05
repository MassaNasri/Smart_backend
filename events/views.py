import os
try:
    import magic
except ImportError:
    magic = None
from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.generics import ListAPIView, RetrieveAPIView
from rest_framework.parsers import MultiPartParser, FormParser, JSONParser

from .models import Event
from .serializers import EventSerializer
from files.models import File

# AI pipelines
from ai.pipelines.image_pipeline import process_event_image
from ai.pipelines.file_pipeline import process_event_file
from ai.pipelines.metadata_pipeline import process_event_metadata
from ai.search.pipeline import (
    search_by_text,
    search_by_image,
    search_by_file_name,
    search_by_event_name,
    search_by_date
)

# Constants for validation
MAX_IMAGE_SIZE_MB = 10
MAX_DOC_SIZE_MB = 20
ALLOWED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp']
ALLOWED_DOC_TYPES = ['application/pdf', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'text/plain']


class EventCreateAPIView(APIView):
    parser_classes = [MultiPartParser, FormParser]

    def post(self, request, *args, **kwargs):
        # --------------------------------------------------
        # 1️⃣ Validate and Create Event
        # --------------------------------------------------
        serializer = EventSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        event = serializer.save()

        # Process Event Metadata for Search (Title + Description)
        try:
            process_event_metadata(event.id, str(event.uuid), event.title, event.description)
        except Exception as e:
            print(f"❌ Metadata indexing failed: {e}")

        # --------------------------------------------------
        # 2️⃣ Collect Files
        # --------------------------------------------------
        # Support multiple keys for flexibility, but prioritize 'files'
        files = request.FILES.getlist('files')
        
        # Legacy support / extra keys
        files += request.FILES.getlist('images')
        files += request.FILES.getlist('documents')
        
        # Single file keys
        if 'image' in request.FILES:
            files.append(request.FILES['image'])
        if 'file' in request.FILES:
            files.append(request.FILES['file'])
        if 'document' in request.FILES:
            files.append(request.FILES['document'])

        # --------------------------------------------------
        # 3️⃣ Process Files (Validate -> Save -> AI)
        # --------------------------------------------------
        created_files = []
        errors = []

        for f in files:
            # File Size Validation
            size_mb = f.size / (1024 * 1024)
            
            # MIME Type Validation
            try:
                # Read start of file to guess type
                mime_type = magic.from_buffer(f.read(2048), mime=True)
                f.seek(0) # Reset pointer
            except Exception:
                # Fallback to content_type from header if magic fails
                mime_type = f.content_type

            # Determine category
            file_category = 'document' # Default
            if mime_type.startswith('image/'):
                file_category = 'image'
                if size_mb > MAX_IMAGE_SIZE_MB:
                    errors.append(f"{f.name}: Image too large (Max {MAX_IMAGE_SIZE_MB}MB)")
                    continue
            else:
                if size_mb > MAX_DOC_SIZE_MB:
                    errors.append(f"{f.name}: File too large (Max {MAX_DOC_SIZE_MB}MB)")
                    continue

            # Save File Object
            try:
                file_obj = File.objects.create(
                    event=event,
                    file=f,
                    file_type=file_category
                )
                created_files.append(file_obj)
                
                # Trigger AI Pipeline
                file_path = file_obj.file.path
                if file_category == 'image':
                    process_event_image(event.id, str(event.uuid), file_path)
                else:
                    process_event_file(event.id, str(event.uuid), file_path)

            except Exception as e:
                print(f"❌ Error processing file {f.name}: {e}")
                errors.append(f"{f.name}: Processing failed")

        # --------------------------------------------------
        # 4️⃣ Response
        # --------------------------------------------------
        response_data = EventSerializer(event).data
        if errors:
            response_data['warnings'] = errors
            
        return Response(response_data, status=status.HTTP_201_CREATED)


class EventListAPIView(ListAPIView):
    queryset = Event.objects.all().order_by('-created_at')
    serializer_class = EventSerializer


class EventDetailAPIView(RetrieveAPIView):
    queryset = Event.objects.all()
    serializer_class = EventSerializer
    lookup_field = 'uuid'


class EventSearchAPIView(APIView):
    """
    Classical search ONLY (NO AI)
    """
    parser_classes = [JSONParser]

    def post(self, request):
        mode = request.data.get("mode")
        query = request.data.get("query")

        if not query:
            return Response(
                {"error": "Query is required"},
                status=status.HTTP_400_BAD_REQUEST
            )

        if mode == "text":
            results = search_by_text(query)

        elif mode == "file":
            results = search_by_file_name(query)

        elif mode == "event":
            results = search_by_event_name(query)

        elif mode == "date":
            results = search_by_date(query)

        else:
            return Response(
                {"error": "Invalid classical search mode"},
                status=status.HTTP_400_BAD_REQUEST
            )

        return Response(results, status=status.HTTP_200_OK)