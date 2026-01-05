from ai.text.extractors import extract_text
from ai.text.chunking import chunk_text
from ai.loader import AILoader
from ai.vector_db.store import store_file_embeddings
from files.models import File


def process_event_file(event_id: int, uuid_str: str, file_path: str):
    """
    Process event file: extract text and save to database for literal keyword search.
    Text extraction MUST happen during upload, NOT during search.
    """
    print(f"[FILE PIPELINE] Processing file for event {event_id}: {file_path}")
    
    # 1️⃣ Extract text from file (MANDATORY - happens during upload)
    try:
        text = extract_text(file_path)
        if not text or not text.strip():
            print(f"[FILE PIPELINE] ⚠️ No text extracted from file: {file_path}")
            # Still try to find and update the file object to mark that extraction was attempted
            _update_file_extracted_text(event_id, file_path, "")
            return
        print(f"[FILE PIPELINE] ✅ Extracted {len(text)} characters from file")
    except Exception as e:
        print(f"[FILE PIPELINE] ❌ Error extracting text from {file_path}: {e}")
        _update_file_extracted_text(event_id, file_path, "")
        return

    # 2️⃣ Save extracted text to File model for literal keyword search (MANDATORY)
    _update_file_extracted_text(event_id, file_path, text)

    # 3️⃣ Continue with chunking and embeddings (for other features, not for literal search)
    try:
        chunks = chunk_text(text)
        text_encoder = AILoader.get_text_encoder()
        embeddings = [
            text_encoder.encode_text(chunk)
            for chunk in chunks
        ]
        store_file_embeddings(event_id, uuid_str, embeddings, chunks, file_path)
        print(f"[FILE PIPELINE] 📄 Stored {len(chunks)} text chunks for event {event_id}")
    except Exception as e:
        print(f"[FILE PIPELINE] ⚠️ Error in chunking/embeddings (non-critical): {e}")


def _update_file_extracted_text(event_id: int, file_path: str, text: str):
    """
    Helper function to update extracted_text field in File model.
    Tries multiple methods to find the correct file object.
    """
    try:
        import os
        filename = os.path.basename(file_path)
        
        # Method 1: Try to find file by matching filename in the file path
        file_obj = File.objects.filter(event_id=event_id).filter(
            file__icontains=filename
        ).order_by('-uploaded_at').first()
        
        # Method 2: Fallback - get the most recently uploaded file for this event
        if not file_obj:
            file_obj = File.objects.filter(event_id=event_id).order_by('-uploaded_at').first()
        
        # Method 3: Try matching by full path (in case file path contains the full relative path)
        if not file_obj:
            # Extract just the filename without path
            simple_filename = filename
            file_obj = File.objects.filter(
                event_id=event_id,
                file__endswith=simple_filename
            ).order_by('-uploaded_at').first()
        
        if file_obj:
            file_obj.extracted_text = text
            file_obj.save()
            print(f"[FILE PIPELINE] 💾 Saved extracted text to File model (ID: {file_obj.id}) for event {event_id}")
            print(f"[FILE PIPELINE]    Text length: {len(text)} characters")
        else:
            print(f"[FILE PIPELINE] ⚠️ Could not find File object for event {event_id}, path: {file_path}")
            print(f"[FILE PIPELINE]    Attempted to match filename: {filename}")
            # List available files for debugging
            available_files = File.objects.filter(event_id=event_id).values_list('file', flat=True)
            print(f"[FILE PIPELINE]    Available files for this event: {list(available_files)}")
    except Exception as e:
        print(f"[FILE PIPELINE] ❌ Failed to save extracted text to File model: {e}")
        import traceback
        traceback.print_exc()
