from ai.loader import AILoader
from ai.vector_db.search import vector_search
from ai.search.formatter import format_results
from ai.vision.objects import detect_objects
from ai.vision.faces import extract_face_embedding
from django.db.models import Q
from datetime import datetime
import re
import unicodedata


# =========================
# 🎯 GLOBAL THRESHOLDS
# =========================
STRICT_THRESHOLD = 0.8          # images / faces (lowered for image search to work)
FILE_SEMANTIC_THRESHOLD = 0.70  # File semantic search threshold (≥ 0.70)


# =========================
# 🧠 SCORE HELPERS
# =========================
def _get_score(r):
    if isinstance(r, dict):
        return r.get("score", 0)
    return getattr(r, "score", 0)


def _filter_by_score(results, threshold):
    return [r for r in results if _get_score(r) >= threshold]


# =========================
# 📅 STRICT DATE DETECTION
# =========================
def _is_strict_date_query(query):
    """
    STRICT date detection - ONLY exact date formats.
    Supports: YYYY, YYYY-MM, YYYY-MM-DD, DD-MM-YYYY, DD/MM/YYYY
    """
    if not query:
        return False
    
    query = query.strip()
    
    # YYYY (4 digits)
    if re.match(r'^\d{4}$', query):
        return True
    
    # YYYY-MM (year-month)
    if re.match(r'^\d{4}-\d{2}$', query):
        return True
    
    # YYYY-MM-DD (full date)
    if re.match(r'^\d{4}-\d{2}-\d{2}$', query):
        return True
    
    # DD-MM-YYYY (full date)
    if re.match(r'^\d{2}-\d{2}-\d{4}$', query):
        return True
    
    # DD/MM/YYYY (full date)
    if re.match(r'^\d{2}/\d{2}/\d{4}$', query):
        return True
    
    return False


def _parse_strict_date(query):
    """
    STRICT date parsing - ONLY exact matches.
    Supports: YYYY-MM-DD, DD-MM-YYYY, DD/MM/YYYY
    Returns: {'year': int, 'month': int or None, 'date_obj': date or None}
    """
    if not query:
        return None
    
    query = query.strip()
    result = {'year': None, 'month': None, 'date_obj': None}
    
    # Try YYYY-MM-DD format
    if re.match(r'^\d{4}-\d{2}-\d{2}$', query):
        try:
            dt = datetime.strptime(query, '%Y-%m-%d')
            result['year'] = dt.year
            result['month'] = dt.month
            result['date_obj'] = dt.date()
            print(f"[SEARCH] Date parsing succeeded: '{query}' -> {result['date_obj']} (YYYY-MM-DD)")
            return result
        except Exception as e:
            print(f"[SEARCH] Date parsing failed for '{query}' (YYYY-MM-DD): {e}")
            return None
    
    # Try DD-MM-YYYY format
    if re.match(r'^\d{2}-\d{2}-\d{4}$', query):
        try:
            dt = datetime.strptime(query, '%d-%m-%Y')
            result['year'] = dt.year
            result['month'] = dt.month
            result['date_obj'] = dt.date()
            print(f"[SEARCH] Date parsing succeeded: '{query}' -> {result['date_obj']} (DD-MM-YYYY)")
            return result
        except Exception as e:
            print(f"[SEARCH] Date parsing failed for '{query}' (DD-MM-YYYY): {e}")
            return None
    
    # Try DD/MM/YYYY format
    if re.match(r'^\d{2}/\d{2}/\d{4}$', query):
        try:
            dt = datetime.strptime(query, '%d/%m/%Y')
            result['year'] = dt.year
            result['month'] = dt.month
            result['date_obj'] = dt.date()
            print(f"[SEARCH] Date parsing succeeded: '{query}' -> {result['date_obj']} (DD/MM/YYYY)")
            return result
        except Exception as e:
            print(f"[SEARCH] Date parsing failed for '{query}' (DD/MM/YYYY): {e}")
            return None
    
    # Try YYYY-MM format (year-month only)
    if re.match(r'^\d{4}-\d{2}$', query):
        try:
            dt = datetime.strptime(query, '%Y-%m')
            result['year'] = dt.year
            result['month'] = dt.month
            print(f"[SEARCH] Date parsing succeeded: '{query}' -> Year: {result['year']}, Month: {result['month']} (YYYY-MM)")
            return result
        except Exception as e:
            print(f"[SEARCH] Date parsing failed for '{query}' (YYYY-MM): {e}")
            return None
    
    # Try YYYY format (year only)
    if re.match(r'^\d{4}$', query):
        try:
            result['year'] = int(query)
            print(f"[SEARCH] Date parsing succeeded: '{query}' -> Year: {result['year']} (YYYY)")
            return result
        except Exception as e:
            print(f"[SEARCH] Date parsing failed for '{query}' (YYYY): {e}")
            return None
    
    print(f"[SEARCH] Date parsing failed: '{query}' does not match any supported date format")
    return None


# =========================
# 📝 TEXT NORMALIZATION & TOKEN MATCHING
# =========================
def _normalize_text(text):
    """
    Normalize text for consistent matching:
    - Lowercase
    - Trim spaces
    - Collapse multiple spaces
    - Strip punctuation safely (preserve names)
    - Normalize unicode
    """
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Normalize unicode (e.g., Arabic characters)
    text = unicodedata.normalize('NFKC', text)
    
    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Trim
    text = text.strip()
    
    return text


def _tokenize_text(text):
    """
    Split text into tokens (words).
    Filters out very short tokens (< 3 chars) to prevent false positives.
    """
    if not text:
        return []
    
    normalized = _normalize_text(text)
    
    # Split on whitespace and punctuation, but keep tokens
    tokens = re.findall(r'\b\w+\b', normalized)
    
    # Filter out very short tokens (prevent false positives)
    tokens = [t for t in tokens if len(t) >= 3]
    
    return tokens


def _tokens_match(query_tokens, target_tokens):
    """
    Check if query tokens match target tokens using prefix/in-order matching.
    
    Supports:
    - Prefix matching: "mohammad" matches "mohammad bin rashid"
    - Multi-token prefix: "mohammad bin" matches "mohammad bin rashid al maktoum"
    - In-order matching: query tokens appear in order within target
    
    Returns True if match found, False otherwise.
    """
    if not query_tokens or not target_tokens:
        return False
    
    # Check if query tokens are a prefix of target tokens
    if len(query_tokens) <= len(target_tokens):
        # Check prefix match
        prefix_match = all(
            target_tokens[i].startswith(query_tokens[i])
            for i in range(len(query_tokens))
        )
        if prefix_match:
            return True
    
    # Check in-order matching (query tokens appear in order within target)
    query_idx = 0
    for target_token in target_tokens:
        if query_idx < len(query_tokens):
            if target_token.startswith(query_tokens[query_idx]):
                query_idx += 1
    
    # All query tokens matched in order
    return query_idx == len(query_tokens)


def _text_matches_query(query, target_text):
    """
    Check if normalized query matches normalized target text using token-based matching.
    """
    if not query or not target_text:
        return False
    
    query_tokens = _tokenize_text(query)
    target_tokens = _tokenize_text(target_text)
    
    if not query_tokens:
        return False
    
    # If query is a single token, check if it's a prefix of any target token
    if len(query_tokens) == 1:
        query_token = query_tokens[0]
        return any(target_token.startswith(query_token) for target_token in target_tokens)
    
    # Multi-token matching
    return _tokens_match(query_tokens, target_tokens)


# =========================
# 🔍 STRICT KEYWORD-BASED SEARCH
# =========================
def _classic_structured_search(query_original, limit=100):
    """
    STRICT KEYWORD-BASED SEARCH (LITERAL MATCHING ONLY)
    
    Executes search in this EXACT order:
    1. Event Names (case-insensitive literal)
    2. Event Descriptions (case-insensitive literal)
    3. Event Dates (parse query as date - YYYY, YYYY-MM, YYYY-MM-DD)
    4. Event Locations (case-insensitive literal)
    5. Event Files (case-insensitive literal in extracted_text)
    
    Each step ADDS events to results (does NOT stop pipeline).
    All steps execute regardless of matches found.
    Returns list of results with source tracking.
    """
    from events.models import Event
    
    all_results = []
    
    # 1) SEARCH IN EVENT NAMES (with improved token-based matching)
    # First, use database-level icontains for initial filtering (fast)
    # Then apply token-based matching for prefix/in-order support
    initial_name_matches = Event.objects.filter(
        title__icontains=query_original
    )[:limit * 3]  # Get more candidates for token filtering
    
    name_matched_events = []
    for event in initial_name_matches:
        if event.title and _text_matches_query(query_original, event.title):
            name_matched_events.append(event)
            if len(name_matched_events) >= limit:
                break
    
    # If no matches with icontains, try broader search for prefix matching
    if not name_matched_events:
        # Get first token of query for prefix matching
        query_tokens = _tokenize_text(query_original)
        if query_tokens:
            first_token = query_tokens[0]
            # Search for events where title contains first token (broader search)
            prefix_matches = Event.objects.filter(
                title__icontains=first_token
            )[:limit * 2]
            
            for event in prefix_matches:
                if event.title and _text_matches_query(query_original, event.title):
                    name_matched_events.append(event)
                    if len(name_matched_events) >= limit:
                        break
    
    if name_matched_events:
        count = len(name_matched_events)
        for event in name_matched_events:
            all_results.append({
                "event_id": event.id,
                "event_uuid": str(event.uuid),
                "image_path": None,
                "file_path": None,
                "text": None,
                "source": "name",
                "score": 1.0,
            })
        print(f"[SEARCH] Name matches: {count} (token-based matching)")
    
    # 2) SEARCH IN EVENT DESCRIPTIONS (using SAME matching logic as names)
    seen_event_ids = {r["event_id"] for r in all_results}  # Avoid duplicates
    
    initial_desc_matches = Event.objects.filter(
        description__icontains=query_original
    ).exclude(description='').exclude(id__in=seen_event_ids)[:limit * 3]
    
    description_matched_events = []
    for event in initial_desc_matches:
        if event.description and _text_matches_query(query_original, event.description):
            description_matched_events.append(event)
            if len(description_matched_events) >= limit:
                break
    
    # If no matches with icontains, try prefix matching
    if not description_matched_events:
        query_tokens = _tokenize_text(query_original)
        if query_tokens:
            first_token = query_tokens[0]
            prefix_matches = Event.objects.filter(
                description__icontains=first_token
            ).exclude(description='').exclude(id__in=seen_event_ids)[:limit * 2]
            
            for event in prefix_matches:
                if event.description and _text_matches_query(query_original, event.description):
                    description_matched_events.append(event)
                    if len(description_matched_events) >= limit:
                        break
    
    if description_matched_events:
        count = len(description_matched_events)
        for event in description_matched_events:
            all_results.append({
                "event_id": event.id,
                "event_uuid": str(event.uuid),
                "image_path": None,
                "file_path": None,
                "text": None,
                "source": "description",
                "score": 0.9,
            })
        print(f"[SEARCH] Description matches: {count} (token-based matching)")
    
    # 3) SEARCH IN EVENT DATES
    # Attempt to parse the query as a date (supports YYYY-MM-DD, DD-MM-YYYY, DD/MM/YYYY)
    print(f"[SEARCH] Attempting date search for: '{query_original}'")
    date_info = _parse_strict_date(query_original)
    date_matches = None
    
    if date_info:
        # Date parsing succeeded - proceed with exact date comparison
        # Exact date match (any format that resulted in date_obj)
        if date_info.get('date_obj'):
            date_matches = Event.objects.filter(date=date_info['date_obj'])[:limit]
            if date_matches.exists():
                count = date_matches.count()
                for event in date_matches:
                    all_results.append({
                        "event_id": event.id,
                        "event_uuid": str(event.uuid),
                        "image_path": None,
                        "file_path": None,
                        "text": None,
                        "source": "date",
                        "score": 1.0,
                    })
                print(f"[SEARCH] Date matches: {count} events (exact date: {date_info['date_obj']})")
                date_matches = None  # Prevent further matches
        
        # Year + Month match (YYYY-MM or partial date)
        if date_matches is None and date_info.get('year') and date_info.get('month'):
            date_matches = Event.objects.filter(
                date__year=date_info['year'],
                date__month=date_info['month']
            )[:limit]
            if date_matches.exists():
                count = date_matches.count()
                for event in date_matches:
                    all_results.append({
                        "event_id": event.id,
                        "event_uuid": str(event.uuid),
                        "image_path": None,
                        "file_path": None,
                        "text": None,
                        "source": "date",
                        "score": 1.0,
                    })
                print(f"[SEARCH] Date matches: {count} events (year: {date_info['year']}, month: {date_info['month']})")
                date_matches = None  # Prevent further matches
        
        # Year-only match (YYYY)
        if date_matches is None and date_info.get('year') and not date_info.get('month'):
            date_matches = Event.objects.filter(date__year=date_info['year'])[:limit]
            if date_matches.exists():
                count = date_matches.count()
                for event in date_matches:
                    all_results.append({
                        "event_id": event.id,
                        "event_uuid": str(event.uuid),
                        "image_path": None,
                        "file_path": None,
                        "text": None,
                        "source": "date",
                        "score": 1.0,
                    })
                print(f"[SEARCH] Date matches: {count} events (year: {date_info['year']})")
    else:
        print(f"[SEARCH] Date search skipped: query '{query_original}' is not a valid date format")
    
    # 4) SEARCH IN EVENT LOCATIONS
    location_matches = Event.objects.filter(
        location__icontains=query_original
    ).exclude(location='')[:limit]
    if location_matches.exists():
        count = location_matches.count()
        for event in location_matches:
            all_results.append({
                "event_id": event.id,
                "event_uuid": str(event.uuid),
                "image_path": None,
                "file_path": None,
                "text": None,
                "source": "location",
                "score": 0.95,
            })
        print(f"[SEARCH] Location matches: {count}")
    
    # 5) SEARCH INSIDE EVENT FILES (STRICT LITERAL SEARCH)
    from files.models import File
    print(f"[SEARCH] Starting file keyword search for: '{query_original}'")
    
    # Count total files with extracted_text
    total_files_with_text = File.objects.exclude(extracted_text='').count()
    print(f"[SEARCH] Total files with extracted_text: {total_files_with_text}")
    
    # Perform literal keyword search in extracted_text
    matching_files = File.objects.filter(
        extracted_text__icontains=query_original
    ).exclude(extracted_text='').select_related('event')[:limit]
    
    if matching_files.exists():
        count = matching_files.count()
        matched_event_ids = set()
        for file_obj in matching_files:
            event = file_obj.event
            matched_event_ids.add(event.id)
            all_results.append({
                "event_id": event.id,
                "event_uuid": str(event.uuid),
                "image_path": None,
                "file_path": str(file_obj.file) if file_obj.file else None,
                "text": None,
                "source": "file_keyword",
                "score": 1.0,
            })
        print(f"[SEARCH] File keyword matches: {count} files matched")
        print(f"[SEARCH] Unique events matched via files: {len(matched_event_ids)}")
    else:
        print(f"[SEARCH] File keyword matches: 0 (no files contain the keyword '{query_original}')")
    
    return all_results


# =========================
# 🔍 MAIN TEXT SEARCH PIPELINE
# =========================
def search_by_text(query, limit=10):
    """
    STRICT KEYWORD-BASED TEXT SEARCH PIPELINE
    
    Executes search in this EXACT order:
    1. Event Names (case-insensitive literal)
    2. Event Descriptions (case-insensitive literal)
    3. Event Dates (parse query as date)
    4. Event Locations (case-insensitive literal)
    5. Event Files (case-insensitive literal in extracted_text)
    
    All steps execute regardless of matches found.
    Results are merged and deduplicated by event_id.
    Returns ALL unique matched events.
    """
    # Validate input
    if not query:
        return []
    
    query_original = query.strip()
    
    print(f"[SEARCH] =========================================")
    print(f"[SEARCH] Starting text search for: '{query_original}'")
    print(f"[SEARCH] =========================================")
    
    # Execute all search steps sequentially
    all_results = _classic_structured_search(query_original, limit=limit * 10)
    
    # Merge and deduplicate results by event_id
    event_map = {}
    
    for r in all_results:
        eid = r["event_id"]
        source = r.get("source", "unknown")
        
        if eid not in event_map:
            event_map[eid] = {
                "event_id": eid,
                "event_uuid": r["event_uuid"],
                "image_path": r.get("image_path"),
                "file_path": r.get("file_path"),
                "text": r.get("text"),
                "sources": [source],
            }
        else:
            # Event already exists - add source if not present
            if source not in event_map[eid]["sources"]:
                event_map[eid]["sources"].append(source)
    
    # Get final unique events
    final_results = list(event_map.values())
    
    # Count matches by source for logging
    name_count = sum(1 for r in final_results if "name" in r.get("sources", []))
    description_count = sum(1 for r in final_results if "description" in r.get("sources", []))
    date_count = sum(1 for r in final_results if "date" in r.get("sources", []))
    location_count = sum(1 for r in final_results if "location" in r.get("sources", []))
    file_keyword_count = sum(1 for r in final_results if "file_keyword" in r.get("sources", []))
    
    # Required logging
    print(f"[SEARCH] =========================================")
    print(f"[SEARCH] Name matches: {name_count}")
    print(f"[SEARCH] Description matches: {description_count}")
    print(f"[SEARCH] Date matches: {date_count}")
    print(f"[SEARCH] Location matches: {location_count}")
    print(f"[SEARCH] File keyword matches: {file_keyword_count}")
    print(f"[SEARCH] Final unique events: {len(final_results)}")
    print(f"[SEARCH] =========================================")
    
    return final_results


# =========================
# 🖼 IMAGE SEARCH (STRICT - DO NOT CHANGE)
# =========================
def search_by_image(image_path, limit=10):
    image_encoder = AILoader.get_image_encoder()
    clip_vector = image_encoder.encode_image(image_path)

    clip_results = vector_search(
        vector=clip_vector,
        limit=limit * 2,
        collection="clip_images"
    )

    clip_results = _filter_by_score(clip_results, STRICT_THRESHOLD)

    objects = detect_objects(image_path)
    has_person = any(o.get("label") == "person" for o in objects)

    if has_person:
        face_vector = extract_face_embedding(image_path)
        if face_vector is not None:
            face_results = vector_search(
                vector=face_vector,
                limit=limit * 2,
                collection="faces"
            )
            face_results = _filter_by_score(face_results, STRICT_THRESHOLD)
            return merge_results(clip_results, face_results)[:limit]

    return format_results(clip_results[:limit])


# =========================
# 🔗 IMAGE MERGE
# =========================
def merge_results(clip_results, face_results):
    def get_payload(r):
        if isinstance(r, dict):
            return r.get("payload", {}) or {}
        return getattr(r, "payload", {}) or {}

    def get_score(r):
        if isinstance(r, dict):
            return r.get("score", 0)
        return getattr(r, "score", 0)

    event_map = {}

    for r in clip_results:
        payload = get_payload(r)
        eid = payload.get("event_id")
        if eid:
            event_map[eid] = {
                "event_id": eid,
                "event_uuid": payload.get("event_uuid"),
                "score": get_score(r),
                "image_path": payload.get("image_path"),
                "file_path": None,
                "text": None,
            }

    for r in face_results:
        payload = get_payload(r)
        eid = payload.get("event_id")
        score = get_score(r)
        if eid in event_map:
            event_map[eid]["score"] = max(event_map[eid]["score"], score)
        else:
            event_map[eid] = {
                "event_id": eid,
                "event_uuid": payload.get("event_uuid"),
                "score": score,
                "image_path": payload.get("image_path"),
                "file_path": None,
                "text": None,
            }

    return list(event_map.values())


# =========================
# 🔍 LEGACY SEARCH FUNCTIONS (Redirect to main search)
# =========================
def search_by_file_name(query, limit=10):
    """Legacy function - redirects to main text search."""
    return search_by_text(query, limit)


def search_by_event_name(query, limit=10):
    """Legacy function - redirects to main text search."""
    return search_by_text(query, limit)


def search_by_date(query, limit=10):
    """Legacy function - redirects to main text search."""
    return search_by_text(query, limit)