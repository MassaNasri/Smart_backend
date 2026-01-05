from ai.vision.context import CLIPImageEncoder, CLIPTextEncoder
from ai.vision.objects import ObjectDetector
from ai.vision.faces import FaceEmbedder

class AILoader:
    _image_encoder = None
    _text_encoder = None
    _object_detector = None
    _face_embedder = None

    @classmethod
    def get_image_encoder(cls):
        if cls._image_encoder is None:
            print("⏳ Loading CLIP Image Encoder...")
            cls._image_encoder = CLIPImageEncoder()
            print("✅ CLIP Image Encoder loaded.")
        return cls._image_encoder

    @classmethod
    def get_text_encoder(cls):
        if cls._text_encoder is None:
            print("⏳ Loading CLIP Text Encoder...")
            cls._text_encoder = CLIPTextEncoder()
            print("✅ CLIP Text Encoder loaded.")
        return cls._text_encoder

    @classmethod
    def get_object_detector(cls):
        if cls._object_detector is None:
            print("⏳ Loading Object Detector...")
            cls._object_detector = ObjectDetector()
            print("✅ Object Detector loaded.")
        return cls._object_detector

    @classmethod
    def get_face_embedder(cls):
        if cls._face_embedder is None:
            print("⏳ Loading Face Embedder...")
            cls._face_embedder = FaceEmbedder()
            print("✅ Face Embedder loaded.")
        return cls._face_embedder
