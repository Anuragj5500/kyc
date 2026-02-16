import os
from typing import List, Dict

class AppConfig:
    DETECTOR_BACKEND = os.getenv("DETECTOR_BACKEND", "retinaface")
    MIN_FACE_CONFIDENCE = float(os.getenv("MIN_FACE_CONFIDENCE", "0.90"))
    MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "30"))
    MAX_FACE_AREA_RATIO = float(os.getenv("MAX_FACE_AREA_RATIO", "0.85"))
    
    RECOGNITION_MODELS: List[str] = [
        "ArcFace", 
        "Facenet512", 
        "GhostFaceNet"
    ]
    
    MATCH_THRESHOLDS: Dict[str, float] = {
        "ArcFace": 0.68,
        "Facenet512": 0.40,
        "GhostFaceNet": 0.65,
        "default": 0.60
    }

    AGE_INVARIANT_THRESHOLDS: Dict[str, float] = {
        "ArcFace": 0.75,
        "Facenet512": 0.50,
        "GhostFaceNet": 0.72,
        "default": 0.68
    }

    AGE_INVARIANT_MODE = False
    
    # GAN Aging Configuration (Phase 2)
    ENABLE_GAN_AGING = True # Disabled by default unless requested
    GAN_TARGET_AGE = 30
    GAN_MODEL_PATH = "models/aging_gan.pth"
    
    ENABLE_ENHANCEMENT = True
    ENABLE_ROTATION_CHECK = True
    ROTATION_ANGLES = [0, 90, 180, 270]
    
    ENABLE_ELA = True
    ENABLE_SPECTRAL = True
    DEEPFAKE_THRESHOLD = 0.60
    
    CONSENSUS_STRATEGY = "strict_majority"
