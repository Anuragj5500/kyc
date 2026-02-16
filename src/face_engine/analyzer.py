from deepface import DeepFace
import cv2
import numpy as np
import os
from typing import List, Dict, Optional, Union
from src.face_engine.rotation_handler import RotationHandler
from src.face_engine.enhancement import ImageEnhancer
from src.face_engine.liveness import LivenessDetector
from src.core.config import AppConfig
from src.core.quality_gate import QualityGate
from src.face_engine.aging import AgeNormalizer

class FaceAnalyzer:
    def __init__(self, 
                 model_names: List[str] = None, 
                 detector_backend=None,
                 min_face_confidence=None,
                 match_threshold=None,
                 min_face_size=None,

                 max_face_area_ratio=None,
                 enable_rotation=True,
                 enable_enhancement=True,
                 age_invariant_mode: bool = False):
        """
        Initialize Enterprise FaceAnalyzer with modular components.
        """
        # Load from Config or Overrides
        self.model_names = model_names or AppConfig.RECOGNITION_MODELS
        self.detector_backend = detector_backend or AppConfig.DETECTOR_BACKEND
        self.min_face_confidence = min_face_confidence or AppConfig.MIN_FACE_CONFIDENCE
        self.match_threshold = match_threshold or AppConfig.MATCH_THRESHOLDS['default']
        
        # Flags
        self.enable_rotation = enable_rotation
        self.enable_enhancement = enable_enhancement
        self.age_invariant_mode = age_invariant_mode

        if self.age_invariant_mode:
            print("[FaceAnalyzer] 🟢 Age Invariant Mode ENABLED (Relaxed Thresholds)")
        
        # Initialize Sub-Components
        if self.enable_rotation:
            self.rotation_handler = RotationHandler(detector_backend=self.detector_backend)
            
        self.liveness_detector = LivenessDetector()
        self.quality_gate = QualityGate()
        self.enhancer = ImageEnhancer()
        
        # Phase 2: GAN Aging
        self.age_normalizer = None
        if AppConfig.ENABLE_GAN_AGING:
            self.age_normalizer = AgeNormalizer(target_age=AppConfig.GAN_TARGET_AGE)
        
        # Warmup Models
        self._warmup_models()

    def _warmup_models(self):
        print(f"[FaceAnalyzer] Initializing Council of Models: {self.model_names}")
        for model in self.model_names:
            try:
                # Lazy load helps startup, but we print init message
                pass 
            except Exception as e:
                print(f"[FaceAnalyzer] Warning: Model {model} init failed: {e}")

    def get_face_embeddings(self, img_path: str) -> List[Dict]:
        """
        Full Pipeline: Rotation -> Enhancement -> Detection -> Quality Check -> Embedding -> Liveness
        """
        results = []
        
        # 1. Rotation Check
        best_image_path = img_path
        rotation_angle = 0
        
        if self.enable_rotation and hasattr(self, 'rotation_handler'):
            try:
                rot_info = self.rotation_handler.find_best_rotation(img_path)
                best_image_path = rot_info['best_image_path']
                rotation_angle = rot_info.get('best_angle', 0)
            except Exception as e:
                print(f"Rotation handler failed: {e}")
            
        try:
            # 2. Load Image
            raw_img = cv2.imread(best_image_path)
            if raw_img is None:
                return []

            # 3. Enhancement (Pre-Processing)
            processed_img = raw_img
            if self.enable_enhancement:
                processed_img = self.enhancer.apply_clahe(raw_img)

            # 3.5 Phase 2: GAN Age Normalization (Optional)
            if self.age_normalizer:
                processed_img = self.age_normalizer.normalize_age(processed_img)

            # 4. Detection
            try:
                detected_faces = DeepFace.extract_faces(
                    img_path=processed_img,
                    detector_backend=self.detector_backend,
                    enforce_detection=False,
                    align=True
                )
            except ValueError:
                print("DEBUG: DeepFace raised ValueError")
                return []
            
            with open("debug_analyzer.log", "a") as f:
                f.write(f"DEBUG: Detected {len(detected_faces)} faces\n")

            for face_obj in detected_faces:
                with open("debug_analyzer.log", "a") as f:
                    f.write(f"DEBUG: face_obj keys: {list(face_obj.keys())}\n")
                    f.write(f"DEBUG: face_obj raw confidence: {face_obj.get('confidence')}\n")

                confidence = face_obj.get('confidence', 0)
                
                # 5. Quality Gate (Pre-Embedding)
                with open("debug_analyzer.log", "a") as f:
                    f.write(f"DEBUG: Face detected with confidence {confidence}\n")
                if confidence < self.min_face_confidence:
                    with open("debug_analyzer.log", "a") as f:
                        f.write(f"DEBUG: Face skipped due to low confidence {confidence} < {self.min_face_confidence}\n")
                    continue
                    
                aligned_face = face_obj['face']
                # DeepFace returns normalized floats (0-1) sometimes. Convert to uint8 for quality check
                if aligned_face.max() <= 1.0:
                    face_uint8 = (aligned_face * 255).astype(np.uint8)
                else:
                    face_uint8 = aligned_face.astype(np.uint8)

                q_result = self.quality_gate.check_quality(face_uint8)
                
                # We log quality issues but might still proceed if confidence is high enough
                if not q_result['passed']:
                    # print(f"    - Quality Warning: {q_result['reasons']}")
                    pass

                # 6. Liveness Check
                liveness_res = self.liveness_detector.check_liveness(face_uint8)

                # 7. Embedding Generation (Council of Models)
                embeddings_map = {}
                for model in self.model_names:
                    try:
                        reps = DeepFace.represent(
                            img_path=face_uint8,
                            model_name=model,
                            detector_backend='skip', 
                            align=False,
                            enforce_detection=False
                        )
                        if reps:
                            embeddings_map[model] = reps[0]['embedding']
                    except Exception:
                        pass
                
                if not embeddings_map:
                    print("DEBUG: No embeddings generated")
                    continue
                    
                print("DEBUG: Face added to results")
                results.append({
                    'embeddings': embeddings_map,
                    'box': face_obj.get('facial_area', {}),
                    'confidence': confidence,
                    'rotation_angle': rotation_angle,
                    'liveness': liveness_res, # New detailed liveness
                    'liveness_score': liveness_res['score'], # Backwards compatibility
                    'quality': q_result,
                    'source_path': img_path,
                    'quality_score': confidence # Backwards compatibility
                })
                
        except Exception as e:
            print(f"Pipeline Error {img_path}: {e}")
            
        return results

    def verify_embeddings(self, emb1_dict: Dict, emb2_dict: Dict) -> Dict:
        """
        Consensus Verification Strategy.
        """
        votes = []
        scores = []
        details = {}
        
        common_models = set(emb1_dict.keys()) & set(emb2_dict.keys())
        
        for model in common_models:
            v1 = np.array(emb1_dict[model])
            v2 = np.array(emb2_dict[model])
            
            # Cosine Distance
            denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
            similarity = np.dot(v1, v2) / denom if denom > 0 else 0
            distance = 1 - similarity
            
            if self.age_invariant_mode:
                # Use relaxed thresholds for age gaps
                threshold = AppConfig.AGE_INVARIANT_THRESHOLDS.get(model, AppConfig.AGE_INVARIANT_THRESHOLDS['default'])
            else:
                # Use strict thresholds
                threshold = AppConfig.MATCH_THRESHOLDS.get(model, AppConfig.MATCH_THRESHOLDS['default'])
            
            is_match = distance < threshold
            
            votes.append(is_match)
            scores.append(distance)
            details[model] = {'distance': float(distance), 'verified': bool(is_match)}
            
        if not votes:
            return {'verified': False, 'score': 0, 'details': 'No common models'}
            
        # Consensus
        positive_votes = sum(votes)
        total_votes = len(votes)
        ratio = positive_votes / total_votes
        
        final_verdict = False
        if AppConfig.CONSENSUS_STRATEGY == 'strict_majority':
            final_verdict = ratio >= 0.51
        elif AppConfig.CONSENSUS_STRATEGY == 'unanimous':
            final_verdict = ratio == 1.0
        else:
            final_verdict = ratio >= 0.5
            
        avg_distance = sum(scores)/len(scores)
        
        return {
            'verified': final_verdict,
            'distance': float(avg_distance),
            'score': ratio * 100, 
            'similarity': 1 - avg_distance,
            'model_details': details,
            'vote_count': f"{positive_votes}/{total_votes}"
        }
    
    def cleanup(self):
        """Clean up temporary files"""
        if hasattr(self, 'rotation_handler'):
            self.rotation_handler.cleanup()
