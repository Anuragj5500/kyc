import cv2
import numpy as np
from deepface import DeepFace
from skimage.feature import local_binary_pattern

class KYCFaceEngine:
    def __init__(self):
        # ArcFace is the gold standard for age-invariant recognition
        self.model_name = "ArcFace"
        self.detector = "retinaface" # Best for low-quality ID photos
        
    def _get_texture_histogram(self, face_img):
        """Extracts the LBP texture fingerprint from a cropped face."""
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        # Parameters for LBP: 8 points in a circle of radius 3
        lbp = local_binary_pattern(gray, P=24, R=3, method="uniform")
        (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, 27), range=(0, 26))
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-7)
        return hist

    def verify_identity(self, img1_path, img2_path):
        """
        Combines Geometric (ArcFace) and Texture (LBP) analysis.
        """
        try:
            # 1. Geometric Verification (ArcFace)
            # This ignores skin texture and looks at facial 'angles'
            result = DeepFace.verify(
                img1_path=img1_path,
                img2_path=img2_path,
                model_name=self.model_name,
                detector_backend=self.detector,
                distance_metric="cosine",
                align=True
            )
            
            geo_distance = result["distance"] # Lower is better
            is_geo_match = result["verified"]

            # 2. Texture Analysis (LBP)
            # Helps verify if the 'biological' skin pattern matches
            img1 = cv2.imread(img1_path)
            img2 = cv2.imread(img2_path)
            
            tex_hist1 = self._get_texture_histogram(img1)
            tex_hist2 = self._get_texture_histogram(img2)
            
            # Chi-Squared distance for texture comparison
            tex_distance = 0.5 * np.sum(((tex_hist1 - tex_hist2) ** 2) / (tex_hist1 + tex_hist2 + 1e-7))

            # 3. Hybrid Scoring
            # For age gaps, we give Geometry 80% weight and Texture 20%
            # Normalizing distances (typical threshold for ArcFace is 0.68)
            final_confidence = (1 - geo_distance) * 0.8 + (1 - tex_distance) * 0.2
            
            # Thresholding for age-invariant match
            verified = final_confidence > 0.65 

            return {
                "verified": bool(verified),
                "confidence_score": round(final_confidence * 100, 2),
                "geometry_match": is_geo_match,
                "texture_similarity": round((1 - tex_distance) * 100, 2)
            }

        except Exception as e:
            return {"error": str(e)}

# --- Usage Example ---
# engine = KYCFaceEngine()
# result = engine.verify_identity("old_id.jpg", "live_selfie.jpg")
# print(f"Match: {result['verified']} | Confidence: {result['confidence_score']}%")