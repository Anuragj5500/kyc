import numpy as np
import cv2
from typing import Dict, Any
from skimage.feature import local_binary_pattern
from deepface import DeepFace

class LivenessDetector:
    """
    Combines Active Liveness (Action Verification) & Advanced Passive Liveness (Anti-Spoofing).
    """

    # =========================================
    # 1. ACTIVE LIVENESS (Action Verification)
    # =========================================
    def check_active_liveness(self, image_path: str, required_action: str = "neutral") -> Dict[str, Any]:
        """
        Verifies if the face in the image is performing the required action.
        Useful for challenge-response scenarios (e.g., 'Please smile').
        
        Args:
            image_path: Path to the image file.
            required_action: 'smile', 'neutral', 'eyes_closed' (detection limited by model).
        """
        try:
            # Use DeepFace to analyze attributes (Emotion is a good proxy for actions like smiling)
            # enforce_detection=False allows it to run even if face detection is tricky
            obj = DeepFace.analyze(img_path=image_path, actions=['emotion'], enforce_detection=False)
            
            # DeepFace analyze returns a list of dicts or a dict
            if isinstance(obj, list):
                result = obj[0]
            else:
                result = obj
            
            emotion = result.get('dominant_emotion')
            confidence = result.get('emotion', {}).get(emotion, 0)
            
            passed = False
            
            # Logic to map actions to emotions
            if required_action == "smile":
                if emotion == "happy" and confidence > 50:
                    passed = True
            elif required_action == "neutral":
                # "Surprise" or "Fear" sometimes trigger on wide-eyed ID photos, so we can be lenient or strict
                if emotion in ["neutral", "surprise", "fear"]: 
                    passed = True
            
            return {
                'active_check_passed': passed,
                'action_requested': required_action,
                'detected_emotion': emotion,
                'confidence': confidence,
                'details': f"Action '{required_action}' vs Detected '{emotion}'"
            }
        except Exception as e:
            print(f"Active liveness error: {e}")
            return {
                'active_check_passed': False, 
                'error': str(e),
                'details': "Model analysis failed"
            }

    # =========================================
    # 2. PASSIVE LIVENESS (Texture/Frequency)
    # =========================================
    def check_liveness(self, face_img: np.ndarray) -> Dict[str, Any]:
        """
        Returns liveness score 0.0-1.0 (1.0 = Real).
        Analyzes Texture (LBP), Frequency (FFT), and Blurriness.
        """
        if face_img is None or face_img.size == 0:
            return {'score': 0.0, 'is_real': False}
            
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        
        # 1. Frequency Analysis (Blurriness check)
        blur_score = self._analyze_blurriness(gray)
        
        # 2. Texture Analysis (LBP for screen detection)
        texture_score = self._analyze_texture(gray)
        
        # 3. Moire/Frequency Pattern Detection (FFT)
        frequency_score = self._analyze_frequency(gray)
        
        # Weighted Score (heuristic weights)
        # Real faces: High blur score (sharp), High texture irregularity, Low frequency anomalies
        
        # Blurriness: < 100 is suspicious (too blurry)
        p_sharpness = min(blur_score / 500.0, 1.0) 
        
        # Texture: Real faces have complex texture (higher entropy/variance in LBP)
        # Screens are often too smooth or uniform. Heuristic normalization:
        p_texture = min(texture_score / 10.0, 1.0) 
        
        # Frequency: High peak energy outside center suggests Moire patterns (Screen)
        # Lower energy is better for Real
        p_frequency = 1.0 - min(frequency_score / 1000.0, 1.0)
        
        # Final Score Calculation
        final_score = (0.3 * p_sharpness) + (0.4 * p_texture) + (0.3 * p_frequency)
        
        is_real = final_score > 0.5
        
        return {
            'score': float(final_score),
            'is_real': is_real,
            'details': {
                'blur_var': float(blur_score),
                'texture_val': float(texture_score),
                'freq_energy': float(frequency_score),
                'p_sharp': float(p_sharpness),
                'p_texture': float(p_texture),
                'p_freq': float(p_frequency)
            }
        }

    def _analyze_blurriness(self, img_gray: np.ndarray) -> float:
        """
        Laplacian Variance: Higher is sharper.
        < 100 often indicates blur (potential replay or poor quality).
        """
        return cv2.Laplacian(img_gray, cv2.CV_64F).var()

    def _analyze_texture(self, img_gray: np.ndarray) -> float:
        """
        Local Binary Patterns (LBP) Histogram comparison.
        Returns the entropy of the LBP histogram as a measure of texture complexity.
        """
        radius = 1
        n_points = 8 * radius
        
        # Compute LBP
        lbp = local_binary_pattern(img_gray, n_points, radius, method='uniform')
        
        # Calculate histogram
        (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
        
        # Normalize histogram
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-7)
        
        # Calculate Entropy
        entropy = -np.sum(hist * np.log2(hist + 1e-7))
        return entropy

    def _analyze_frequency(self, img_gray: np.ndarray) -> float:
        """
        FFT to detect high-frequency periodic noise (Moire patterns).
        Returns mean magnitude energy indicative of artificial patterns.
        """
        f = np.fft.fft2(img_gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-7)
        
        # Calculate mean magnitude excluding the center (DC component)
        h, w = img_gray.shape
        cy, cx = h // 2, w // 2
        radius = 5
        mask = np.ones((h, w), np.uint8)
        cv2.circle(mask, (cx, cy), radius, 0, -1)
        
        mean_magnitude = np.mean(magnitude_spectrum[mask == 1])
        return mean_magnitude