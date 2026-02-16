import numpy as np
import cv2
from typing import Dict, Any
from skimage.measure import shannon_entropy
from src.core.config import AppConfig

class QualityGate:
    """
    Advanced IQA (Image Quality Assessment).
    """
    
    def __init__(self):
        self.min_resolution = AppConfig.MIN_FACE_SIZE
        
    def check_quality(self, image: np.ndarray) -> Dict[str, Any]:
        reasons = []
        passed = True
        score = 100.0
        
        if image is None:
            return {'passed': False, 'score': 0.0, 'reasons': ['Image is None']}
            
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Resolution
        if h < self.min_resolution or w < self.min_resolution:
            reasons.append(f"Low Resolution: {w}x{h}")
            passed = False
            score -= 20

        # 2. Blur (Laplacian Variance)
        blur_val = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_val < 50:
            reasons.append(f"Blurry (Var: {blur_val:.1f})")
            passed = False
            score -= 30
            
        # 3. Brightness
        mean_brightness = np.mean(gray)
        if mean_brightness < 30 or mean_brightness > 220:
            reasons.append("Poor Lighting")
            score -= 10

        # 4. Entropy (Information Content)
        # Low entropy = washed out or flat image
        entropy = shannon_entropy(gray)
        if entropy < 4.0:
            reasons.append(f"Low Detail/Entropy ({entropy:.2f})")
            score -= 10
            
        # 5. Signal-to-Noise Ratio (Simple Estimate)
        mean_signal = np.mean(gray)
        std_noise = np.std(gray)
        snr = mean_signal / std_noise if std_noise > 0 else 0
        
        return {
            'passed': passed,
            'quality_score': max(0.0, score),
            'metrics': {
                'blur': blur_val,
                'brightness': mean_brightness,
                'entropy': entropy,
                'snr': snr
            },
            'reasons': reasons
        }