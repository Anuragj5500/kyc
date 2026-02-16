import cv2
import numpy as np
try:
    from rembg import remove
except ImportError:
    remove = None
    print("Warning: rembg not installed or corrupted. Segmentation will be disabled.")

from PIL import Image
import io

class SegmentationEngine:
    """
    Handles background removal and document extraction using AI segmentation.
    """
    
    def __init__(self):
        pass

    def remove_background(self, image_path: str) -> np.ndarray:
        """
        Uses U2-Net (via rembg) to remove background.
        Returns the image with background removed (black/transparent).
        """
        try:
            # Load with OpenCV
            img = cv2.imread(image_path)
            if img is None:
                return None
                
            # Convert to RGB (rembg expects RGB)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Remove background
            output = remove(img_rgb)
            
            # Convert back to BGR for OpenCV compatibility
            img_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
            
            return img_bgr
        except Exception as e:
            print(f"Segmentation failed: {e}")
            return cv2.imread(image_path) # Fallback to original

    def extract_card_content(self, image: np.ndarray) -> np.ndarray:
        """
        Crops the image to the bounding box of the segmented content.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        coords = cv2.findNonZero(thresh)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            return image[y:y+h, x:x+w]
        return image