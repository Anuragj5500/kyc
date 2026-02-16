import pytesseract
import cv2
import re
from typing import Dict, Any

class OCREngine:
    """
    Extracts text from documents and performs cross-verification.
    """
    
    def __init__(self):
        # Set tesseract path if not in PATH, e.g.:
        # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        pass

    def extract_text(self, image: Any) -> str:
        """
        Raw text extraction.
        """
        if isinstance(image, str):
            image = cv2.imread(image)
            
        # Preprocessing for OCR
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        
        text = pytesseract.image_to_string(gray, lang='eng+hin') # Added Hindi for Indian IDs
        return text

    def cross_verify(self, extracted_text: str, user_data: Dict) -> Dict:
        """
        Compares extracted OCR text against provided user data (e.g., input JSON).
        """
        results = {
            'ocr_match': False,
            'matches': [],
            'raw_text_snippet': extracted_text[:100].replace('\n', ' ')
        }
        
        # Normalize text
        clean_text = extracted_text.lower()
        
        # Check Name
        if 'name' in user_data:
            target_name = user_data['name'].lower()
            if target_name in clean_text:
                results['matches'].append('name_exact_match')
                results['ocr_match'] = True
            else:
                # fuzzy match logic could go here
                pass
                
        # Check DOB (Simple Regex for DD/MM/YYYY)
        dob_pattern = r'\d{2}[-/]\d{2}[-/]\d{4}'
        found_dates = re.findall(dob_pattern, clean_text)
        if 'dob' in user_data and user_data['dob'] in found_dates:
             results['matches'].append('dob_match')
             results['ocr_match'] = True
             
        return results