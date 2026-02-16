import os
import shutil
from typing import List, Dict, Any
from src.core.data_structures import Applicant, Document
from src.document_processor.extractor import DocumentExtractor
from src.face_engine.analyzer import FaceAnalyzer
from src.face_engine.visualizer import ForensicVisualizer
from src.core.forensics_engine import ForensicsEngine
from src.core.iso_compliance import ISOChecker
from src.core.spectral_analysis import SpectralAnalyzer
from src.core.compliance_engine import ComplianceEngine

# NEW IMPORTS
from src.core.segmentation import SegmentationEngine
from src.core.ocr_engine import OCREngine

class VerificationEngine:
    def __init__(self, age_invariant_mode: bool = False):
        self.extractor = DocumentExtractor()
        # Initialize with strong ensemble
        self.analyzer = FaceAnalyzer(
            model_names=['ArcFace', 'Facenet512', 'GhostFaceNet'],
            enable_enhancement=True,
            age_invariant_mode=age_invariant_mode
        )
        self.visualizer = ForensicVisualizer()
        self.forensics = ForensicsEngine()
        self.spectral = SpectralAnalyzer()
        self.compliance = ComplianceEngine()
        
        # Initialize New Modules
        self.segmenter = SegmentationEngine()
        self.ocr = OCREngine()

    def process_applicant(self, applicant: Applicant) -> Dict[str, Any]:
        print(f"Processing Applicant: {applicant.role}") 
        
        # 1. OCR Data Extraction (from Primary Doc)
        ocr_data = {}
        if applicant.primary_docs:
            print("  - Running OCR on Primary Document...")
            # Assuming first primary doc is the ID
            try:
                # Extract text
                raw_text = self.ocr.extract_text(applicant.primary_docs[0].file_path)
                ocr_data = {'raw_text': raw_text}
                print(f"    - Extracted {len(raw_text)} chars of text")
            except Exception as e:
                print(f"    - OCR Failed: {e}")

        # 2. Extract Primary Embeddings
        primary_embeddings = []
        primary_faces_count = 0
        
        print(f"  - Processing {len(applicant.primary_docs)} primary documents...")
        for doc in applicant.primary_docs:
            print(f"    - Extracting from {doc.original_filename or doc.file_path}...")
            
            # Semantic Segmentation (Optional logging for now)
            try:
                # Just call it to log progress, we don't swap images yet to stay safe
                print(f"    - [Segmenter] Removing background for analysis...")
                _ = self.segmenter.remove_background(doc.file_path)
            except Exception as e:
                print(f"    - [Segmenter] Warning: {e}")

            for img_path in self.extractor.extract_images(doc.file_path):
                faces = self.analyzer.get_face_embeddings(img_path)
                primary_embeddings.extend(faces)
                primary_faces_count += len(faces)
                
                # We do NOT remove img_path yet as we need it for visualization

        print(f"  - Found {primary_faces_count} faces in primary documents.")

        if not primary_embeddings:
            print("  - WARNING: No faces found in primary documents. Cannot verify comparisons.")
        
        # 3. Process Comparison Documents
        comparison_results = []
        
        print(f"  - Processing {len(applicant.comparison_docs)} comparison documents...")
        for doc in applicant.comparison_docs:
            doc_result = {
                'document_class': doc.doc_class,
                'filename': doc.original_filename,
                'file_path': doc.file_path,
                'faces_found': 0,
                'is_match': False,
                'confidence': 0.0,
                'distance': 1.0,
                'rotation_angle': 0,
                'details': 'No faces found',
                'evidence_card': None,
                'ensemble_details': None,
                'forensics_report': None,
                'iso_quality_check': None,
                'deepfake_analysis': None,
                'active_liveness': None # New field
            }
            
            # Active Liveness Check (Integration point)
            try:
                 # Check active liveness only if needed, or always run it passively
                 active_res = self.analyzer.liveness_detector.check_active_liveness(doc.file_path, "neutral")
                 doc_result['active_liveness'] = active_res
            except Exception:
                 pass

            doc_faces = []
            try:
                for img_path in self.extractor.extract_images(doc.file_path):
                    faces = self.analyzer.get_face_embeddings(img_path)
                    doc_faces.extend(faces)
            except Exception as e:
                doc_result['details'] = f"Error processing document: {str(e)}"
            
            doc_result['faces_found'] = len(doc_faces)
            
            # Only compare if both primary and comparison document have faces
            if doc_faces and primary_embeddings:
                # Compare all pairs and find best match
                best_match = None
                best_score = -1.0
                best_p_face = None
                best_c_face = None

                for p_face in primary_embeddings:
                    for c_face in doc_faces:
                        # Use Analyzer to verify
                        result = self.analyzer.verify_embeddings(p_face['embeddings'], c_face['embeddings'])
                        
                        # Check if this is the best match so far
                        # We prioritize Verified status, then Score
                        score = result['score']
                        if result['verified'] and score > best_score:
                            best_score = score
                            best_match = result
                            best_p_face = p_face
                            best_c_face = c_face
                        elif not best_match and score > best_score:
                            # Keep track of best non-match just in case
                            best_score = score
                            best_match = result
                            best_p_face = p_face
                            best_c_face = c_face

                if best_match:
                    doc_result['is_match'] = bool(best_match['verified'])
                    doc_result['confidence'] = float(best_score)
                    doc_result['distance'] = float(best_match['distance'])
                    doc_result['rotation_angle'] = best_c_face.get('rotation_angle', 0)
                    doc_result['details'] = "Ensemble Verification Complete"
                    doc_result['ensemble_details'] = best_match.get('model_details')
                    
                    # --- ADVANCED ANALYSIS PIPELINE (Phase 3 Upgrade) ---
                    # 1. Digital Forensics (ELA)
                    forensic_data = self.forensics.analyze_image(best_c_face['source_path'])
                    # 2. Compliance & Bio-Quality (ISO 19794-5)
                    compliance_data = self.compliance.check_compliance(best_c_face['source_path'], best_c_face['box'])
                    # 3. Spectral Frequency Analysis (Deepfake)
                    spectral_data = self.spectral.check_gan_fingerprint(best_c_face['source_path'])

                    doc_result['forensics_report'] = {
                        'tamper_score': float(forensic_data.get('tamper_score', 0)),
                        'is_suspicious': bool(forensic_data.get('is_suspicious', False)),
                        'lighting_check': 'PASS' if forensic_data.get('sharpness', 0) > 50 else 'POOR_LIGHTING',
                        'glare_detected': bool(forensic_data.get('glare_ratio', 0) > 0.05)
                    }
                    doc_result['compliance_check'] = compliance_data
                    doc_result['deepfake_analysis'] = spectral_data
                    
                    if doc_result['forensics_report']['is_suspicious']:
                        print("    - ⚠️ WARNING: Potential digital forgery detected on ID document!")
                    
                    if spectral_data['deepfake_suspected']:
                        print(f"    - 🚨 CRITICAL: GAN/Deepfake fingerprint detected! ({spectral_data['reason']})")

                    # GENERATE FORENSIC EVIDENCE CARD (Updated with ELA, Compliance, Spectral)
                    if best_p_face and best_c_face:
                        evidence_path = self.visualizer.generate_evidence_card(
                            img1_path=best_p_face['source_path'],
                            img2_path=best_c_face['source_path'],
                            face1_box=best_p_face.get('box'),
                            face2_box=best_c_face.get('box'),
                            match_data=best_match,
                            applicant_id=f"{applicant.role}_{doc.original_filename}",
                            forensic_data=forensic_data,
                            compliance_data=compliance_data,
                            deepfake_data=spectral_data
                        )
                        doc_result['evidence_card'] = evidence_path
                        print(f"    - Generated Phase 3 Forensic Evidence: {evidence_path}")

                else:
                     doc_result['details'] = "Comparison failed (unknown error)"
            elif not doc_faces:
                # Don't skip, report as no faces found
                print(f"    - No human faces detected in {doc.doc_class}")
                doc_result['details'] = "No human faces detected"
                doc_result['is_match'] = False
            elif not primary_embeddings:
                doc_result['details'] = "No primary face available for comparison"
                doc_result['is_match'] = False

            comparison_results.append(doc_result)

        return {
            'role': applicant.role,
            'ocr_data': ocr_data, # Added OCR results
            'primary_faces_detected': primary_faces_count,
            'comparisons': comparison_results
        }
    
    def cleanup(self):
        """Clean up temporary files"""
        if hasattr(self, 'analyzer'):
            self.analyzer.cleanup()