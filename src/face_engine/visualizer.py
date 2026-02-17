import cv2
import numpy as np
import os
from datetime import datetime
from skimage.metrics import structural_similarity as ssim

class ForensicVisualizer:
    def __init__(self, output_dir="evidence_cards"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _generate_structural_heatmap(self, img1, img2, box1, box2):
        """
        Generates a Green/Red heatmap indicating facial similarity.
        Green = Strong Match (High Similarity)
        Red = Mismatch (Low Similarity / Structural Difference)
        """
        try:
            # 1. Crop Faces
            h1, w1 = img1.shape[:2]
            h2, w2 = img2.shape[:2]

            # Parse boxes (handle potential float/int issues)
            x1, y1, w_box1, h_box1 = int(box1['x']), int(box1['y']), int(box1['w']), int(box1['h'])
            x2, y2, w_box2, h_box2 = int(box2['x']), int(box2['y']), int(box2['w']), int(box2['h'])

            # Safety padding check
            face1 = img1[max(0, y1):min(h1, y1+h_box1), max(0, x1):min(w1, x1+w_box1)]
            face2 = img2[max(0, y2):min(h2, y2+h_box2), max(0, x2):min(w2, x2+w_box2)]

            if face1.size == 0 or face2.size == 0:
                return None, 0.0

            # 2. Align Dimensions (Resize Face 2 to match Face 1)
            # SSIM requires identical dimensions.
            face2_resized = cv2.resize(face2, (face1.shape[1], face1.shape[0]))

            # 3. Convert to Grayscale for Structure Analysis
            gray1 = cv2.cvtColor(face1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(face2_resized, cv2.COLOR_BGR2GRAY)

            # 4. Compute Structural Similarity (SSIM)
            # "diff" is the difference image (0.0 to 1.0), where 1.0 is identical
            score, diff = ssim(gray1, gray2, full=True)

            # 5. Create the Heatmap (Green/Red)
            # diff is float 0-1. 1.0 = Match, 0.0 = Mismatch.
            # We want: 1.0 -> Green, 0.0 -> Red
            
            # Normalize diff to 0-255
            diff_norm = (diff * 255).astype("uint8")

            # Create a specialized colormap
            # We treat 'diff_norm' as the "Match Score". High = Green. Low = Red.
            heatmap = np.zeros((face1.shape[0], face1.shape[1], 3), dtype=np.uint8)
            
            # Channel 1: Green (Match strength)
            heatmap[:, :, 1] = diff_norm 
            
            # Channel 2: Red (Mismatch strength = Inverse of match)
            heatmap[:, :, 2] = 255 - diff_norm
            
            # Channel 0: Blue (Zero to keep colors pure)
            heatmap[:, :, 0] = 0

            # 6. Blend Heatmap with Original (Face 2) for context
            # Resize heatmap back to Face 2's original size for overlay
            heatmap_resized = cv2.resize(heatmap, (face2.shape[1], face2.shape[0]))
            
            # Weighted add: 60% original image + 40% heatmap
            overlay = cv2.addWeighted(face2, 0.7, heatmap_resized, 0.3, 0)

            return overlay, score

        except Exception as e:
            print(f"Heatmap generation failed: {e}")
            return None, 0.0

    def generate_evidence_card(self, 
                             img1_path: str, 
                             img2_path: str, 
                             face1_box: dict, 
                             face2_box: dict, 
                             match_data: dict, 
                             applicant_id: str,
                             forensic_data: dict = None,
                             compliance_data: dict = None,
                             deepfake_data: dict = None) -> str:
        """
        Generates a side-by-side evidence card with visual annotations, XAI Heatmaps, ELA, and Compliance.
        """
        # Load images
        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)
        
        if img1 is None or img2 is None:
            return None

        # --- 0. GENERATE XAI HEATMAP ---
        # We do this before resizing the main images so we have full resolution
        xai_overlay, xai_score = self._generate_structural_heatmap(img1, img2, face1_box, face2_box)
            
        # 1. Resize for display (maintain aspect ratio, fix height)
        target_h = 450
        
        def resize_to_h(img, h):
            ratio = h / img.shape[0]
            w = int(img.shape[1] * ratio)
            return cv2.resize(img, (w, h)), ratio
            
        img1_disp, ratio1 = resize_to_h(img1, target_h)
        img2_disp, ratio2 = resize_to_h(img2, target_h)
        
        # 2. Draw Bounding Boxes
        color = (0, 255, 0) if match_data.get('verified') else (0, 0, 255)
        
        if face1_box:
            x, y, w, h = int(face1_box['x']*ratio1), int(face1_box['y']*ratio1), int(face1_box['w']*ratio1), int(face1_box['h']*ratio1)
            cv2.rectangle(img1_disp, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img1_disp, "Primary ID", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if face2_box:
            x, y, w, h = int(face2_box['x']*ratio2), int(face2_box['y']*ratio2), int(face2_box['w']*ratio2), int(face2_box['h']*ratio2)
            cv2.rectangle(img2_disp, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img2_disp, "Live Comparison", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 3. Canvas Setup
        # Width: img1 + img2 + extra panel for XAI
        panel_w = 400
        total_w = img1_disp.shape[1] + img2_disp.shape[1] + panel_w + 40
        
        # Height: Header + Images + Bottom Stats
        bottom_panel_h = 300 
        final_height = target_h + 120 + bottom_panel_h
        
        canvas = np.zeros((final_height, total_w, 3), dtype=np.uint8) 
        canvas.fill(30) # Dark gray background
        
        # Place Main Images
        y_imgs = 100
        x_offset = 20
        canvas[y_imgs:y_imgs+target_h, x_offset:x_offset+img1_disp.shape[1]] = img1_disp
        
        x_offset += img1_disp.shape[1] + 10
        canvas[y_imgs:y_imgs+target_h, x_offset:x_offset+img2_disp.shape[1]] = img2_disp

        # --- 4. DRAW XAI HEATMAP PANEL ---
        x_offset += img2_disp.shape[1] + 10
        if xai_overlay is not None:
            # Resize overlay to fit the panel width
            xai_disp, _ = resize_to_h(xai_overlay, target_h)
            
            # Center it in the panel
            if xai_disp.shape[1] > panel_w:
                xai_disp = cv2.resize(xai_disp, (panel_w, int(panel_w * xai_disp.shape[0] / xai_disp.shape[1])))
            
            y_center = y_imgs + (target_h - xai_disp.shape[0]) // 2
            
            # Clip bounds to avoid crash
            h_xai, w_xai = xai_disp.shape[:2]
            canvas[y_center:y_center+h_xai, x_offset:x_offset+w_xai] = xai_disp
            
            # Add Legend
            cv2.putText(canvas, "XAI DIFFERENCE MAP", (x_offset, y_imgs - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(canvas, "GREEN: Structural Match", (x_offset, y_imgs + target_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(canvas, "RED: Structural Mismatch", (x_offset, y_imgs + target_h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.putText(canvas, f"Structure Score: {xai_score:.2f}", (x_offset, y_imgs + target_h + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


        # --- 5. FORENSICS & COMPLIANCE (Bottom Panel) ---
        stats_y = y_imgs + target_h + 80
        stats_x = 20
        
        # Compliance Column
        if compliance_data:
            cv2.putText(canvas, "ISO QUALITY CHECKS", (stats_x, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            stats_y += 30
            checks = compliance_data.get('checks', {})
            for key, res in checks.items():
                if isinstance(res, dict) and 'passed' in res:
                    color = (0, 255, 0) if res['passed'] else (0, 0, 255)
                    txt = "PASS" if res['passed'] else "FAIL"
                    cv2.putText(canvas, f"{key.upper()}: {txt}", (stats_x, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    stats_y += 20

        # Deepfake Column
        stats_x += 300
        stats_y = y_imgs + target_h + 80 # Reset Y
        
        if deepfake_data:
            cv2.putText(canvas, "DEEPFAKE DETECTION", (stats_x, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            stats_y += 30
            is_fake = deepfake_data.get('deepfake_suspected', False)
            text = "FAKE DETECTED" if is_fake else "REAL DETECTED"
            color = (0, 0, 255) if is_fake else (0, 255, 0)
            cv2.putText(canvas, text, (stats_x, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            stats_y += 25
            reason = deepfake_data.get('reason', '')
            cv2.putText(canvas, reason[:30], (stats_x, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1)

        # ELA Column (Mini)
        stats_x += 300
        stats_y = y_imgs + target_h + 80
        if forensic_data and forensic_data.get('ela_map') is not None:
             ela_raw = forensic_data['ela_map']
             ela_h = 150
             ela_w = int(ela_h * ela_raw.shape[1] / ela_raw.shape[0])
             ela_disp = cv2.resize(ela_raw, (ela_w, ela_h))
             ela_heatmap = cv2.applyColorMap(cv2.cvtColor(ela_disp, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)
             
             canvas[stats_y:stats_y+ela_h, stats_x:stats_x+ela_w] = ela_heatmap
             cv2.putText(canvas, "ELA NOISE ANALYSIS", (stats_x, stats_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # --- 6. HEADER & FOOTER ---
        cv2.putText(canvas, "KYC FORENSIC INTELLIGENCE REPORT [XAI ENABLED]", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(canvas, f"Subject: {applicant_id} | {timestamp}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Final Verification Stamp
        verdict = "VERIFIED" if match_data.get('verified') else "REJECTED"
        v_color = (0, 255, 0) if match_data.get('verified') else (0, 0, 255)
        cv2.rectangle(canvas, (total_w-300, 20), (total_w-20, 80), v_color, -1)
        cv2.putText(canvas, verdict, (total_w-260, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)

        # *** ADDED: Ensemble Confidence Score Display ***
        conf_score = match_data.get('score', 0)
        conf_text = f"Ensemble Confidence: {conf_score:.2f}%"
        # Position at the bottom-right footer area
        cv2.putText(canvas, conf_text, (total_w - 450, final_height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # 7. Save
        filename = f"evidence_xai_{applicant_id}_{int(datetime.now().timestamp())}.jpg"
        filename = "".join([c for c in filename if c.isalpha() or c.isdigit() or c in '._-'])
        full_path = os.path.join(self.output_dir, filename)
        
        cv2.imwrite(full_path, canvas)
        return full_path