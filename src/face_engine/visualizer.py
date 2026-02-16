import cv2
import numpy as np
import os
from datetime import datetime

class ForensicVisualizer:
    def __init__(self, output_dir="evidence_cards"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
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
        Generates a side-by-side evidence card with visual annotations, ELA analysis, Compliance, and Deepfake results.
        """
        # Load images
        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)
        
        if img1 is None or img2 is None:
            return None
            
        # 1. Resize for display (maintain aspect ratio, fix height)
        # Increase target height slightly for better visibility
        target_h = 450
        
        def resize_to_h(img, h):
            ratio = h / img.shape[0]
            w = int(img.shape[1] * ratio)
            return cv2.resize(img, (w, h)), ratio
            
        img1_disp, ratio1 = resize_to_h(img1, target_h)
        img2_disp, ratio2 = resize_to_h(img2, target_h)
        
        # 2. Draw Bounding Boxes & Landmarks
        color = (0, 255, 0) if match_data.get('verified') else (0, 0, 255)
        
        # Draw on Img1 (Primary)
        if face1_box:
            x, y, w, h = int(face1_box['x']*ratio1), int(face1_box['y']*ratio1), int(face1_box['w']*ratio1), int(face1_box['h']*ratio1)
            cv2.rectangle(img1_disp, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img1_disp, "Primary", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw on Img2 (Comparison)
        if face2_box:
            x, y, w, h = int(face2_box['x']*ratio2), int(face2_box['y']*ratio2), int(face2_box['w']*ratio2), int(face2_box['h']*ratio2)
            cv2.rectangle(img2_disp, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img2_disp, "Comparison", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 3. Calculate Canvas Dimensions
        # Width: img1 + gap + img2 + gap + stats_panel
        total_w = img1_disp.shape[1] + img2_disp.shape[1] + 50
        
        # Reserve vertical space for ELA/Deepfake/Compliance panels
        bottom_panel_h = 350 
        final_height = target_h + 150 + bottom_panel_h
        
        canvas = np.zeros((final_height, total_w, 3), dtype=np.uint8) 
        canvas.fill(30) # Dark gray background
        
        # Place images
        y_imgs = 120
        canvas[y_imgs:y_imgs+target_h, 0:img1_disp.shape[1]] = img1_disp
        canvas[y_imgs:y_imgs+target_h, img1_disp.shape[1]+50:img1_disp.shape[1]+50+img2_disp.shape[1]] = img2_disp

        # --- COMPLIANCE DISPLAY (Left Panel) ---
        if compliance_data:
            comp_y = y_imgs + target_h + 20
            comp_x = 20
            
            cv2.putText(canvas, "ISO 19794-5 COMPLIANCE", (comp_x, comp_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            comp_y += 30
            
            # Use 'checks' dict if available, otherwise assume flat dict
            checks_source = compliance_data.get('checks', compliance_data)
            
            for key, res in checks_source.items():
                if key in ['status', 'is_compliant']: continue
                if not isinstance(res, dict): continue
                
                # res is a dict like {'passed': True, 'score': 0.1}
                status_color = (0, 255, 0) if res.get('passed') else (0, 0, 255)
                status_text = "PASS" if res.get('passed') else "FAIL"
                val = res.get('score', 0)
                if isinstance(val, (int, float)):
                    val_str = f"{val:.2f}"
                else:
                    val_str = str(val)
                    
                line = f"{key.upper()}: {status_text} ({val_str})"
                cv2.putText(canvas, line, (comp_x, comp_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
                comp_y += 20

        # --- FORENSICS / DEEPFAKE DISPLAY (Right Panel) ---
        # Show ELA and Deepfake status
        current_y = y_imgs + target_h + 20
        right_panel_x = img1_disp.shape[1] + 50
        
        # 1. Deepfake / Spectral
        if deepfake_data:
            is_fake = deepfake_data.get('is_fake', False)
            conf = deepfake_data.get('confidence', 0)
            df_color = (0, 0, 255) if is_fake else (0, 255, 0)
            df_text = "DEEPFAKE DETECTED" if is_fake else "REAL HUMAN VERIFIED"
            
            cv2.putText(canvas, df_text, (right_panel_x, current_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, df_color, 2)
            current_y += 25
            cv2.putText(canvas, f"Spectral Confidence: {conf:.2f}%", (right_panel_x, current_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            current_y += 30
            
        # 2. ELA Image (Miniaturized)
        if forensic_data and forensic_data.get('ela_map') is not None:
             ela_raw = forensic_data['ela_map']
             # Fit into remaining space (width of img2)
             ela_w = img2_disp.shape[1]
             ela_h = int(ela_w * ela_raw.shape[0] / ela_raw.shape[1])
             
             # Cap height
             if ela_h > 200:
                 ela_h = 200
                 ela_w = int(ela_h * ela_raw.shape[1] / ela_raw.shape[0])
                 
             ela_disp = cv2.resize(ela_raw, (ela_w, ela_h))
             
             # Heatmap it
             ela_gray = cv2.cvtColor(ela_disp, cv2.COLOR_BGR2GRAY)
             ela_heatmap = cv2.applyColorMap(ela_gray, cv2.COLORMAP_JET)
             
             canvas[current_y:current_y+ela_h, right_panel_x:right_panel_x+ela_w] = ela_heatmap
             
             # Label
             tamper_score = forensic_data.get('tamper_score', 0)
             t_color = (0, 0, 255) if forensic_data.get('is_suspicious') else (0, 255, 0)
             cv2.putText(canvas, f"ELA Heatmap (Noise Score: {tamper_score:.2f})", 
                        (right_panel_x, current_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, t_color, 1)

        
        # 4. Header
        cv2.putText(canvas, "KYC FORENSIC INTELLIGENCE REPORT [MIL-STD]", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        cv2.putText(canvas, "CLASSIFIED // INTERNAL USE ONLY", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(canvas, f"Subject ID: {applicant_id} | Timestamp: {timestamp}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # 5. Footer (Match Decision)
        footer_y = final_height - 50
        
        # Big Stamp
        decision_text = "IDENTITY VERIFIED" if match_data.get('verified') else "IDENTITY REJECTED"
        decision_color = (0, 255, 0) if match_data.get('verified') else (0, 0, 255)
        
        # Draw box for decision
        cv2.rectangle(canvas, (20, footer_y - 40), (400, footer_y + 10), decision_color, -1)
        cv2.putText(canvas, decision_text, (30, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        stats = f"Ensemble Confidence: {match_data.get('score', 0):.2f}%"
        cv2.putText(canvas, stats, (420, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        
        # 6. Graphical Connections
        if face1_box and face2_box:
            c1_x = int((face1_box['x'] + face1_box['w']/2) * ratio1)
            c1_y = int((face1_box['y'] + face1_box['h']/2) * ratio1) + y_imgs
            
            c2_x = int((face2_box['x'] + face2_box['w']/2) * ratio2) + img1_disp.shape[1] + 50
            c2_y = int((face2_box['y'] + face2_box['h']/2) * ratio2) + y_imgs
            
            cv2.line(canvas, (c1_x, c1_y), (c2_x, c2_y), color, 2)
            
            mid_x = (c1_x + c2_x) // 2
            mid_y = (c1_y + c2_y) // 2
            cv2.circle(canvas, (mid_x, mid_y), 25, (0, 0, 0), -1)
            cv2.circle(canvas, (mid_x, mid_y), 23, color, 1)
            sim = match_data.get('similarity', 0)
            cv2.putText(canvas, f"{int(sim*100)}", (mid_x-15, mid_y+8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # 6. Save
        filename = f"evidence_v2_{applicant_id}_{int(datetime.now().timestamp())}.jpg"
        filename = "".join([c for c in filename if c.isalpha() or c.isdigit() or c in '._-'])
        full_path = os.path.join(self.output_dir, filename)
        
        cv2.imwrite(full_path, canvas)
        return full_path
