from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
import config

# Import our modular models
from models.faster_rcnn import FasterRCNNDetector
from models.efficientdet import EfficientDetDetector 
from models.ensemble import EnsembleModel

app = Flask(__name__)

# --- GLOBAL MODEL INITIALIZATION ---
print("[SYSTEM] Initializing Neural Networks...")
faster_rcnn = FasterRCNNDetector() # Custom Weapon Model
efficient_det = EfficientDetDetector() # Standard Person Model
ensemble_fusion = EnsembleModel()
print("[SYSTEM] All Systems Online. Ready for Surveillance.")

def draw_tactical_boxes(image, boxes, scores, labels):
    img_h, img_w, _ = image.shape
    
    if len(boxes) == 0:
        return image

    for box, score, label in zip(boxes, scores, labels):
        if score < config.CONFIDENCE_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box)
        label_int = int(label)
        
        # --- DETERMINE CLASS TYPE ---
        is_threat = False
        display_label = "UNKNOWN"
        color = (0, 255, 0) # Green (Safe)

        # CHECK 1: Is it a Custom Weapon? (IDs 101, 102)
        if label_int in config.WEAPON_CLASSES:
            display_label = config.WEAPON_CLASSES[label_int] # "PISTOL" or "KNIFE"
            is_threat = True
            color = (0, 0, 255) # RED (Active Threat)
            
        # CHECK 2: Is it a Person? (COCO ID 1)
        elif label_int < len(config.COCO_CLASSES):
            name = config.COCO_CLASSES[label_int]
            if name == 'person':
                display_label = "PERSON"
                is_threat = True # Potential Target
                color = (0, 165, 255) # Orange
            else:
                display_label = name.upper()
        
        # --- DRAWING ---
        # 1. Box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # 2. Tactical Corners
        line_len = int(min(img_w, img_h) * 0.05)
        # Top-Left
        cv2.line(image, (x1, y1), (x1 + line_len, y1), color, 2)
        cv2.line(image, (x1, y1), (x1, y1 + line_len), color, 2)
        # Bottom-Right
        cv2.line(image, (x2, y2), (x2 - line_len, y2), color, 2)
        cv2.line(image, (x2, y2), (x2, y2 - line_len), color, 2)

        # 3. Label
        label_text = f"{display_label} [{int(score*100)}%]"
        (t_w, t_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        
        # Label Background
        cv2.rectangle(image, (x1, y1 - 25), (x1 + t_w + 10, y1), color, -1)
        # Label Text
        cv2.putText(image, label_text, (x1 + 5, y1 - 8), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return image

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'status': 'error', 'message': 'No image provided'}), 400

    file = request.files['image']
    npimg = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    
    if image is None:
        return jsonify({'status': 'error', 'message': 'Invalid image'}), 400

    original_shape = image.shape

    # 1. INDIVIDUAL PREDICTIONS
    # A. Custom Weapon Model (Returns labels 101, 102)
    results_a = faster_rcnn.predict(image)
    
    # B. EfficientDet (Returns labels 1-90)
    results_b = efficient_det.predict(image)

    # 2. ENSEMBLE FUSION
    # We combine both. WBF will fuse overlapping boxes.
    # Because IDs are different (1 vs 101), they won't merge "Person" with "Gun".
    # They will exist as separate entities, which is EXACTLY what we want.
    predictions_list = [results_a, results_b]
    
    try:
        fused_boxes, fused_scores, fused_labels = ensemble_fusion.fuse_results(
            predictions_list, original_shape
        )
    except Exception as e:
        print(f"Fusion Error: {e}")
        fused_boxes, fused_scores, fused_labels = [], [], []

    # 3. VISUALIZE
    processed_image = draw_tactical_boxes(image, fused_boxes, fused_scores, fused_labels)

    # 4. COUNT THREATS
    threat_count = 0
    for label in fused_labels:
        if int(label) in [101, 102]: # Gun or Knife
            threat_count += 1

    _, buffer = cv2.imencode('.jpg', processed_image)
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        'status': 'success',
        'image': jpg_as_text,
        'threat_count': threat_count
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)