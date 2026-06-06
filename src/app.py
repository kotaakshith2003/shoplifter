from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import uuid
from inference import ShopliftingDetector

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# Initialize the detector (without a pre-trained weight for now, using random weights as placeholder)
detector = ShopliftingDetector()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video uploaded'}), 400
    
    video_file = request.files['video']
    if video_file.filename == '':
        return jsonify({'error': 'No video selected'}), 400
    
    # Save the video
    video_id = str(uuid.uuid4())
    video_filename = f"{video_id}_{video_file.filename}"
    video_path = os.path.join(UPLOAD_FOLDER, video_filename)
    video_file.save(video_path)
    
    try:
        # Run detection
        scores = detector.detect(video_path)
        
        # Determine if shoplifting was detected
        threshold = 0.5
        was_detected = any(s > threshold for s in scores)
        max_score = max(scores) if scores else 0
        
        return jsonify({
            'video_id': video_id,
            'detected': was_detected,
            'max_score': float(max_score),
            'scores': [float(s) for s in scores]
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # Cleanup uploaded file if needed (optional)
        # os.remove(video_path)
        pass

if __name__ == '__main__':
    # Running on port 1541 as requested by the user context
    app.run(host='0.0.0.0', port=1541, debug=True)
