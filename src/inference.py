import cv2
import torch
import numpy as np
from features import FeatureExtractor
from model import MILModel
import os

class ShopliftingDetector:
    def __init__(self, model_path=r"d:\shoplift\models\shoplifting_model.pth", device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.extractor = FeatureExtractor(device=device)
        self.model = MILModel(input_dim=1280).to(device)
        
        if os.path.exists(model_path):
            print(f"Loading trained weights from: {model_path}")
            self.model.load_state_dict(torch.load(model_path, map_location=device))
        else:
            print("Warning: Trained weights not found. Using initialized model (detection will be random).")
        
        self.model.eval()

    def detect(self, video_path, threshold=0.5):
        cap = cv2.VideoCapture(video_path)
        frames = []
        scores = []
        count = 0
        
        print(f"Analyzing video: {video_path}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every 15th frame as per training setup
            if count % 15 == 0:
                # Convert BGR to RGB for the extractor
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Extract features
                from PIL import Image
                img = Image.fromarray(frame_rgb)
                img_t = self.extractor.transform(img).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    feat = self.extractor.model(img_t)
                    # Get anomaly score from MIL model
                    score = self.model(feat.unsqueeze(0)).item()
                
                scores.append(score)
                
                if score > threshold:
                    print(f"  [ALERT] Shoplifting detected at frame {count} (Score: {score:.2f})")
            
            count += 1
        
        cap.release()
        return scores

if __name__ == "__main__":
    # Example: Run on a sample video
    # detector = ShopliftingDetector()
    # detector.detect("path/to/test_video.mp4")
    print("Shoplifting Detector initialized. Ready for inference.")
