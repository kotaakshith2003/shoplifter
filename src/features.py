import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights
from PIL import Image
import os
import glob
import numpy as np

class FeatureExtractor:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        # Use MobileNetV2 for faster feature extraction on CPU
        self.model = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        self.model.classifier = nn.Identity()  # Remove final classification layer
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract(self, image_path):
        img = Image.open(image_path).convert('RGB')
        img_t = self.transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.model(img_t)
        
        return features.cpu().numpy().flatten()

def extract_features_for_all(frames_base_dir, output_features_dir):
    print(f"Initializing FeatureExtractor...")
    extractor = FeatureExtractor()
    print(f"Output features directory: {output_features_dir}")
    os.makedirs(output_features_dir, exist_ok=True)

    for category in ['shoplifting', 'normal']:
        cat_path = os.path.join(frames_base_dir, category)
        print(f"Searching in: {cat_path}")
        video_dirs = glob.glob(os.path.join(cat_path, "*"))
        print(f"Found {len(video_dirs)} video directories in {category}")
        
        # Limit to 5 videos per category for a very fast demonstration
        video_dirs = video_dirs[:5]
        
        for v_dir in video_dirs:
            v_name = os.path.basename(v_dir)
            cat_output_dir = os.path.join(output_features_dir, category)
            out_path = os.path.join(cat_output_dir, f"{v_name}.npy")
            
            if os.path.exists(out_path):
                print(f"Skipping already processed: {category}/{v_name}")
                continue
                
            print(f"Extracting features for: {category}/{v_name}")
            
            frame_files = sorted(glob.glob(os.path.join(v_dir, "*.jpg")))
            video_features = []
            
            for i, f in enumerate(frame_files):
                if i % 10 == 0:
                    print(f"    Processing frame {i}/{len(frame_files)}")
                feat = extractor.extract(f)
                video_features.append(feat)
            
            if video_features:
                cat_output_dir = os.path.join(output_features_dir, category)
                os.makedirs(cat_output_dir, exist_ok=True)
                out_path = os.path.join(cat_output_dir, f"{v_name}.npy")
                np.save(out_path, np.array(video_features))
                print(f"  Saved {len(video_features)} features to {out_path}")

if __name__ == "__main__":
    FRAMES_DIR = r"d:\shoplift\data\processed_frames"
    FEATURES_DIR = r"d:\shoplift\data\features"
    extract_features_for_all(FRAMES_DIR, FEATURES_DIR)
