import cv2
import os
import glob
from pathlib import Path

def extract_frames(video_path, output_dir, interval=15):
    """Extract frames from a video at a given interval."""
    video_name = Path(video_path).stem
    video_output_dir = os.path.join(output_dir, video_name)
    os.makedirs(video_output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    count = 0
    saved_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if count % interval == 0:
            frame_name = f"{video_name}_frame_{count:05d}.jpg"
            cv2.imwrite(os.path.join(video_output_dir, frame_name), frame)
            saved_count += 1
        
        count += 1
    
    cap.release()
    return saved_count

def process_dataset(base_path, output_base, interval=15):
    """Process both shoplifting and normal video directories."""
    categories = {
        "shoplifting": os.path.join(base_path, "Shoplifting", "Shoplifting"),
        "normal": os.path.join(base_path, "Testing_Normal_Videos", "Testing_Normal_Videos_Anomaly")
    }

    for label, path in categories.items():
        print(f"Processing category: {label}")
        videos = glob.glob(os.path.join(path, "*.mp4"))
        output_dir = os.path.join(output_base, label)
        
        for video in videos:
            print(f"  Extracting: {os.path.basename(video)}")
            count = extract_frames(video, output_dir, interval)
            print(f"    Saved {count} frames.")

if __name__ == "__main__":
    BASE_DATA_PATH = r"d:\shoplift"
    OUTPUT_FRAMES_PATH = os.path.join(BASE_DATA_PATH, "data", "processed_frames")
    
    # Using interval 15 as observed in existing frames/ directory
    process_dataset(BASE_DATA_PATH, OUTPUT_FRAMES_PATH, interval=15)
