# Shoplifting Detection System

A weakly supervised anomaly detection system for shoplifting, built with PyTorch and Flask.

## Project Structure
- `src/`: Core source code.
  - `preprocess.py`: Video frame extraction.
  - `features.py`: Feature extraction using MobileNetV2.
  - `model.py`: Multiple Instance Learning (MIL) model.
  - `train.py`: Model training script.
  - `app.py`: Flask web server for detection.
- `requirements.txt`: Project dependencies.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the web application: `python src/app.py`
3. Access the UI at `http://localhost:1541`

## Training Pipeline
If you want to re-train the model:
1. `python src/preprocess.py`
2. `python src/features.py`
3. `python src/train.py`
