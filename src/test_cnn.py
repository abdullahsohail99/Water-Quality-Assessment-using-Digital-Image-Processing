# src/test_cnn.py  (PyTorch version)

import os
import pickle
import numpy as np
import cv2
import torch

from utils import apply_filters, IMG_SIZE
from train_cnn import WaterCNN   # reuse same model class

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

model_path = os.path.join(MODEL_DIR, "water_cnn_pytorch.pt")
label_map_path = os.path.join(MODEL_DIR, "label_map.pkl")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load label map
with open(label_map_path, "rb") as f:
    label_map = pickle.load(f)

# Load model
model = WaterCNN().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

def preprocess_single_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Could not read image: {img_path}")

    img = cv2.resize(img, IMG_SIZE)
    img = apply_filters(img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    img = np.transpose(img, (2, 0, 1))   # (C,H,W)
    img = np.expand_dims(img, axis=0)    # (1,C,H,W)
    tensor = torch.tensor(img, dtype=torch.float32).to(device)
    return tensor

if __name__ == "__main__":
    # Path relative to project root (sample.jpg is in root directory)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.join(BASE_DIR, "..")
    test_image_path = os.path.join(PROJECT_ROOT, "sample.jpg")   # Change this path to test different images

    x = preprocess_single_image(test_image_path)
    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)[0]   # (2,)
        pred_class = torch.argmax(probs).item()

    class_name = label_map[pred_class]
    polluted_prob = probs[1].item()

    print(f"Predicted class: {class_name}")
    print(f"Probability (polluted): {polluted_prob:.3f}")
