import cv2
import numpy as np
import os

# Image ka standard size: report me likh sakte ho
IMG_SIZE = (128, 128)

def apply_filters(img_bgr):
    """
    Yahan hum basic DIP filters laga rahe hain:
    1) Gaussian blur -> noise kam
    2) Sharpen -> edges enhance
    """
    blur = cv2.GaussianBlur(img_bgr, (5, 5), 0)

    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharp = cv2.filter2D(blur, -1, kernel)

    return sharp

def load_images_with_labels(base_dir):
    """
    'clean_water' aur 'polluted_water' folders se images load kar ke
    unko label assign karte hain.
    clean_water -> 0
    polluted_water -> 1
    """
    X = []
    y = []

    class_map = {
        "clean_water": 0,
        "polluted_water": 1
    }

    for class_name, label in class_map.items():
        folder = os.path.join(base_dir, class_name)
        if not os.path.isdir(folder):
            print(f"Warning: folder not found -> {folder}")
            continue

        for filename in os.listdir(folder):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(folder, filename)
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Could not read image: {img_path}")
                    continue

                # Resize
                img = cv2.resize(img, IMG_SIZE)

                # Filters apply
                img = apply_filters(img)

                # BGR -> RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Scale to 0-1
                img = img.astype("float32") / 255.0

                X.append(img)
                y.append(label)

    X = np.array(X)
    y = np.array(y)
    print(f"Loaded {len(X)} images.")
    return X, y
