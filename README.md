# Water Quality Assessment - DIP Project

## Project Overview

This is a **Coastal Water Pollution Detection** project that uses **Deep Learning (CNN)** and **Digital Image Processing (DIP)** techniques to classify water images as either **Clean** or **Polluted**.

### Key Features:
- **CNN Model**: PyTorch-based convolutional neural network for binary classification
- **Image Preprocessing**: Gaussian blur and sharpening filters for noise reduction and edge enhancement
- **Streamlit Web App**: Interactive web interface for real-time predictions
- **Training & Testing Scripts**: Complete pipeline for model training and evaluation

### 📄 Project Report

For detailed documentation, methodology, results, and analysis, please refer to **`Water_Quality_Assessment_Report.pdf`** in the root directory of this repository.

## Project Structure

```
Water-Quality-Assessment-DIP/
├── Water_Quality_Assessment_Report.pdf  # Project report/documentation
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore file
├── sample.jpg               # Sample test image
├── dataset/
│   ├── clean_water/          # Clean water images
│   └── polluted_water/       # Polluted water images
├── models/
│   ├── water_cnn_pytorch.pt  # Trained PyTorch model weights
│   ├── label_map.pkl         # Label mapping (0: clean, 1: polluted)
│   └── cnn_water_model.h5    # Alternative Keras model (if exists)
└── src/
    ├── app.py                # Streamlit web application
    ├── train_cnn.py          # Model training script
    ├── test_cnn.py           # Model testing script
    └── utils.py              # Utility functions (image preprocessing)
```

## Requirements

### Python Packages:
- `torch` (PyTorch)
- `torchvision`
- `streamlit`
- `opencv-python` (cv2)
- `numpy`
- `scikit-learn`
- `PIL` (Pillow)
- `pickle` (built-in)

## Installation & Setup

### Quick Start (Recommended)

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd Water-Quality-Assessment-DIP
   ```

2. **Create and activate virtual environment:**
   ```powershell
   # Windows (PowerShell)
   python -m venv venv311
   .\venv311\Scripts\Activate.ps1
   
   # Windows (CMD)
   python -m venv venv311
   .\venv311\Scripts\activate.bat
   
   # Linux/Mac
   python3 -m venv venv311
   source venv311/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Alternative: Manual Installation

If you prefer to install packages manually:

```bash
pip install torch torchvision streamlit opencv-python numpy scikit-learn pillow
```

## How to Run

### 1. **Train the Model** (Optional - if you want to retrain)

```powershell
cd src
python train_cnn.py
```

This will:
- Load images from `dataset/clean_water/` and `dataset/polluted_water/`
- Preprocess images (resize to 128x128, apply filters)
- Train CNN for 20 epochs
- Save model to `models/water_cnn_pytorch.pt`
- Display training metrics and validation results

**Note**: The project already includes a pre-trained model, so you can skip this step if you just want to use the app.

### 2. **Test the Model** (Command-line testing)

```powershell
cd src
python test_cnn.py
```

This will test the model on `sample.jpg` in the root directory. You can modify `test_cnn.py` to test different images.

### 3. **Run the Web Application** (Recommended)

```powershell
cd src
streamlit run app.py
```

This will:
- Start a Streamlit web server
- Open your browser automatically (usually at `http://localhost:8501`)
- Allow you to upload water images and get predictions
- Show probability scores and classification results

**Features of the Web App:**
- Upload JPG/PNG images
- Adjustable pollution threshold (0.3 - 0.7)
- Real-time prediction with probability scores
- Visual result cards (green for clean, red for polluted)

## Usage Examples

### Training Example:
```powershell
# From project root
cd src
python train_cnn.py
```

### Web App Example:
```powershell
# From project root
cd src
streamlit run app.py
```

Then in the browser:
1. Click "Choose a coastal water image"
2. Upload an image
3. Adjust threshold if needed
4. Click "Analyze"
5. View results

### Testing Example:
Edit `src/test_cnn.py` line 45 to change the test image path:
```python
test_image_path = "../sample.jpg"  # or any other image path
```

Then run:
```powershell
cd src
python test_cnn.py
```

## Model Architecture

The CNN model (`WaterCNN`) consists of:
- **3 Convolutional Layers**: 32 → 64 → 128 filters
- **Max Pooling**: After each conv layer
- **Global Average Pooling**: Before classification
- **Fully Connected Layers**: 128 → 128 → 2 (output classes)
- **Dropout**: 0.5 for regularization

## Image Preprocessing

Each image goes through:
1. **Resize**: To 128x128 pixels
2. **Gaussian Blur**: (5x5 kernel) for noise reduction
3. **Sharpening**: Edge enhancement filter
4. **Normalization**: Pixel values scaled to [0, 1]
5. **Color Conversion**: BGR → RGB

## Dataset Structure

The dataset should be organized as:
```
dataset/
├── clean_water/
│   └── *.jpg, *.jpeg, *.png
└── polluted_water/
    └── *.jpg, *.jpeg, *.png
```

## Troubleshooting

### Issue: Model file not found
- **Solution**: Make sure `models/water_cnn_pytorch.pt` exists. If not, run `train_cnn.py` first.

### Issue: Streamlit not found
- **Solution**: Install streamlit: `pip install streamlit`

### Issue: CUDA/GPU errors
- **Solution**: The code automatically falls back to CPU if CUDA is not available. No action needed.

### Issue: Import errors
- **Solution**: Make sure all dependencies are installed in your virtual environment.

## Notes

- The model uses **PyTorch** for deep learning
- Images are processed at **128x128** resolution
- Training uses **80/20 train/validation split**
- Model is trained for **20 epochs** with **Adam optimizer** (lr=1e-3)
- Batch size: **16**

## Documentation

- **Project Report**: See `Water_Quality_Assessment_Report.pdf` for complete project documentation, methodology, results, and analysis.

## License

This project appears to be for educational/research purposes (DIP - Digital Image Processing project).
