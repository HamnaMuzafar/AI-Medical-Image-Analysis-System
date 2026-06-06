# AI-Based Medical Image Analysis and Disease Detection System

## Overview

This project presents an AI-powered Medical Image Analysis System developed using Computer Vision and Deep Learning techniques. The system analyzes Chest X-ray images to detect diseases such as Pneumonia. It performs image preprocessing, feature extraction, CNN-based classification, performance evaluation, and visualization to assist healthcare diagnosis.

## Features

* Image preprocessing and enhancement
* Noise reduction using Gaussian Blur
* Contrast enhancement using Histogram Equalization
* Image normalization
* HOG (Histogram of Oriented Gradients) feature extraction
* CNN-based disease detection
* Disease classification (Normal vs Pneumonia)
* Performance evaluation using Accuracy, Precision, Recall, and F1-Score
* ROC Curve and AUC analysis
* Heatmap visualization
* Medical image segmentation

## Technologies Used

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Matplotlib
* Scikit-Learn
* Scikit-Image

## Dataset

The project uses Chest X-ray images for disease detection.

Dataset Structure:

```text
dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Example datasets:

* Chest X-ray Dataset
* COVID-19 Radiography Dataset
* Kaggle Pneumonia Detection Dataset

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/HamnaMuzafar/AI-Medical-Image-Analysis-System.git
cd AI-Medical-Image-Analysis-System
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / Mac**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare Dataset

Place the dataset in the following structure:

```text
dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

### 5. Train the CNN Model

```bash
python src/train.py
```

This will train the model and generate:

```text
models/medical_model.h5
```

### 6. Test Disease Detection

```bash
python src/test.py
```

### 7. Generate HOG Features

```bash
python src/hog_features.py
```

### 8. Generate Heatmap Visualization

```bash
python src/heatmap.py
```

### 9. Run Image Enhancement

```bash
python src/enhancement.py
```

### 10. Run Segmentation

```bash
python src/segmentation.py
```

## Results

The developed system successfully:

* Enhances medical image quality
* Extracts important image features using HOG
* Detects diseases using a CNN model
* Evaluates performance through multiple metrics
* Generates heatmaps and visual visualizations for analysis

Evaluation Metrics:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC Curve
* AUC Score

## Future Improvements

* U-Net based semantic segmentation
* Grad-CAM explainability heatmaps
* Multi-class disease detection
* Transfer Learning using ResNet and EfficientNet
* Real-time web deployment using Streamlit
* Integration with clinical decision support systems

## Author
**Hamna Muzafar**