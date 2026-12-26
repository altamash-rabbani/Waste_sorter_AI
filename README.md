# ♻️ Waste Sorter AI

An AI-powered computer vision system that detects what material an object is made of and classifies it as **Biodegradable** or **Non-Biodegradable** in real time. Built as a school exhibition project to demonstrate how deep learning can automate waste segregation.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)

---

## ✨ Features

- **Material Detection:** Identifies the material composition of waste items from image/video input.
- **Biodegradability Classification:** Determines whether the detected material is biodegradable or non-biodegradable.
- **Real-Time Webcam Inference:** Runs live predictions directly through your webcam.
- **Built-in Diagnostics:** Includes dedicated scripts to verify your Python environment and webcam before running the model.
- **Pre-Trained Models Included:** Ready to run out of the box with both the final model and best training checkpoint saved.

---

## 📁 Project Structure

```text
Waste_sorter_AI/
├── waste_dataset/
│   └── train/                 # Training dataset organized by material classes
├── best_waste_model.h5        # Best-performing model checkpoint saved during training
├── waste_sorting_model.h5     # Final trained classification model
├── class_labels.json          # Mapping of model output indices to class labels
├── train_model.py             # Script to train the deep learning model
├── script.py                  # Main script for real-time material & waste detection
├── checkwebcam.py             # Utility script to test webcam access
├── test_setup.py              # Script to verify dependencies and environment setup
└── training_history.png       # Accuracy and loss curves generated during training
```

---

## 🛠️ Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow / Keras (`.h5` model format)
- **Computer Vision:** OpenCV
- **Data & Visualization:** NumPy, Matplotlib, JSON

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/altamash-rabbani/Waste_sorter_AI.git](https://github.com/altamash-rabbani/Waste_sorter_AI.git)
cd Waste_sorter_AI
```

### 2. Install Dependencies
Make sure you have Python 3.8+ installed, then install the required packages:
```bash
pip install tensorflow opencv-python numpy matplotlib pillow
```

### 3. Verify Your Setup
Run the included diagnostic scripts to ensure your libraries and camera are working properly:
```bash
# Check environment and dependencies
python test_setup.py

# Test webcam feed
python checkwebcam.py
```

---

## ▶️ Usage

### Run Real-Time Waste Detection
Launch the main script to start detecting materials and checking biodegradability via webcam:
```bash
python script.py
```

### Retrain the Model (Optional)
If you add more images to `waste_dataset/train/` or want to retrain from scratch:
```bash
python train_model.py
```
This will generate updated `.h5` model files, refresh `class_labels.json`, and save a new performance graph to `training_history.png`.

---

## 📊 Model Performance

Below is the training accuracy and loss progression recorded during model training:

![Training History](training_history.png)

---

## 🔮 Future Improvements

- Add a `requirements.txt` for one-command dependency installation.
- Expand the dataset with more material categories and varied lighting conditions.
- Integrate with hardware (e.g., Arduino + servo motors) for physical automated bin sorting.
- Build a lightweight web or mobile interface for broader accessibility.

---

## 👤 Author

**Altamash Rabbani**  
GitHub: [@altamash-rabbani](https://github.com/altamash-rabbani)

