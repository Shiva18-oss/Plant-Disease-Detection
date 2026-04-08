# 🌿 LeafScan — Plant Disease Detection Web App

A full-stack plant disease detection system using **TensorFlow**, **Flask**, and **OpenCV** — supports both image upload and real-time camera/video detection.

---

## 📁 Project Structure

```
plant_disease_app/
│
├── app.py                   # Flask backend (main server)
├── train_model.py           # Model training script
├── requirements.txt         # Python dependencies
├── README.md                # This file
│
├── templates/
│   └── index.html           # Frontend web UI
│
├── model/
│   ├── plant_disease_model.h5   # Trained model (generated after training)
│   └── class_names.json         # Class names (generated after training)
│
├── uploads/                 # Temp upload folder
└── training_results/        # Training plots (generated after training)
    ├── training_curves.png
    └── confusion_matrix.png
```

---

## ⚙️ Installation

### Step 1 — Clone / Download the project
```bash
cd plant_disease_app
```

### Step 2 — Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🏋️ Training the Model

### Step 1 — Get the dataset
Download the **PlantVillage dataset** from Kaggle:
👉 https://www.kaggle.com/datasets/emmarex/plantdisease

Extract it so your folder looks like:
```
PlantVillage/
├── Apple___Apple_scab/
├── Apple___healthy/
├── Tomato___Late_blight/
└── ...
```

### Step 2 — Run training
```bash
python train_model.py --dataset PlantVillage --epochs 20
```

Training options:
```
--dataset   Path to your PlantVillage dataset folder (default: PlantVillage)
--epochs    Number of training epochs (default: 20)
--batch     Batch size (default: 32)
```

Training will:
- Train using MobileNetV2 (transfer learning)
- Save the best model to `model/plant_disease_model.h5`
- Save class names to `model/class_names.json`
- Save training plots to `training_results/`

---

## 🚀 Running the Web App

```bash
python app.py
```

Then open your browser at:
```
http://127.0.0.1:5000
```

> ⚠️ If no model is found, the app runs in **demo mode** with simulated predictions so you can still test the UI.

---

## 🌐 Features

| Feature | Description |
|---|---|
| 🖼️ Image Upload | Drag & drop or click to upload leaf images |
| 📷 Live Camera | Real-time detection using your webcam |
| 🎬 Video File | Upload and scan video files frame by frame |
| 📊 Confidence Bar | Visual confidence score for each prediction |
| 💊 Treatment Info | Disease-specific treatment recommendations |
| 🕓 Scan History | View your recent detection history |
| 🌗 Dark Theme | Beautiful dark green botanical UI |

---

## 🧪 Supported Plants & Diseases (38 Classes)

| Plant | Diseases |
|---|---|
| Apple | Apple scab, Black rot, Cedar rust, Healthy |
| Blueberry | Healthy |
| Cherry | Powdery mildew, Healthy |
| Corn | Cercospora spot, Common rust, Northern blight, Healthy |
| Grape | Black rot, Esca, Leaf blight, Healthy |
| Orange | Haunglongbing |
| Peach | Bacterial spot, Healthy |
| Pepper | Bacterial spot, Healthy |
| Potato | Early blight, Late blight, Healthy |
| Raspberry | Healthy |
| Soybean | Healthy |
| Squash | Powdery mildew |
| Strawberry | Leaf scorch, Healthy |
| Tomato | Bacterial spot, Early blight, Late blight, Leaf mold, Septoria spot, Spider mites, Target spot, YLCV, Mosaic virus, Healthy |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| ML Model | TensorFlow, Keras, MobileNetV2 |
| Image Processing | OpenCV, Pillow |
| Data Analysis | NumPy, SciPy, Matplotlib, Seaborn |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Camera API | WebRTC (getUserMedia) |

---

## 🔧 Troubleshooting

**Camera not working?**
- Allow camera permissions in your browser
- Use Chrome or Firefox (best WebRTC support)
- Make sure no other app is using the camera

**Model not loading?**
- Ensure `model/plant_disease_model.h5` exists
- Run `python train_model.py` first
- Check TensorFlow version compatibility

**PermissionError on images?**
- Make sure image files are not folders
- Check dataset structure matches PlantVillage format

**Slow predictions?**
- Use a GPU for faster inference
- Reduce image size in `app.py` (IMG_SIZE)
