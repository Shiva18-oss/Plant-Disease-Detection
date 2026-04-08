import os
import io
import cv2
import json
import base64
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template, Response
import tensorflow as tf
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = 'uploads'

CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry___Powdery_mildew', 'Cherry___healthy',
    'Corn___Cercospora_leaf_spot_Gray_leaf_spot', 'Corn___Common_rust', 'Corn___Northern_Leaf_Blight', 'Corn___healthy',
    'Grape___Black_rot', 'Grape___Esca_Black_Measles', 'Grape___Leaf_blight_Isariopsis_Leaf_Spot', 'Grape___healthy',
    'Orange___Haunglongbing_Citrus_greening', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites_Two_spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

DISEASE_INFO = {
    'Apple_scab': {'severity': 'Moderate', 'treatment': 'Apply fungicides containing captan or myclobutanil. Remove infected leaves.'},
    'Black_rot': {'severity': 'High', 'treatment': 'Prune infected branches. Apply copper-based fungicides.'},
    'Cedar_apple_rust': {'severity': 'Moderate', 'treatment': 'Apply fungicides in spring. Remove nearby cedar trees if possible.'},
    'Powdery_mildew': {'severity': 'Moderate', 'treatment': 'Apply sulfur-based fungicides. Ensure good air circulation.'},
    'Cercospora_leaf_spot_Gray_leaf_spot': {'severity': 'Moderate', 'treatment': 'Use resistant varieties. Apply foliar fungicides.'},
    'Common_rust': {'severity': 'Moderate', 'treatment': 'Apply fungicides early. Use rust-resistant varieties.'},
    'Northern_Leaf_Blight': {'severity': 'High', 'treatment': 'Apply fungicides. Use resistant hybrids.'},
    'Esca_Black_Measles': {'severity': 'High', 'treatment': 'No cure. Remove infected vines. Preventive pruning wound treatments.'},
    'Leaf_blight_Isariopsis_Leaf_Spot': {'severity': 'Moderate', 'treatment': 'Apply copper fungicides. Improve drainage.'},
    'Haunglongbing_Citrus_greening': {'severity': 'Critical', 'treatment': 'No cure. Remove infected trees. Control psyllid insects.'},
    'Bacterial_spot': {'severity': 'High', 'treatment': 'Apply copper bactericides. Avoid overhead irrigation.'},
    'Early_blight': {'severity': 'Moderate', 'treatment': 'Apply fungicides. Remove lower infected leaves. Mulch soil.'},
    'Late_blight': {'severity': 'High', 'treatment': 'Apply fungicides immediately. Remove and destroy infected plants.'},
    'Leaf_Mold': {'severity': 'Moderate', 'treatment': 'Improve ventilation. Apply fungicides. Reduce humidity.'},
    'Septoria_leaf_spot': {'severity': 'Moderate', 'treatment': 'Remove infected leaves. Apply fungicides. Avoid overhead watering.'},
    'Spider_mites_Two_spotted_spider_mite': {'severity': 'Moderate', 'treatment': 'Apply miticides or neem oil. Increase humidity. Introduce predatory mites.'},
    'Target_Spot': {'severity': 'Moderate', 'treatment': 'Apply fungicides. Improve air circulation.'},
    'Tomato_Yellow_Leaf_Curl_Virus': {'severity': 'Critical', 'treatment': 'No cure. Remove infected plants. Control whiteflies.'},
    'Tomato_mosaic_virus': {'severity': 'High', 'treatment': 'No cure. Remove infected plants. Sanitize tools.'},
    'Leaf_scorch': {'severity': 'Moderate', 'treatment': 'Apply fungicides. Remove infected leaves. Avoid water stress.'},
    'healthy': {'severity': 'None', 'treatment': 'Plant is healthy! Maintain regular care and monitoring.'},
}

IMG_SIZE = 150
model = None

# ✅ Minimum confidence threshold — below this = not a leaf
CONFIDENCE_THRESHOLD = 50.0

def load_model():
    global model
    model_path = 'model/plant_disease_model.h5'
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
        print("✅ Model loaded successfully")
    else:
        print("⚠️  No model found at model/plant_disease_model.h5")
        print("   Using demo mode - predictions will be simulated")

def preprocess_image(img):
    """Preprocess PIL image or numpy array for prediction."""
    if isinstance(img, np.ndarray):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
    img = img.convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)

def predict_image(img_array):
    """Run prediction, return class name and confidence."""
    if model is None:
        idx = np.random.randint(0, len(CLASS_NAMES))
        conf = round(np.random.uniform(75, 99), 2)
    else:
        preds = model.predict(img_array, verbose=0)
        idx = int(np.argmax(preds[0]))
        conf = round(float(np.max(preds[0])) * 100, 2)
    return CLASS_NAMES[idx], conf

def format_result(class_name, confidence):
    """Format prediction result into a clean dict."""
    parts = class_name.split('___')
    plant = parts[0].replace('_', ' ')
    disease_raw = parts[1] if len(parts) > 1 else 'Unknown'
    disease = disease_raw.replace('_', ' ')
    is_healthy = 'healthy' in class_name.lower()
    info = DISEASE_INFO.get(disease_raw, DISEASE_INFO.get('healthy'))
    if is_healthy:
        info = DISEASE_INFO['healthy']
    return {
        'plant': plant,
        'disease': disease,
        'confidence': confidence,
        'is_healthy': is_healthy,
        'severity': info['severity'],
        'treatment': info['treatment'],
        'full_label': class_name
    }

@app.route('/')
def index():
    from flask import make_response
    resp = make_response(render_template('index.html', num_classes=len(CLASS_NAMES)))
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    return resp

@app.route('/predict/image', methods=['POST'])
def predict_image_route():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    try:
        image_bytes = file.read()
        img = Image.open(io.BytesIO(image_bytes))
        arr = preprocess_image(img)
        class_name, confidence = predict_image(arr)

        # ✅ If confidence is too low, it is not a leaf image
        if confidence < CONFIDENCE_THRESHOLD:
            return jsonify({
                'not_leaf': True,
                'message': 'This does not appear to be a plant leaf image. Please upload a clear and close-up image of a plant leaf.'
            })

        result = format_result(class_name, confidence)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict/frame', methods=['POST'])
def predict_frame():
    """Predict from a base64 encoded video frame."""
    try:
        data = request.get_json()
        frame_data = data['frame'].split(',')[1]
        frame_bytes = base64.b64decode(frame_data)
        img = Image.open(io.BytesIO(frame_bytes))
        arr = preprocess_image(img)
        class_name, confidence = predict_image(arr)

        # ✅ If confidence is too low, it is not a leaf
        if confidence < CONFIDENCE_THRESHOLD:
            return jsonify({
                'not_leaf': True,
                'message': 'No plant leaf detected. Please point the camera directly at a plant leaf.'
            })

        result = format_result(class_name, confidence)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/classes')
def get_classes():
    return jsonify({'classes': CLASS_NAMES, 'count': len(CLASS_NAMES)})

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('model', exist_ok=True)
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
