from flask import Flask, request, render_template, jsonify, send_from_directory
import os
import cv2
import numpy as np
from retinaface import RetinaFace
from keras_facenet import FaceNet
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import pickle
from collections import defaultdict
from uuid import uuid4
from typing import List, Dict
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

MIN_CONFIDENCE = 0.5  # Minimum confidence threshold for considering a match
UPLOAD_FOLDER = 'uploads'
EMBED_FOLDER = 'embeddings'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(EMBED_FOLDER, exist_ok=True)

# Data persistence files
DATA_FILE = os.path.join(EMBED_FOLDER, 'face_data.pkl')

# Load face embedder
embedder = FaceNet()

# Load or initialize data storage
def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, 'rb') as f:
            return pickle.load(f)
    return {'embeddings': [], 'labels': [], 'files': []}

def save_data(data):
    with open(DATA_FILE, 'wb') as f:
        pickle.dump(data, f)

model_path = os.path.join(EMBED_FOLDER, 'svm_model.joblib')
metrics_path = os.path.join(EMBED_FOLDER, 'training_metrics.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'images' not in request.files:
        return 'No files uploaded', 400
    
    label = request.form.get('label')
    if not label:
        return 'No label provided', 400

    files = request.files.getlist('images')
    if not files:
        return 'No files uploaded', 400

    data = load_data()
    success_count = 0
    
    for file in files:
        if file.filename == '':
            continue

        # Create unique filename
        ext = os.path.splitext(file.filename)[1]
        filename = f"{uuid4()}{ext}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # Detect face with RetinaFace
        try:
            faces = RetinaFace.extract_faces(filepath, align=True)
            if not faces:
                os.remove(filepath)
                continue

            face = faces[0]
            embedding = embedder.embeddings([face])[0]
            data['embeddings'].append(embedding)
            data['labels'].append(label)
            data['files'].append(filename)
            success_count += 1
        except Exception as e:
            print(f"Error processing {file.filename}: {str(e)}")
            os.remove(filepath)

    save_data(data)
    
    if success_count == 0:
        return 'No valid faces detected in any images', 400
        
    return f'Successfully uploaded {success_count} faces for {label}'

@app.route('/train', methods=['POST'])
def train():
    data = load_data()
    if len(set(data['labels'])) < 2:
        return 'Need at least two people to train', 400
    
    # Split data with stratification
    X_train, X_val, y_train, y_val = train_test_split(
        data['embeddings'],
        data['labels'],
        test_size=0.2,
        random_state=42,
        stratify=data['labels']
    )
    
    # Initialize SVM with better parameters
    clf = SVC(
        kernel='linear',
        probability=True,
        C=1.0,  # Regularization parameter
        class_weight='balanced',  # Handle class imbalance
        random_state=42
    )
    
    # Add cross-validation
    cv_scores = cross_val_score(clf, X_train, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    
    # Train final model
    clf.fit(X_train, y_train)
    
    # Calculate metrics
    train_acc = accuracy_score(y_train, clf.predict(X_train))
    val_acc = accuracy_score(y_val, clf.predict(X_val))
    
    # Confusion matrix
    y_pred = clf.predict(X_val)
    cm = confusion_matrix(y_val, y_pred)
    
    # Classification report
    report = classification_report(y_val, y_pred, output_dict=True)
    
    # Save model
    joblib.dump(clf, model_path)
    
    # Save enhanced metrics
    metrics = {
        'train_accuracy': train_acc,
        'val_accuracy': val_acc,
        'cv_mean_accuracy': np.mean(cv_scores),
        'cv_std_accuracy': np.std(cv_scores),
        'num_classes': len(set(data['labels'])),
        'num_samples': len(data['labels']),
        'class_distribution': {label: data['labels'].count(label) for label in set(data['labels'])},
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'classifier_params': clf.get_params()
    }
    
    with open(metrics_path, 'wb') as f:
        pickle.dump(metrics, f)
    
    return jsonify({
        'message': 'Model trained successfully',
        'train_accuracy': train_acc,
        'val_accuracy': val_acc,
        'cv_accuracy': f"{np.mean(cv_scores):.2f} ± {np.std(cv_scores):.2f}",
        'num_classes': metrics['num_classes']
    })
    
@app.route('/training_metrics')
def get_training_metrics():
    if not os.path.exists(metrics_path):
        return jsonify({'error': 'No training metrics available'}), 404
    
    with open(metrics_path, 'rb') as f:
        metrics = pickle.load(f)
    
    # Generate class distribution visualization
    plt.figure(figsize=(8, 4))
    plt.bar(metrics['class_distribution'].keys(), metrics['class_distribution'].values())
    plt.title('Class Distribution')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save plot to bytes
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plot_data = base64.b64encode(buf.read()).decode('ascii')
    plt.close()
    
    metrics['class_distribution_plot'] = plot_data
    return jsonify(metrics)

@app.route('/trained_people')
def trained_people():
    data = load_data()
    
    # Group files by label
    people_data = defaultdict(list)
    for label, filename in zip(data['labels'], data['files']):
        people_data[label].append(filename)
    
    return jsonify({
        'people': [{
            'name': label,
            'count': len(files),
            'files': files
        } for label, files in people_data.items()]
    })
    
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Save temporarily for processing
    temp_filename = f"temp_{uuid4()}{os.path.splitext(file.filename)[1]}"
    temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)
    file.save(temp_path)

    try:
        # Use RetinaFace for better face detection
        faces = RetinaFace.extract_faces(temp_path, align=True)
        if not faces:
            return jsonify({'error': 'No face detected in the image'}), 400

        face = faces[0]
        embedding = embedder.embeddings([face])[0]

        if not os.path.exists(model_path):
            return jsonify({'error': 'Model not trained yet'}), 400

        clf = joblib.load(model_path)
        prediction = clf.predict([embedding])[0]
        proba = clf.predict_proba([embedding])[0].max()

        return jsonify({
            'label': prediction, 
            'confidence': float(proba),
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'error': f'Error during prediction: {str(e)}'}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/detect_faces', methods=['POST'])
def detect_faces():
    if 'image' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    temp_filename = f"temp_{uuid4()}{os.path.splitext(file.filename)[1]}"
    temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)
    file.save(temp_path)

    try:
        if not os.path.exists(model_path):
            return jsonify({'error': 'Model not trained yet'}), 400

        # Detect all faces and their bounding boxes using RetinaFace
        detections = RetinaFace.detect_faces(temp_path)
        if not isinstance(detections, dict):
            return jsonify({'error': 'No faces detected'}), 400

        # Extract aligned faces for embeddings
        aligned_faces = RetinaFace.extract_faces(temp_path, align=True)
        if not aligned_faces:
            return jsonify({'error': 'No faces could be aligned'}), 400

        clf = joblib.load(model_path)
        results = []
        identified_labels = set()  # Track already identified people

        for i, (face_id, face_data) in enumerate(detections.items()):
            if i >= len(aligned_faces):  # Safety check
                break

            face_img = aligned_faces[i]
            embedding = embedder.embeddings([face_img])[0]
            prediction = clf.predict([embedding])[0]
            proba = clf.predict_proba([embedding])[0].max()
            confidence = float(proba)

            # Skip if this person is already identified in the image
            if prediction in identified_labels:
                continue

            if confidence >= MIN_CONFIDENCE:
                identified_labels.add(prediction)  # Mark as identified
                results.append({
                    'label': prediction,
                    'confidence': confidence,
                    'box': {
                        'x1': int(face_data['facial_area'][0]),
                        'y1': int(face_data['facial_area'][1]),
                        'x2': int(face_data['facial_area'][2]),
                        'y2': int(face_data['facial_area'][3])
                    }
                })
            else:
                results.append({
                    'label': "Unknown",
                    'confidence': confidence,
                    'box': {
                        'x1': int(face_data['facial_area'][0]),
                        'y1': int(face_data['facial_area'][1]),
                        'x2': int(face_data['facial_area'][2]),
                        'y2': int(face_data['facial_area'][3])
                    }
                })

        return jsonify({'status': 'success', 'faces': results, 'count': len(results)})

    except Exception as e:
        return jsonify({'error': f'Error during detection: {str(e)}'}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == '__main__':
    app.run(debug=True)