import os
import pickle
import traceback
import sys
import shutil
import subprocess
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from utils import extract_features, analyze_severity
from disease_knowledge_base import DISEASE_INSIGHTS, get_dynamic_recommendation
import cv2

app = Flask(__name__)

# Konfigurasi folder upload
UPLOAD_FOLDER = '/static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Limit 16MB
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route('/static/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Load Model Random Forest
try:
    with open('random_forest_model.pkl', 'rb') as f:
        saved_data = pickle.load(f)
        model = saved_data['model']
        categories = saved_data['categories']
        system_accuracy = saved_data.get('system_accuracy', 0)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    categories = []

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/lab')
def lab():
    return render_template('lab.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['file']
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            print("Save Folder:",filepath)
            
            # 1. Prediksi Penyakit
            features = extract_features(filepath)
            image_cv = cv2.imread(filepath)
            image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
            
            features_2d = features.reshape(1, -1)
            prediction_idx = model.predict(features_2d)[0]
            result_name = categories[prediction_idx].replace('_', ' ').title()

            # 2. Severity Analysis (DIKEMBALIKAN)
            severity_data = analyze_severity(image_rgb, result_name)

            # 3. Dynamic Recommendation (DIKEMBALIKAN)
            recom = get_dynamic_recommendation(result_name, severity_data['level'], severity_data['percentage'])
            
            return jsonify({
                'success': True,
                'prediction': result_name,
                'confidence': float(model.predict_proba(features_2d)[0].max() * 100),
                'image_url': f'/static/uploads/{filename}',
                'severity': severity_data,
                'system_accuracy': float(round(system_accuracy * 100, 1)),
                'details': {
                    'cause': recom['disease_info']['pathogen'],
                    'short_term': recom['treatment']['short'],
                    'long_term': recom['treatment']['long'],
                    'note': recom['treatment']['note']
                }
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/save_to_dataset', methods=['POST'])
def save_to_dataset():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'message': 'No file'}), 400
            
        file = request.files['file']
        category = request.form.get('category') # Ambil kategori dari form-data
        
        if file and category:
            # Tentukan folder tujuan di dataset
            target_folder = os.path.join('dataset', category.lower().replace(' ', '_'))
            os.makedirs(target_folder, exist_ok=True)
            
            # Simpan file langsung ke folder dataset
            filename = secure_filename(file.filename)
            save_path = os.path.join(target_folder, filename)
            file.save(save_path)
            
            return jsonify({'success': True, 'message': f'Disimpan ke {category}'})
            
    except Exception as e:
        print(f"Error saving to dataset: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/manual_retrain', methods=['POST'])
def manual_retrain():
    trigger_retrain()
    return jsonify({'success': True, 'message': 'Proses training ulang dimulai di background'})
    
@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16MB'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

def trigger_retrain():
    """Menjalankan model_trainer.py secara otomatis"""
    try:
        python_bin = sys.executable
        subprocess.Popen([python_bin, 'model_trainer.py'])
        print(f"Sistem sedang belajar menggunakan: {python_bin}")
    except Exception as e:
        print(f"Gagal otomatisasi training: {e}")


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)