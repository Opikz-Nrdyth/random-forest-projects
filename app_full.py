import os
import pickle
import traceback
import sys
import shutil
import subprocess
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from utils import extract_features, detect_foreign_objects, analyze_severity
from disease_knowledge_base import DISEASE_INSIGHTS, get_dynamic_recommendation

app = Flask(__name__)

# Konfigurasi folder upload
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Limit 16MB
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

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
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        # Validasi file type
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.gif'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({'error': 'File type not allowed. Please upload JPG, PNG, or GIF'}), 400

        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            print(f"File saved: {filepath}")

            # Baca gambar untuk analisis tambahan
            try:
                import cv2
                image = cv2.imread(filepath)
                if image is None:
                    return jsonify({'error': 'Could not read image file'}), 400
                    
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # 1. Deteksi Object Asing
                foreign_objects = detect_foreign_objects(image_rgb)
                print(f"Foreign objects detection: {foreign_objects}")
                
                # Jika terdeteksi object asing, return warning
                if foreign_objects.get('detected', False):
                    return jsonify({
                        'warning': True,
                        'message': f"Terdeteksi {foreign_objects.get('type', 'objek asing')} dalam gambar. Mohon upload foto daun yang jelas tanpa objek lain.",
                        'details': foreign_objects
                    })
            except Exception as e:
                print(f"Error in image analysis: {e}")
                traceback.print_exc()
                # Continue with prediction even if foreign object detection fails

            # 2. Ekstraksi fitur dan Prediksi
            try:
                features = extract_features(filepath)
                if features is None:
                    return jsonify({'error': 'Could not extract features from image'}), 400
                
                if model is None:
                    return jsonify({'error': 'Model not loaded properly'}), 500
                
                # Random Forest butuh 2D array (1, n_features)
                features_2d = features.reshape(1, -1)
                prediction_idx = model.predict(features_2d)[0]
                
                # Get probabilities if available
                try:
                    probabilities = model.predict_proba(features_2d)[0]
                    confidence = float(max(probabilities) * 100)
                except:
                    confidence = 85.0  # Default confidence
                
                result = categories[prediction_idx]
                clean_result = result.replace('_', ' ').title()
                print(f"Prediction: {clean_result}, Confidence: {confidence}")
                
                # 3. Analisis Tingkat Keparahan
                try:
                    severity_analysis = analyze_severity(image_rgb, clean_result)
                except Exception as e:
                    print(f"Error in severity analysis: {e}")
                    severity_analysis = {
                        'level': "Tidak diketahui",
                        'percentage': 0,
                        'color': "#6b7280",
                        'needs_immediate_action': False
                    }
                
                # 4. Dapatkan rekomendasi dinamis
                try:
                    recommendations = get_dynamic_recommendation(
                        clean_result, 
                        severity_analysis.get('level', 'Ringan'),
                        severity_analysis.get('percentage', 0)
                    )
                except Exception as e:
                    print(f"Error getting recommendations: {e}")
                    recommendations = {
                        'disease_info': {'pathogen': 'Informasi tidak tersedia'},
                        'treatment': {'short': 'Konsultasi dengan ahli pertanian', 'long': 'Lakukan observasi lebih lanjut', 'note': ''}
                    }
                
                # Buat URL untuk gambar 
                image_url = f'/static/uploads/{filename}'

                if confidence > 85:
                    acc_status = "Sangat Tinggi"
                elif confidence > 70:
                    acc_status = "Tinggi"
                elif confidence > 50:
                    acc_status = "Cukup"
                else:
                    acc_status = "Rendah"

                    
                return jsonify({
                    'success': True,
                    'prediction': str(clean_result),
                    'confidence': float(confidence),
                    'accuracy_status': acc_status,
                    'system_accuracy': float(round(system_accuracy * 100, 1)),
                    'image_url': image_url,
                    'severity': {
                        'level': str(severity_analysis['level']),
                        'percentage': float(severity_analysis['percentage']),
                        'color': str(severity_analysis['color']),
                        'needs_immediate_action': bool(severity_analysis['needs_immediate_action']) # Konversi ke bool standar
                    },
                    'recommendations': recommendations
                })
                
            except Exception as e:
                print(f"Error in prediction: {e}")
                traceback.print_exc()
                return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
    
    except Exception as e:
        print(f"Unexpected error: {e}")
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500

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