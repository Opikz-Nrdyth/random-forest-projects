import os
import pickle
import traceback
import sys
import subprocess
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from utils import extract_features, detect_foreign_objects, analyze_severity
from disease_knowledge_base import DISEASE_INSIGHTS, get_dynamic_recommendation

app = Flask(__name__)

# ── Konfigurasi ──────────────────────────────────────────────
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif'}

# ── Load Model ───────────────────────────────────────────────
try:
    with open('random_forest_model.pkl', 'rb') as f:
        saved_data = pickle.load(f)

    model           = saved_data['model']
    categories      = saved_data['categories']
    display_names   = saved_data.get('display_names',
                        [c.replace('_', ' ').title() for c in categories])
    scaler          = saved_data.get('scaler', None)
    system_accuracy = saved_data.get('system_accuracy', 0)
    model_version   = saved_data.get('version', 1)

    # Threshold per kelas (v3+); fallback ke 0.40 untuk model lama
    confidence_thresholds = saved_data.get('confidence_threshold', {})
    if not confidence_thresholds:
        confidence_thresholds = {i: 0.40 for i in range(len(categories))}

    n_features_expected = saved_data.get('n_features', None)

    print(f"[OK] Model v{model_version} berhasil dimuat.")
    print(f"     Kategori  : {categories}")
    print(f"     Akurasi   : {system_accuracy:.2%}")
    print(f"     Fitur     : {n_features_expected}")
    if scaler is None:
        print("[PERINGATAN] Scaler tidak ditemukan. Jalankan ulang model_trainer.py.")

except Exception as e:
    print(f"[ERROR] Gagal memuat model: {e}")
    model = scaler = None
    categories = display_names = []
    system_accuracy = 0
    confidence_thresholds = {}
    n_features_expected = None
    saved_data = {}


# ── Helper ───────────────────────────────────────────────────

def _get_accuracy_status(confidence: float) -> str:
    if confidence > 85:
        return "Sangat Tinggi"
    elif confidence > 70:
        return "Tinggi"
    elif confidence > 50:
        return "Cukup"
    return "Rendah"


def _scale_features(features):
    """Terapkan scaler jika tersedia."""
    if scaler is not None:
        return scaler.transform(features.reshape(1, -1))
    return features.reshape(1, -1)


def _check_feature_mismatch(features) -> str | None:
    """
    Periksa apakah jumlah fitur cocok dengan yang diharapkan model.
    Return pesan error jika mismatch, None jika OK.
    """
    if n_features_expected is not None and len(features) != n_features_expected:
        return (
            f"Mismatch fitur: model butuh {n_features_expected} fitur, "
            f"tapi extract_features menghasilkan {len(features)} fitur. "
            "Pastikan utils.py sinkron dengan model yang dimuat, "
            "lalu jalankan ulang model_trainer.py."
        )
    return None


def _is_confident_enough(prediction_idx: int, confidence: float) -> bool:
    """
    Bandingkan confidence dengan threshold per kelas yang tersimpan di model.
    """
    threshold_pct = confidence_thresholds.get(prediction_idx, 0.40) * 100
    return confidence >= threshold_pct


# ── Routes ───────────────────────────────────────────────────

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
        # ── Validasi file ────────────────────────────────────
        if 'file' not in request.files:
            return jsonify({'error': 'Tidak ada file yang diupload'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'Tidak ada file yang dipilih'}), 400

        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in ALLOWED_EXTENSIONS:
            return jsonify({'error': 'Format file tidak didukung. Gunakan JPG, PNG, atau GIF'}), 400

        # ── Simpan file ──────────────────────────────────────
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        print(f"[Upload] File disimpan: {filepath}")

        # ── Baca gambar ──────────────────────────────────────
        import cv2
        image = cv2.imread(filepath)
        if image is None:
            return jsonify({'error': 'File gambar tidak bisa dibaca'}), 400
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # ── Deteksi objek asing ──────────────────────────────
        foreign = detect_foreign_objects(image_rgb)
        print(f"[Foreign] {foreign}")
        if foreign.get('detected', False):
            return jsonify({
                'warning': True,
                'message': foreign.get('message', 'Terdeteksi objek asing dalam gambar.'),
                'details': foreign
            })

        # ── Cek model ────────────────────────────────────────
        if model is None:
            return jsonify({'error': 'Model belum dimuat. Jalankan model_trainer.py terlebih dahulu.'}), 500

        # ── Ekstraksi fitur ──────────────────────────────────
        features = extract_features(filepath)
        if features is None:
            return jsonify({'error': 'Gagal mengekstrak fitur dari gambar'}), 400

        # ── Cek mismatch fitur ───────────────────────────────
        mismatch_err = _check_feature_mismatch(features)
        if mismatch_err:
            print(f"[ERROR] {mismatch_err}")
            return jsonify({'error': mismatch_err}), 500

        features_scaled = _scale_features(features)

        # ── Prediksi utama ───────────────────────────────────
        prediction_idx = model.predict(features_scaled)[0]
        probabilities  = model.predict_proba(features_scaled)[0]
        confidence     = float(probabilities[prediction_idx] * 100)

        result_raw   = categories[prediction_idx]
        result_clean = display_names[prediction_idx] if prediction_idx < len(display_names) \
                       else result_raw.replace('_', ' ').title()

        print(f"[Predict] {result_clean}  confidence={confidence:.1f}%")

        # ── Top-3 prediksi ───────────────────────────────────
        top3_idx = np.argsort(probabilities)[::-1][:3]
        top3 = [
            {
                'disease': display_names[i] if i < len(display_names)
                           else categories[i].replace('_', ' ').title(),
                'probability': round(float(probabilities[i] * 100), 1)
            }
            for i in top3_idx
        ]

        # ── Guard: confidence vs threshold per kelas ─────────
        confident_enough = _is_confident_enough(prediction_idx, confidence)
        low_confidence   = not confident_enough or confidence < 40

        # Jika confidence sangat rendah, tampilkan peringatan eksplisit
        if confidence < 30:
            return jsonify({
                'warning': True,
                'message': (
                    f"Model tidak cukup yakin dengan prediksi ini "
                    f"(confidence hanya {confidence:.1f}%). "
                    "Coba foto ulang dengan pencahayaan lebih baik, "
                    "background bersih, dan fokus pada area yang terinfeksi."
                ),
                'top3': top3,
                'confidence': round(confidence, 1),
                'image_url': f'/static/uploads/{filename}'
            })

        # ── Analisis keparahan ───────────────────────────────
        try:
            severity = analyze_severity(image_rgb, result_clean)
        except Exception as e:
            print(f"[Severity] Error: {e}")
            severity = {
                'level': 'Tidak diketahui',
                'percentage': 0,
                'color': '#6b7280',
                'needs_immediate_action': False
            }

        # ── Rekomendasi dinamis ──────────────────────────────
        try:
            recommendations = get_dynamic_recommendation(
                result_clean,
                severity.get('level', 'Ringan'),
                severity.get('percentage', 0)
            )
        except Exception as e:
            print(f"[Recommendations] Error: {e}")
            recommendations = {
                'disease_info': {'pathogen': 'Informasi tidak tersedia'},
                'treatment': {
                    'short': 'Konsultasi dengan ahli pertanian',
                    'long': 'Lakukan observasi lebih lanjut',
                    'note': ''
                }
            }

        # ── Susun response ───────────────────────────────────
        image_url  = f'/static/uploads/{filename}'
        acc_status = _get_accuracy_status(confidence)

        return jsonify({
            'success': True,
            'prediction': str(result_clean),
            'confidence': float(confidence),
            'accuracy_status': acc_status,
            'low_confidence': low_confidence,
            'system_accuracy': float(round(system_accuracy * 100, 1)),
            'image_url': image_url,
            'top3': top3,
            'severity': {
                'level': str(severity['level']),
                'percentage': float(severity['percentage']),
                'color': str(severity['color']),
                'needs_immediate_action': bool(severity['needs_immediate_action'])
            },
            'recommendations': recommendations
        })

    except Exception as e:
        print(f"[ERROR] Unexpected: {e}")
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/save_to_dataset', methods=['POST'])
def save_to_dataset():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'message': 'Tidak ada file'}), 400

        file     = request.files['file']
        category = request.form.get('category', '').lower().replace(' ', '_')

        if not file or not category:
            return jsonify({'success': False, 'message': 'File atau kategori tidak ada'}), 400

        target_folder = os.path.join('dataset', category)
        os.makedirs(target_folder, exist_ok=True)

        filename  = secure_filename(file.filename)
        save_path = os.path.join(target_folder, filename)
        file.save(save_path)

        return jsonify({'success': True, 'message': f'Disimpan ke kategori {category}'})

    except Exception as e:
        print(f"[save_to_dataset] Error: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/manual_retrain', methods=['POST'])
def manual_retrain():
    try:
        _trigger_retrain()
        return jsonify({'success': True, 'message': 'Training ulang dimulai di background'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/model_info', methods=['GET'])
def model_info():
    return jsonify({
        'version':              saved_data.get('version', 1) if model else 0,
        'n_features':           saved_data.get('n_features', 'unknown') if model else 0,
        'categories':           display_names,
        'system_accuracy':      round(system_accuracy * 100, 1),
        'cv_mean':              round(saved_data.get('cv_mean', 0) * 100, 1) if model else 0,
        'has_scaler':           scaler is not None,
        'use_ensemble':         saved_data.get('use_ensemble', False),
        'confidence_thresholds': {
            display_names[k]: round(v * 100, 1)
            for k, v in confidence_thresholds.items()
            if k < len(display_names)
        }
    })


# ── Error handlers ────────────────────────────────────────────

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File terlalu besar. Maksimum 16MB'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint tidak ditemukan'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500


# ── Helpers ───────────────────────────────────────────────────

def _trigger_retrain():
    python_bin = sys.executable
    subprocess.Popen([python_bin, 'model_trainer.py'])
    print(f"[Retrain] Dimulai menggunakan: {python_bin}")


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)