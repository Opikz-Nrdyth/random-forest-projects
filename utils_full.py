import cv2
import numpy as np
from PIL import Image
import os

def extract_features(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None: return None
        img = cv2.resize(img, (128, 128))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Langsung ambil 4 fitur yang digunakan model
        g_mean = np.mean(img[:,:,1])
        mean_gray = np.mean(gray)
        std_gray = np.std(gray)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (128 * 128)
        
        return np.array([g_mean, mean_gray, std_gray, edge_density])
    except Exception as e:
        return None


def detect_foreign_objects(image):
    try:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        h, w = image.shape[:2]
        total_pixels = h * w
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # --- TAHAP 1: PENGECEKAN ENTITAS TANAMAN (GREEN RATIO) ---
        # Daun kangkung (sehat/sakit) harus memiliki komponen warna hijau/kuning.
        lower_green = np.array([25, 20, 20])
        upper_green = np.array([95, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        green_percentage = (np.sum(green_mask > 0) / total_pixels) * 100
        
        if green_percentage <= 14: 
            return {
                'detected': True,
                'type': 'not_a_plant',
                'message': f"Objek Bukan Tanaman! (Kandungan hijau hanya {green_percentage:.1f}%). Sistem mendeteksi ini sebagai benda mati atau stiker."
            }

        # --- TAHAP 2: PENGECEKAN OBJEK MANUSIA (SKIN DETECTION) ---
        # Menghindari tangan coklat dideteksi sebagai 'Brown Spot'.
        lower_skin = np.array([0, 20, 70])
        upper_skin = np.array([20, 150, 255])
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_percentage = (np.sum(skin_mask > 0) / total_pixels) * 100
        
        if skin_percentage > 12: 
            return {
                'detected': True,
                'type': 'human_interference',
                'message': "Terdeteksi Tangan/Kulit! Mohon jangan memegang daun saat memfoto agar tidak mengganggu akurasi AI."
            }

        # --- TAHAP 3: PENGECEKAN KOMPLEKSITAS LATAR (NOISE/STONES) ---
        # Menggunakan Canny Edge untuk melihat apakah latar belakang terlalu kotor (batu/serangga).
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / total_pixels
        
        if edge_density > 0.15: # Jika terlalu banyak garis tajam di luar area hijau
            return {
                'detected': True,
                'type': 'high_noise',
                'message': "Latar Belakang Terlalu Ramai! Bersihkan area sekitar daun dari batu atau benda kecil lainnya."
            }

        return {'detected': False}
        
    except Exception as e:
        return {'detected': False, 'error': str(e)}


def analyze_severity(image, disease_name):
    """
    Analisis tingkat keparahan berdasarkan luas area yang terinfeksi
    """
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Segmentasi sederhana untuk area yang terinfeksi
        # Gunakan threshold adaptif
        binary = cv2.adaptiveThreshold(gray, 255, 
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 11, 2)
        
        # Bersihkan noise
        kernel = np.ones((3,3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Hitung persentase area yang mungkin terinfeksi
        total_pixels = binary.shape[0] * binary.shape[1]
        infected_pixels = np.sum(binary > 0)
        infection_percentage = (infected_pixels / total_pixels) * 100
        
        # Batasi persentase agar tidak terlalu ekstrim
        infection_percentage = min(infection_percentage, 80)
        
        # Tentukan tingkat keparahan
        if infection_percentage < 15:
            severity = "Ringan"
            color = "#10b981"  # Hijau
        elif infection_percentage < 30:
            severity = "Sedang"
            color = "#f59e0b"  # Oranye
        else:
            severity = "Parah"
            color = "#ef4444"  # Merah
        
        return {
            'level': severity,
            'percentage': round(infection_percentage, 1),
            'color': color,
            'needs_immediate_action': infection_percentage > 25
        }
        
    except Exception as e:
        print(f"Error in analyze_severity: {e}")
        return {
            'level': "Ringan",
            'percentage': 5,
            'color': "#10b981",
            'needs_immediate_action': False
        }

