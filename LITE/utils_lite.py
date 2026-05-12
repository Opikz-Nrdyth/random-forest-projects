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
        
        g_mean = np.mean(img[:,:,1])
        mean_gray = np.mean(gray)
        std_gray = np.std(gray)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (128 * 128)
        
        return np.array([g_mean, mean_gray, std_gray, edge_density])
    except Exception:
        return None

def analyze_severity(image, disease_name):
    """Menghitung persentase area terinfeksi"""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        binary = cv2.adaptiveThreshold(gray, 255, 
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 11, 2)
        
        kernel = np.ones((3,3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        total_pixels = binary.shape[0] * binary.shape[1]
        infected_pixels = np.sum(binary > 0)
        infection_percentage = (infected_pixels / total_pixels) * 100

        infection_percentage = min(infection_percentage, 80)
        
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
            'needs_immediate_action': bool(infection_percentage > 25)
        }
    except:
        print(f"Error in analyze_severity: {e}")
        return {
            'level': "Ringan",
            'percentage': 5,
            'color': "#10b981",
            'needs_immediate_action': False
        }