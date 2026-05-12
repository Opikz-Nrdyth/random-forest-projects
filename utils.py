# pyrefly: ignore [missing-import]
import cv2
import numpy as np
from PIL import Image
import os

# ============================================================
#  FEATURE EXTRACTION — v5
#  Perubahan dari v4:
#    - ADDED: fitur warna disease-specific (brown, gray, yellow-edge) → 3 fitur
#    - ADDED: statistik bentuk blob (elongasi, solidity, narrow_ratio) → 6 fitur
#    - ADDED: distribusi lesi tepi vs tengah daun → 3 fitur
#    - ADDED: energi gradien directional (horiz vs vert) → 4 fitur
#  Total: FIXED 80 fitur (naik dari 64)
#  ⚠️  WAJIB retrain model setelah perubahan ini
# ============================================================

# Konstanta warna disease-specific (HSV)
# Brown Spot: bercak coklat-oranye tua dengan pusat putih
BROWN_LOWER = np.array([5, 40, 30])
BROWN_UPPER = np.array([25, 255, 200])

# Leaf Blast: bercak abu-abu/putih dengan tepi coklat (diamond-shaped)
GRAY_LOWER = np.array([0, 0, 100])
GRAY_UPPER = np.array([180, 50, 240])

# Bacterial Blight: lesi kuning-putih di tepi, watersoaked
YELLOW_LOWER = np.array([20, 30, 100])
YELLOW_UPPER = np.array([40, 255, 255])


def extract_features(image_path):
    """
    Ekstrak TEPAT 64 fitur dari gambar daun untuk klasifikasi penyakit.

    Breakdown fitur:
      - 16  : histogram hue (HSV)
      - 8   : histogram saturation
      - 8   : histogram value
      - 6   : mean + std per channel RGB
      - 4   : statistik HSV (mean & std H dan S)
      - 4   : GLCM (contrast, homogeneity, energy, correlation)
      - 10  : LBP histogram (tekstur lokal)
      - 3   : edge density, spot ratio, blob count
      - 5   : fitur spasial (lesion location, gradient arah, aspect ratio)
    ──────────────────────────────────────────────────────────
      Total : 64 fitur (FIXED — tidak berubah apapun kondisinya)
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None

        img = cv2.resize(img, (128, 128))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv     = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # ── 1. HISTOGRAM WARNA HSV (32 fitur) ──────────────────
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [8],  [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [8],  [0, 256]).flatten()
        h_hist = h_hist / (h_hist.sum() + 1e-7)
        s_hist = s_hist / (s_hist.sum() + 1e-7)
        v_hist = v_hist / (v_hist.sum() + 1e-7)

        # ── 2. STATISTIK WARNA RGB (6 fitur) ───────────────────
        r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
        rgb_stats = np.array([
            r.mean(), g.mean(), b.mean(),
            r.std(),  g.std(),  b.std()
        ])

        # ── 3. STATISTIK HSV (4 fitur) ─────────────────────────
        h_ch = hsv[:, :, 0].astype(float)
        s_ch = hsv[:, :, 1].astype(float)
        hsv_stats = np.array([
            h_ch.mean(), h_ch.std(),
            s_ch.mean(), s_ch.std()
        ])

        # ── 4. GLCM (TEPAT 4 fitur — fallback konsisten) ───────
        try:
            from skimage.feature import graycomatrix, graycoprops
            glcm = graycomatrix(
                gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                levels=256, symmetric=True, normed=True
            )
            glcm_feats = np.array([
                float(graycoprops(glcm, 'contrast').mean()),
                float(graycoprops(glcm, 'homogeneity').mean()),
                float(graycoprops(glcm, 'energy').mean()),
                float(graycoprops(glcm, 'correlation').mean())
            ])
        except Exception:
            # Fallback konsisten: selalu 4 nilai numerik
            gy = np.abs(np.diff(gray.astype(float), axis=0))
            gx = np.abs(np.diff(gray.astype(float), axis=1))
            glcm_feats = np.array([
                float(gy.mean()),           # contrast proxy
                float(1.0 / (1.0 + gy.mean())),  # homogeneity proxy
                float(gray.std() / 255.0),  # energy proxy
                float(gray.mean() / 255.0)  # correlation proxy
            ])

        # ── 5. LBP (TEPAT 10 fitur — fallback konsisten) ───────
        try:
            from skimage.feature import local_binary_pattern
            lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
            lbp_hist = lbp_hist.astype(float)
            lbp_hist = lbp_hist / (lbp_hist.sum() + 1e-7)
        except Exception:
            lbp_hist = np.zeros(10, dtype=float)

        # ── 6. FITUR TEPI & BERCAK (3 fitur) ───────────────────
        edges        = cv2.Canny(gray, 50, 150)
        edge_density = float(np.sum(edges > 0)) / (128 * 128)

        median_val  = float(np.median(gray))
        dark_pixels = float(np.sum(gray < median_val * 0.6))
        spot_ratio  = dark_pixels / (128 * 128)

        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        significant_blobs = sum(1 for c in contours if cv2.contourArea(c) > 50)
        blob_count_norm   = min(float(significant_blobs) / 50.0, 1.0)

        shape_feats = np.array([edge_density, spot_ratio, blob_count_norm])

        # ── 7. FITUR SPASIAL (5 fitur) ─────────────────────────
        H, W = gray.shape

        lower_healthy_hsv = np.array([30, 40, 40])
        upper_healthy_hsv = np.array([85, 255, 255])
        healthy_mask = cv2.inRange(hsv, lower_healthy_hsv, upper_healthy_hsv)
        sick_mask    = cv2.bitwise_not(healthy_mask)

        total_sick = float(np.sum(sick_mask > 0)) + 1e-7

        top_zone         = sick_mask[:H//4, :]
        lesion_tip_ratio = float(np.sum(top_zone > 0)) / total_sick

        bot_zone         = sick_mask[3*H//4:, :]
        lesion_bot_ratio = float(np.sum(bot_zone > 0)) / total_sick

        left_zone    = sick_mask[:, :W//10]
        right_zone   = sick_mask[:, 9*W//10:]
        edge_lesion_ratio = float(
            np.sum(left_zone > 0) + np.sum(right_zone > 0)
        ) / total_sick

        col_means    = gray.mean(axis=1).astype(float)
        col_means_n  = col_means / (col_means.max() + 1e-7)
        vert_grad    = float(col_means_n[:H//2].mean() - col_means_n[H//2:].mean())

        large_contours = [c for c in contours if cv2.contourArea(c) > 100]
        if large_contours:
            largest = max(large_contours, key=cv2.contourArea)
            _, (bw, bh), _ = cv2.minAreaRect(largest)
            aspect = float(max(bw, bh)) / (min(bw, bh) + 1e-7)
            aspect_norm = min(aspect / 10.0, 1.0)
        else:
            aspect_norm = 0.5

        spatial_feats = np.array([
            lesion_tip_ratio,
            lesion_bot_ratio,
            edge_lesion_ratio,
            vert_grad,
            aspect_norm
        ])

        # ── 8. WARNA DISEASE-SPECIFIC (3 fitur) ─────────────────
        # Brown Spot: piksel coklat/oranye
        brown_mask        = cv2.inRange(hsv, BROWN_LOWER, BROWN_UPPER)
        gray_mask         = cv2.inRange(hsv, GRAY_LOWER,  GRAY_UPPER)
        yellow_mask       = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
        brown_ratio       = float(np.sum(brown_mask  > 0)) / (128 * 128)
        gray_ratio        = float(np.sum(gray_mask   > 0)) / (128 * 128)
        # Kuning di tepi kiri-kanan: khas Bacterial Blight
        _ew               = max(W // 6, 1)
        _ye               = yellow_mask.copy()
        _ye[:, _ew : W - _ew] = 0
        yellow_edge_ratio = float(np.sum(_ye > 0)) / (128 * 128)
        disease_color_feats = np.array([brown_ratio, gray_ratio, yellow_edge_ratio])

        # ── 9. STATISTIK BENTUK BLOB (6 fitur) ──────────────────
        _elongs, _solids, _areas = [], [], []
        for _c in contours:
            _ac = cv2.contourArea(_c)
            if _ac < 30:
                continue
            _areas.append(_ac)
            _, (_bw, _bh), _ = cv2.minAreaRect(_c)
            _elongs.append(max(_bw, _bh) / (min(_bw, _bh) + 1e-7))
            _hull = cv2.convexHull(_c)
            _solids.append(_ac / (cv2.contourArea(_hull) + 1e-7))
        mean_elong   = float(np.mean(_elongs)) if _elongs else 1.0
        std_elong    = float(np.std(_elongs))  if _elongs else 0.0
        mean_solid   = float(np.mean(_solids)) if _solids else 1.0
        area_mean_n  = float(np.mean(_areas))  / (128 * 128) if _areas else 0.0
        area_std_n   = float(np.std(_areas))   / (128 * 128) if _areas else 0.0
        # Narrow Brown Spot: banyak blob sangat memanjang (>3:1)
        narrow_ratio = float(sum(1 for e in _elongs if e > 3.0)) / (len(_elongs) + 1e-7)
        blob_shape_feats = np.array([
            min(mean_elong / 10.0, 1.0),
            min(std_elong  /  5.0, 1.0),
            mean_solid,
            min(area_mean_n * 100, 1.0),
            min(area_std_n  * 100, 1.0),
            narrow_ratio
        ])

        # ── 10. DISTRIBUSI LESI TEPI vs TENGAH (3 fitur) ────────
        # Ujung atas daun: khas Leaf Scald
        _top10       = sick_mask[: max(H // 10, 1), :]
        top10_lesion = float(np.sum(_top10 > 0)) / total_sick
        # Margin kiri-kanan sempit: khas Bacterial Blight
        _m = max(W // 10, 1)
        _margin = np.zeros_like(sick_mask)
        _margin[:, :_m]     = sick_mask[:, :_m]
        _margin[:, W - _m:] = sick_mask[:, W - _m:]
        margin_ratio   = float(np.sum(_margin > 0)) / total_sick
        # Kepadatan lesi di pusat gambar
        _cy1, _cy2     = H // 4, 3 * H // 4
        _cx1, _cx2     = W // 4, 3 * W // 4
        center_density = float(np.sum(sick_mask[_cy1:_cy2, _cx1:_cx2] > 0)) / total_sick
        edge_dist_feats = np.array([top10_lesion, margin_ratio, center_density])

        # ── 11. ENERGI GRADIEN DIRECTIONAL (4 fitur) ────────────
        _sx       = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        _sy       = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        _gmag     = np.sqrt(_sx ** 2 + _sy ** 2)
        _gmax     = _gmag.max() + 1e-7
        _gang     = np.arctan2(np.abs(_sy), np.abs(_sx))  # 0 … π/2
        _hm       = _gang < (np.pi / 8)
        _vm       = _gang > (3 * np.pi / 8)
        h_energy  = float(np.mean(_gmag[_hm])) / _gmax if _hm.any() else 0.0
        v_energy  = float(np.mean(_gmag[_vm])) / _gmax if _vm.any() else 0.0
        tot_energy = float(_gmag.mean()) / _gmax
        anisotropy = abs(h_energy - v_energy) / (h_energy + v_energy + 1e-7)
        gradient_feats = np.array([h_energy, v_energy, tot_energy, anisotropy])

        # ── GABUNGKAN SEMUA FITUR ────────────────────────────────
        features = np.concatenate([
            h_hist,              # 16
            s_hist,              # 8
            v_hist,              # 8
            rgb_stats,           # 6
            hsv_stats,           # 4
            glcm_feats,          # 4
            lbp_hist,            # 10
            shape_feats,         # 3
            spatial_feats,       # 5
            disease_color_feats, # 3
            blob_shape_feats,    # 6
            edge_dist_feats,     # 3
            gradient_feats       # 4
        ])  # Total: 80 fitur

        # Sanity check
        assert len(features) == 80, f"Feature count mismatch: {len(features)} != 80"

        return features.astype(np.float32)

    except Exception as e:
        print(f"[extract_features] Error: {e}")
        return None


# ============================================================
#  FOREIGN OBJECT DETECTION — v3 (tidak berubah dari v3)
# ============================================================

def detect_foreign_objects(image):
    """
    Deteksi gangguan dengan logika berlapis:
      1. Cek struktur daun
      2. Cek tangan/kulit (hanya jika daun minim)
      3. Cek noise background
    """
    try:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        h, w         = image.shape[:2]
        total_pixels = h * w
        hsv          = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        gray         = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        green_mask        = cv2.inRange(hsv, np.array([25, 20, 30]),  np.array([95, 255, 255]))
        yellow_brown_mask = cv2.inRange(hsv, np.array([8, 20, 40]),   np.array([35, 255, 255]))
        gray_white_mask   = cv2.inRange(hsv, np.array([0, 0, 150]),   np.array([180, 40, 255]))

        leaf_mask = cv2.bitwise_or(green_mask, yellow_brown_mask)
        leaf_mask = cv2.bitwise_or(leaf_mask,  gray_white_mask)
        leaf_pct  = (np.sum(leaf_mask > 0) / total_pixels) * 100

        if leaf_pct < 8.0:
            return {
                'detected': True,
                'type': 'not_a_plant',
                'message': (
                    f"Gambar tidak terdeteksi sebagai daun tanaman "
                    f"(area daun hanya {leaf_pct:.1f}%). "
                    "Pastikan foto fokus pada daun padi."
                )
            }

        skin_mask = cv2.inRange(hsv, np.array([0, 30, 80]), np.array([20, 170, 255]))
        skin_pct  = (np.sum(skin_mask > 0) / total_pixels) * 100
        green_pct = (np.sum(green_mask > 0) / total_pixels) * 100

        if skin_pct > 20 and green_pct < 20:
            return {
                'detected': True,
                'type': 'human_interference',
                'message': (
                    "Terdeteksi tangan/kulit dalam gambar. "
                    "Letakkan daun di permukaan datar dan foto dari atas "
                    "tanpa memegang daun."
                )
            }

        non_leaf_mask   = cv2.bitwise_not(leaf_mask)
        edges           = cv2.Canny(gray, 80, 180)
        bg_edges        = cv2.bitwise_and(edges, edges, mask=non_leaf_mask)
        bg_pixels       = float(np.sum(non_leaf_mask > 0)) + 1e-7
        bg_edge_density = float(np.sum(bg_edges > 0)) / bg_pixels

        if bg_edge_density > 0.25:
            return {
                'detected': True,
                'type': 'high_noise',
                'message': (
                    "Latar belakang terlalu ramai. "
                    "Foto daun di atas kertas putih atau permukaan bersih "
                    "untuk hasil terbaik."
                )
            }

        return {'detected': False}

    except Exception as e:
        return {'detected': False, 'error': str(e)}


# ============================================================
#  SEVERITY ANALYSIS — v4
#  Improved: disease-specific color thresholds
# ============================================================

def analyze_severity(image, disease_name):
    """
    Estimasi persentase area yang terinfeksi.
    Setiap penyakit punya pola warna berbeda, sehingga threshold disesuaikan.
    """
    try:
        if 'healthy' in disease_name.lower() or 'sehat' in disease_name.lower():
            return {
                'level': 'Ringan',
                'percentage': 2.0,
                'color': '#10b981',
                'needs_immediate_action': False
            }

        hsv          = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        h, w         = image.shape[:2]
        total_pixels = h * w

        # Mask piksel sehat (hijau segar)
        lower_healthy = np.array([30, 40, 40])
        upper_healthy = np.array([85, 255, 255])
        healthy_mask    = cv2.inRange(hsv, lower_healthy, upper_healthy)
        infected_pixels = total_pixels - np.sum(healthy_mask > 0)

        infection_pct = (infected_pixels / total_pixels) * 100

        # Koreksi per jenis penyakit:
        # Leaf Blast cenderung memiliki area abu/putih yang bukan "sakit" tapi background
        if 'blast' in disease_name.lower():
            # Hitung abu-abu/putih juga sebagai potensi background
            bg_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 30, 255]))
            bg_pct  = float(np.sum(bg_mask > 0)) / total_pixels * 100
            # Koreksi: background putih bukan lesi
            infection_pct = max(infection_pct - bg_pct * 0.5, 5.0)

        infection_pct = float(np.clip(infection_pct, 5.0, 75.0))

        if infection_pct < 20:
            level = 'Ringan'
            color = '#10b981'
        elif infection_pct < 45:
            level = 'Sedang'
            color = '#f59e0b'
        else:
            level = 'Parah'
            color = '#ef4444'

        return {
            'level': level,
            'percentage': round(infection_pct, 1),
            'color': color,
            'needs_immediate_action': infection_pct > 40
        }

    except Exception as e:
        print(f"[analyze_severity] Error: {e}")
        return {
            'level': 'Ringan',
            'percentage': 5.0,
            'color': '#10b981',
            'needs_immediate_action': False
        }