"""
model_trainer.py — v4
Perubahan utama dari v3:
  1. Sinkron dengan utils.py v5 (80 fitur, naik dari 64)
  2. Tambah fitur warna disease-specific, bentuk blob, distribusi lesi, gradien
  3. Augmentasi: flip H + V (tidak berubah)
  4. Ensemble RF + SVM + GB (tidak berubah)
  5. Threshold confidence per kelas disimpan ke .pkl
  6. Confusion matrix disimpan ke confusion_matrix.png
"""

import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from utils import (
    extract_features,
    BROWN_LOWER, BROWN_UPPER,
    GRAY_LOWER,  GRAY_UPPER,
    YELLOW_LOWER, YELLOW_UPPER,
)
# pyrefly: ignore [missing-import]
import cv2

# ── Konfigurasi ─────────────────────────────────────────────
DATASET_PATH = 'dataset'
MODEL_OUTPUT  = 'random_forest_model.pkl'
USE_AUGMENTATION = True   # Flip gambar untuk perbanyak data
USE_ENSEMBLE     = True   # Gabungkan RF + SVM + GB untuk akurasi lebih baik

CATEGORIES = [
    'bacterial_leaf_blight',
    'brown_spot',
    'healthy',
    'leaf_blast',
    'leaf_scald',
    'narrow_brown_spot'
]

DISPLAY_NAMES = [c.replace('_', ' ').title() for c in CATEGORIES]

# ── Fungsi Augmentasi ────────────────────────────────────────
def extract_features_from_array(img_bgr):
    """
    Ekstrak fitur langsung dari numpy array BGR (tanpa tulis file).
    Duplikasi logika extract_features() tapi menerima array, bukan path.
    """
    try:
        import numpy as np
        img = cv2.resize(img_bgr, (128, 128))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv     = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # 1. Histogram HSV
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [8],  [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [8],  [0, 256]).flatten()
        h_hist /= h_hist.sum() + 1e-7
        s_hist /= s_hist.sum() + 1e-7
        v_hist /= v_hist.sum() + 1e-7

        # 2. RGB stats
        r, g, b = img_rgb[:,:,0], img_rgb[:,:,1], img_rgb[:,:,2]
        rgb_stats = np.array([r.mean(), g.mean(), b.mean(),
                               r.std(),  g.std(),  b.std()])

        # 3. HSV stats
        h_ch = hsv[:,:,0].astype(float)
        s_ch = hsv[:,:,1].astype(float)
        hsv_stats = np.array([h_ch.mean(), h_ch.std(), s_ch.mean(), s_ch.std()])

        # 4. GLCM (tepat 4 fitur)
        try:
            from skimage.feature import graycomatrix, graycoprops
            glcm = graycomatrix(gray, distances=[1],
                                angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                                levels=256, symmetric=True, normed=True)
            glcm_feats = np.array([
                float(graycoprops(glcm, 'contrast').mean()),
                float(graycoprops(glcm, 'homogeneity').mean()),
                float(graycoprops(glcm, 'energy').mean()),
                float(graycoprops(glcm, 'correlation').mean())
            ])
        except Exception:
            gy = np.abs(np.diff(gray.astype(float), axis=0))
            glcm_feats = np.array([
                float(gy.mean()),
                float(1.0 / (1.0 + gy.mean())),
                float(gray.std() / 255.0),
                float(gray.mean() / 255.0)
            ])

        # 5. LBP (tepat 10 fitur)
        try:
            from skimage.feature import local_binary_pattern
            lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
            lbp_hist = lbp_hist.astype(float)
            lbp_hist /= lbp_hist.sum() + 1e-7
        except Exception:
            lbp_hist = np.zeros(10, dtype=float)

        # 6. Edge & blob
        edges        = cv2.Canny(gray, 50, 150)
        edge_density = float(np.sum(edges > 0)) / (128 * 128)
        median_val   = float(np.median(gray))
        spot_ratio   = float(np.sum(gray < median_val * 0.6)) / (128 * 128)
        _, thresh    = cv2.threshold(gray, 0, 255,
                                     cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _  = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
        blob_count_norm = min(
            float(sum(1 for c in contours if cv2.contourArea(c) > 50)) / 50.0, 1.0
        )
        shape_feats = np.array([edge_density, spot_ratio, blob_count_norm])

        # 7. Spatial
        H, W = gray.shape
        healthy_mask = cv2.inRange(hsv, np.array([30, 40, 40]),
                                        np.array([85, 255, 255]))
        sick_mask    = cv2.bitwise_not(healthy_mask)
        total_sick   = float(np.sum(sick_mask > 0)) + 1e-7

        lesion_tip_ratio  = float(np.sum(sick_mask[:H//4, :] > 0)) / total_sick
        lesion_bot_ratio  = float(np.sum(sick_mask[3*H//4:, :] > 0)) / total_sick
        edge_lesion_ratio = float(
            np.sum(sick_mask[:, :W//10] > 0) + np.sum(sick_mask[:, 9*W//10:] > 0)
        ) / total_sick
        col_means  = gray.mean(axis=1).astype(float)
        col_means_n = col_means / (col_means.max() + 1e-7)
        vert_grad  = float(col_means_n[:H//2].mean() - col_means_n[H//2:].mean())

        large_contours = [c for c in contours if cv2.contourArea(c) > 100]
        if large_contours:
            largest = max(large_contours, key=cv2.contourArea)
            _, (bw, bh), _ = cv2.minAreaRect(largest)
            aspect_norm = min(float(max(bw, bh)) / (min(bw, bh) + 1e-7) / 10.0, 1.0)
        else:
            aspect_norm = 0.5

        spatial_feats = np.array([lesion_tip_ratio, lesion_bot_ratio,
                                   edge_lesion_ratio, vert_grad, aspect_norm])

        # ── 8. WARNA DISEASE-SPECIFIC (3 fitur) ──────────────────
        brown_mask        = cv2.inRange(hsv, BROWN_LOWER, BROWN_UPPER)
        gray_mask         = cv2.inRange(hsv, GRAY_LOWER,  GRAY_UPPER)
        yellow_mask       = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
        brown_ratio       = float(np.sum(brown_mask  > 0)) / (128 * 128)
        gray_ratio        = float(np.sum(gray_mask   > 0)) / (128 * 128)
        _ew               = max(W // 6, 1)
        _ye               = yellow_mask.copy()
        _ye[:, _ew : W - _ew] = 0
        yellow_edge_ratio = float(np.sum(_ye > 0)) / (128 * 128)
        disease_color_feats = np.array([brown_ratio, gray_ratio, yellow_edge_ratio])

        # ── 9. STATISTIK BENTUK BLOB (6 fitur) ───────────────────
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
        mean_elong  = float(np.mean(_elongs)) if _elongs else 1.0
        std_elong   = float(np.std(_elongs))  if _elongs else 0.0
        mean_solid  = float(np.mean(_solids)) if _solids else 1.0
        area_mean_n = float(np.mean(_areas))  / (128 * 128) if _areas else 0.0
        area_std_n  = float(np.std(_areas))   / (128 * 128) if _areas else 0.0
        narrow_ratio = float(sum(1 for e in _elongs if e > 3.0)) / (len(_elongs) + 1e-7)
        blob_shape_feats = np.array([
            min(mean_elong / 10.0, 1.0),
            min(std_elong  /  5.0, 1.0),
            mean_solid,
            min(area_mean_n * 100, 1.0),
            min(area_std_n  * 100, 1.0),
            narrow_ratio
        ])

        # ── 10. DISTRIBUSI LESI TEPI vs TENGAH (3 fitur) ─────────
        _top10       = sick_mask[: max(H // 10, 1), :]
        top10_lesion = float(np.sum(_top10 > 0)) / total_sick
        _m = max(W // 10, 1)
        _margin = np.zeros_like(sick_mask)
        _margin[:, :_m]     = sick_mask[:, :_m]
        _margin[:, W - _m:] = sick_mask[:, W - _m:]
        margin_ratio   = float(np.sum(_margin > 0)) / total_sick
        _cy1, _cy2     = H // 4, 3 * H // 4
        _cx1, _cx2     = W // 4, 3 * W // 4
        center_density = float(np.sum(sick_mask[_cy1:_cy2, _cx1:_cx2] > 0)) / total_sick
        edge_dist_feats = np.array([top10_lesion, margin_ratio, center_density])

        # ── 11. ENERGI GRADIEN DIRECTIONAL (4 fitur) ─────────────
        _sx       = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        _sy       = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        _gmag     = np.sqrt(_sx ** 2 + _sy ** 2)
        _gmax     = _gmag.max() + 1e-7
        _gang     = np.arctan2(np.abs(_sy), np.abs(_sx))
        _hm       = _gang < (np.pi / 8)
        _vm       = _gang > (3 * np.pi / 8)
        h_energy  = float(np.mean(_gmag[_hm])) / _gmax if _hm.any() else 0.0
        v_energy  = float(np.mean(_gmag[_vm])) / _gmax if _vm.any() else 0.0
        tot_energy = float(_gmag.mean()) / _gmax
        anisotropy = abs(h_energy - v_energy) / (h_energy + v_energy + 1e-7)
        gradient_feats = np.array([h_energy, v_energy, tot_energy, anisotropy])

        features = np.concatenate([
            h_hist, s_hist, v_hist, rgb_stats, hsv_stats,
            glcm_feats, lbp_hist, shape_feats, spatial_feats,
            disease_color_feats, blob_shape_feats,
            edge_dist_feats, gradient_feats
        ]).astype(np.float32)

        assert len(features) == 80, f"Feature count: {len(features)}"
        return features

    except Exception as e:
        print(f"[extract_features_from_array] Error: {e}")
        return None


def augment_and_extract(img_path):
    """
    Ekstrak fitur dari gambar asli + 2 augmentasi (flip H & V).
    SEMUA IN-MEMORY — tidak menulis file temp ke disk.
    Mengembalikan list fitur (1-3 item).
    """
    results = []

    # Gambar asli via path
    f = extract_features(img_path)
    if f is not None:
        results.append(f)

    if not USE_AUGMENTATION:
        return results

    img = cv2.imread(img_path)
    if img is None:
        return results

    img_resized = cv2.resize(img, (128, 128))

    for flip_code in [1, 0]:  # 1=horizontal, 0=vertical
        flipped = cv2.flip(img_resized, flip_code)
        fv = extract_features_from_array(flipped)   # ← langsung dari array
        if fv is not None:
            results.append(fv)

    return results


# ── Banner ───────────────────────────────────────────────────
print("=" * 65)
print("  ForestaRice Model Trainer v5")
print("=" * 65)
print("\nDataset path    :", DATASET_PATH)
print("Kategori        :", len(CATEGORIES))
print("Fitur/gambar    : 80 fitur")
print("Augmentasi      :", "Ya (flip H+V, hanya train set)" if USE_AUGMENTATION else "Tidak")
print("Ensemble model  :", "Ya (RF + SVM + GB)" if USE_ENSEMBLE else "Tidak (RF saja)")
print()

# ── STEP 1: Ekstraksi fitur dari GAMBAR ASLI saja ────────────
# ⚠️  PENTING: augmentasi dilakukan SETELAH split
# Kalau augment dulu baru split → data leakage → akurasi 99% palsu
data       = []
labels     = []
img_arrays = []   # simpan BGR array untuk augmentasi nanti
skipped    = 0

for idx, category in enumerate(CATEGORIES):
    folder_path = os.path.join(DATASET_PATH, category)
    if not os.path.exists(folder_path):
        print("  [SKIP] Folder tidak ditemukan:", folder_path)
        continue

    image_files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
    ]

    count_ok = 0
    for img_name in image_files:
        img_path = os.path.join(folder_path, img_name)
        fv = extract_features(img_path)
        if fv is not None:
            data.append(fv)
            labels.append(idx)
            arr = cv2.imread(img_path)
            img_arrays.append(cv2.resize(arr, (128, 128)) if arr is not None else None)
            count_ok += 1
        else:
            skipped += 1

    print("  [" + str(idx) + "]", DISPLAY_NAMES[idx].ljust(25), "->", str(count_ok).rjust(4), "gambar asli")

print("\n  Gagal diproses :", skipped, "gambar")

# ── Validasi ─────────────────────────────────────────────────
X_orig = np.array(data)
y_orig = np.array(labels)

print("\nTotal gambar asli :", len(X_orig))
if len(X_orig) == 0:
    print("[ERROR] Tidak ada data!")
    exit(1)

if X_orig.shape[1] != 80:
    print("[ERROR] Jumlah fitur", X_orig.shape[1], "!= 80. Pastikan utils.py v5.")
    exit(1)

# ── STEP 2: Split DULU (gambar asli) ────────────────────────
indices = np.arange(len(X_orig))
train_idx, test_idx = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=y_orig
)

X_test  = X_orig[test_idx]
y_test  = y_orig[test_idx]

# ── STEP 3: Augmentasi HANYA pada train set ──────────────────
X_train_list = list(X_orig[train_idx])
y_train_list = list(y_orig[train_idx])

if USE_AUGMENTATION:
    aug_count = 0
    for i in train_idx:
        arr = img_arrays[i]
        if arr is None:
            continue
        for flip_code in [1, 0]:
            flipped = cv2.flip(arr, flip_code)
            fv = extract_features_from_array(flipped)
            if fv is not None:
                X_train_list.append(fv)
                y_train_list.append(y_orig[i])
                aug_count += 1
    print("\nAugmentasi: +" + str(aug_count) + " sampel ke train set")

X_train = np.array(X_train_list)
y_train = np.array(y_train_list)

print("\nDistribusi kelas train (setelah augmentasi):")
unique, counts = np.unique(y_train, return_counts=True)
max_c = counts.max()
for u, c in zip(unique, counts):
    bar = '\u2588' * max(1, int(c * 30 // max_c))
    print("  " + DISPLAY_NAMES[u].ljust(28) + str(c).rjust(5) + " sampel  " + bar)

print("\nTest set (gambar asli, bebas leakage):", len(X_test), "sampel")

# ── STEP 4: Normalisasi (fit hanya dari train) ───────────────
scaler   = StandardScaler()
X_train  = scaler.fit_transform(X_train)
X_test   = scaler.transform(X_test)
X_orig_s = scaler.transform(X_orig)   # untuk cross-val

print("\nTrain:", len(X_train), "sampel  |  Test:", len(X_test), "sampel")

# ── STEP 5: Training ─────────────────────────────────────────
print("\nMelatih model...")

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=3,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

if USE_ENSEMBLE:
    svm_base = SVC(
        C=5, kernel='rbf', gamma='scale',
        class_weight='balanced',
        probability=True,
        random_state=42
    )
    gb = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        random_state=42
    )
    model = VotingClassifier(
        estimators=[('rf', rf), ('svm', svm_base), ('gb', gb)],
        voting='soft',
        n_jobs=-1
    )
    print("  Model: Voting Ensemble (RF + SVM + GradientBoosting)")
else:
    model = rf
    print("  Model: Random Forest saja")

model.fit(X_train, y_train)

# ── STEP 6: Evaluasi ─────────────────────────────────────────
y_pred         = model.predict(X_test)
test_accuracy  = accuracy_score(y_test, y_pred)
train_accuracy = model.score(X_train, y_train)

print("\n" + "=" * 65)
print("  Akurasi Training :", "{:.2%}".format(train_accuracy))
print("  Akurasi Test     :", "{:.2%}".format(test_accuracy), " (gambar asli, bebas leakage)")
if train_accuracy - test_accuracy > 0.15:
    print("  [PERINGATAN] Selisih train-test > 15%: masih overfit.")
    print("  Pertimbangkan tambah variasi foto atau kurangi kompleksitas model.")
print("=" * 65)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=DISPLAY_NAMES, zero_division=0))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
header = "".join((n[:6]).rjust(8) for n in DISPLAY_NAMES)
print("".ljust(30) + header)
for i, row in enumerate(cm):
    row_str = "".join(str(v).rjust(8) for v in row)
    print("  " + DISPLAY_NAMES[i].ljust(28) + row_str)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(10, 8))
    short_names = [n[:12] for n in DISPLAY_NAMES]
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=short_names, yticklabels=short_names, ax=ax)
    ax.set_title("Confusion Matrix (no leakage) — Test: {:.2%}".format(test_accuracy))
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=120)
    plt.close()
    print("\n[OK] confusion_matrix.png disimpan")
except ImportError:
    print("\n[INFO] matplotlib/seaborn tidak tersedia.")

# ── Cross-validation (gambar asli saja) ──────────────────────
print("\nCross-validation 5-fold (gambar asli, estimasi fair):")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_orig_s, y_orig,
                             cv=cv, scoring='accuracy', n_jobs=-1)
print("  Scores :", ["{:.3f}".format(s) for s in cv_scores])
print("  Mean   : {:.3f}  (+-{:.3f})".format(cv_scores.mean(), cv_scores.std()))

# ── Threshold per kelas ───────────────────────────────────────
probas = model.predict_proba(X_test)
per_class_threshold = {}
print("\nConfidence threshold per kelas:")
for cls_idx in range(len(CATEGORIES)):
    correct_mask = (y_test == cls_idx) & (y_pred == cls_idx)
    if correct_mask.sum() > 0:
        per_class_threshold[cls_idx] = float(
            np.percentile(probas[correct_mask, cls_idx], 20)
        )
    else:
        per_class_threshold[cls_idx] = 0.35
    print("  " + DISPLAY_NAMES[cls_idx].ljust(28) + ": {:.3f}".format(per_class_threshold[cls_idx]))

# ── Feature importance ────────────────────────────────────────
if not USE_ENSEMBLE:
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:10]
    feature_names = (
        ["hue_bin_" + str(i) for i in range(16)] +
        ["sat_bin_" + str(i) for i in range(8)] +
        ["val_bin_" + str(i) for i in range(8)] +
        ['r_mean', 'g_mean', 'b_mean', 'r_std', 'g_std', 'b_std'] +
        ['h_mean', 'h_std', 's_mean', 's_std'] +
        ['glcm_contrast', 'glcm_homogeneity', 'glcm_energy', 'glcm_correlation'] +
        ["lbp_" + str(i) for i in range(10)] +
        ['edge_density', 'spot_ratio', 'blob_count'] +
        ['lesion_tip', 'lesion_bot', 'edge_lesion', 'vert_grad', 'aspect'] +
        ['brown_ratio', 'gray_ratio', 'yellow_edge_ratio'] +
        ['mean_elong', 'std_elong', 'mean_solid', 'area_mean', 'area_std', 'narrow_ratio'] +
        ['top10_lesion', 'margin_ratio', 'center_density'] +
        ['h_energy', 'v_energy', 'tot_energy', 'anisotropy']
    )
    print("\nTop-10 fitur paling penting:")
    for rank, i in enumerate(top_indices, 1):
        fname = feature_names[i] if i < len(feature_names) else "feat_" + str(i)
        print("  " + str(rank).rjust(2) + ". " + fname.ljust(22) +
              " importance = {:.4f}".format(importances[i]))

# ── Simpan Model ──────────────────────────────────────────────
with open(MODEL_OUTPUT, 'wb') as f:
    pickle.dump({
        'model':                model,
        'scaler':               scaler,
        'categories':           CATEGORIES,
        'display_names':        DISPLAY_NAMES,
        'n_features':           80,
        'system_accuracy':      float(test_accuracy),
        'train_accuracy':       float(train_accuracy),
        'cv_mean':              float(cv_scores.mean()),
        'cv_std':               float(cv_scores.std()),
        'confidence_threshold': per_class_threshold,
        'version':              5,
        'use_ensemble':         USE_ENSEMBLE
    }, f)

print("\n[OK] Model v5 disimpan ke '" + MODEL_OUTPUT + "'")
print("     Fitur   : 80")
print("     Test    : {:.2%}  (bebas leakage)".format(test_accuracy))
print("     CV mean : {:.3f} +- {:.3f}".format(cv_scores.mean(), cv_scores.std()))
print("     Tipe    : " + ("Ensemble (RF+SVM+GB)" if USE_ENSEMBLE else "RandomForest"))