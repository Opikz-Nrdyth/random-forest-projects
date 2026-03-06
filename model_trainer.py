import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from utils import extract_features
import numpy as np

# Path dataset Anda
DATASET_PATH = 'dataset' 
categories = ['bacterial_leaf_blight', 'brown_spot', 'healthy', 
              'leaf_blast', 'leaf_scald', 'narrow_brown_spot']

data = []
labels = []

print("Memulai ekstraksi fitur...")
print(f"Menggunakan 4 fitur: Green Mean, Gray Mean, Gray Std, Edge Density")

for category in categories:
    folder_path = os.path.join(DATASET_PATH, category)
    if not os.path.exists(folder_path):
        print(f"Warning: Folder {folder_path} tidak ditemukan!")
        continue
        
    label = categories.index(category)
    image_count = 0
    
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        features = extract_features(img_path)
        
        if features is not None:
            data.append(features)
            labels.append(label)
            image_count += 1
    
    print(f"Kategori {category}: {image_count} gambar diproses")

# Konversi ke numpy array
X = np.array(data)
y = np.array(labels)

print(f"Total data: {len(X)} samples")
print(f"Jumlah fitur: {X.shape[1] if len(X) > 0 else 0}")

if len(X) == 0:
    print("Error: Tidak ada data yang bisa diproses!")
    exit(1)

# Train Model
print(f"Melatih model dengan {len(data)} sampel...")
model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42,
    max_depth=10,
    min_samples_split=5
)
model.fit(X, y)

# Evaluasi sederhana
train_score = model.score(X, y)
print(f"Akurasi training: {train_score:.2%}")

# Simpan Model dan List Kategori
with open('random_forest_model.pkl', 'wb') as f:
    pickle.dump({
        'model': model, 
        'categories': categories,
        'system_accuracy': float(train_score) 
    }, f)

print("Training selesai! File 'random_forest_model.pkl' telah dibuat.")
print(f"Model mengharapkan {X.shape[1]} fitur sebagai input")