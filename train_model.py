import cv2
import os
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from tqdm import tqdm  # Tambahkan library tqdm untuk progress bar

# Fungsi preprocessing
def preprocess_image(image_path, target_size=(224, 224)):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_resized = cv2.resize(img_gray, target_size)
    img_normalized = img_resized / 255.0
    return img_normalized

# Fungsi ekstraksi fitur
def extract_features(image_path):
    img_color = cv2.imread(image_path)
    if img_color is None:
        return None
    img_color = cv2.resize(img_color, (224, 224))
    color_features = np.mean(img_color, axis=(0, 1))  # Rata-rata RGB
    
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    radius = 3
    n_points = 8 * radius
    lbp = local_binary_pattern(img_gray, n_points, radius, method='uniform')
    texture_features = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))[0]
    
    features = np.concatenate([color_features, texture_features])
    return features

# Muat dan proses data dengan progress bar
data = []
labels = []
dataset_path = "dataset"

# Hitung total gambar untuk progress bar
total_images = sum([len(files) for _, _, files in os.walk(dataset_path)])
with tqdm(total=total_images, desc="Preprocessing Images") as pbar:
    for label in os.listdir(dataset_path):
        label_path = os.path.join(dataset_path, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                img_processed = preprocess_image(img_path)
                if img_processed is not None:
                    data.append(img_processed.flatten())
                    labels.append(label)
                pbar.update(1)  # Update progress bar

data = np.array(data)
labels = np.array(labels)

# Ekstrak fitur untuk semua gambar dengan progress bar
feature_list = []
image_paths = [os.path.join(dataset_path, label, img) for label in os.listdir(dataset_path) for img in os.listdir(os.path.join(dataset_path, label))]
with tqdm(total=len(image_paths), desc="Extracting Features") as pbar:
    for img_path in image_paths:
        features = extract_features(img_path)
        if features is not None:
            feature_list.append(features)
        pbar.update(1)

X = np.array(feature_list)
y = labels

# Bagi data dan latih model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluasi model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Akurasi: {accuracy * 100:.2f}%")
print(classification_report(y_test, y_pred))

# Simpan model
joblib.dump(model, "chicken_feces_model.pkl")
print("Model telah disimpan sebagai 'chicken_feces_model.pkl'")