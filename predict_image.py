import cv2
import numpy as np
import joblib
from skimage.feature import local_binary_pattern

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

# Fungsi prediksi
def predict_new_image(image_path, model):
    features = extract_features(image_path)
    if features is not None:
        prediction = model.predict([features])
        return prediction[0]
    return None

# Muat model yang telah disimpan
model = joblib.load("chicken_feces_model.pkl")

# Prediksi gambar baru
new_image_path = "z.jpg"  # Ganti dengan path gambar yang ingin diprediksi
prediction = predict_new_image(new_image_path, model)
if prediction:
    print(f"Prediksi: {prediction}")
else:
    print("Gagal memproses gambar.")