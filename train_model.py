import os
import cv2
import joblib
import numpy as np

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from keras.applications import MobileNetV2
from keras.applications.mobilenet_v2 import preprocess_input
from keras.models import Model

# =====================================================
# DATASET PATH (TRAIN SET ONLY)
# =====================================================
RGB_TRAIN_DIR = r"C:\projects\tomato journal svm rf\archive\train"

# =====================================================
# OUTPUT MODEL PATHS
# =====================================================
SVM_MODEL_PATH = "tomato_disease_svm.joblib"
RF_MODEL_PATH  = "tomato_disease_rf.joblib"
LE_PATH = "tomato_label_encoder.joblib"

# =====================================================
# LOAD MOBILENETV2
# =====================================================
print("🔄 Loading MobileNetV2...")
base_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
feature_extractor = Model(inputs=base_model.input, outputs=base_model.output)

# =====================================================
# FEATURE EXTRACTION
# =====================================================
def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    x = preprocess_input(np.expand_dims(img, axis=0))
    features = feature_extractor.predict(x, verbose=0)
    return features.flatten()

# =====================================================
# LOAD DATA
# =====================================================
print("📂 Reading training data...")
classes = [d for d in os.listdir(RGB_TRAIN_DIR)
           if os.path.isdir(os.path.join(RGB_TRAIN_DIR, d))]

le = LabelEncoder()
le.fit(classes)
joblib.dump(le, LE_PATH)

X, y = [], []

for cls in classes:
    cls_dir = os.path.join(RGB_TRAIN_DIR, cls)
    print(f"➡ Processing: {cls}")
    for file in os.listdir(cls_dir):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(cls_dir, file)
            feat = extract_features(path)
            if feat is not None:
                X.append(feat)
                y.append(cls)

X = np.array(X)
y = le.transform(y)

print(f"✅ Total training samples: {len(X)}")

# =====================================================
# TRAIN SVM
# =====================================================
print("🧠 Training SVM...")
svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", probability=True))
])
svm_model.fit(X, y)
joblib.dump(svm_model, SVM_MODEL_PATH)

# =====================================================
# TRAIN RANDOM FOREST
# =====================================================
print("🌳 Training Random Forest...")
rf_model = Pipeline([
    ("rf", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ))
])
rf_model.fit(X, y)
joblib.dump(rf_model, RF_MODEL_PATH)

print("🎉 TRAINING COMPLETED SUCCESSFULLY")
