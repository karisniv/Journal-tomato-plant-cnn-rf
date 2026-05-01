import cv2
import os
import numpy as np

# =====================================
# INPUT DATASET PATH
# =====================================
INPUT_DATASET = r"C:\projects\tomato journal svm rf\archive\valid"

# =====================================
# OUTPUT DATASET PATH
# =====================================
OUTPUT_DATASET = r"C:\projects\tomato journal svm rf\archive\thermalaa_valid"

# Create output directory
os.makedirs(OUTPUT_DATASET, exist_ok=True)

print("Starting RGB → Thermal dataset conversion...\n")

total_images = 0
converted_images = 0

# =====================================
# LOOP THROUGH EACH DISEASE FOLDER
# =====================================
for class_name in os.listdir(INPUT_DATASET):

    class_path = os.path.join(INPUT_DATASET, class_name)

    if not os.path.isdir(class_path):
        continue

    print("Processing class:", class_name)

    # Create corresponding class folder
    output_class_path = os.path.join(OUTPUT_DATASET, class_name)
    os.makedirs(output_class_path, exist_ok=True)

    # =====================================
    # PROCESS EACH IMAGE
    # =====================================
    for img_name in os.listdir(class_path):

        img_path = os.path.join(class_path, img_name)

        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        total_images += 1

        img = cv2.imread(img_path)

        if img is None:
            print("Skipping unreadable image:", img_name)
            continue

        # =====================================
        # STEP 1: Convert RGB → Grayscale
        # =====================================
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # =====================================
        # STEP 2: Contrast Enhancement (CLAHE)
        # =====================================
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray_enhanced = clahe.apply(gray)

        # =====================================
        # STEP 3: Pseudo Thermal Mapping
        # =====================================
        thermal = cv2.applyColorMap(gray_enhanced, cv2.COLORMAP_JET)

        # =====================================
        # STEP 4: Save Image
        # =====================================
        output_path = os.path.join(output_class_path, img_name)

        cv2.imwrite(output_path, thermal)

        converted_images += 1

print("\n===================================")
print("Dataset Conversion Completed")
print("Total images found:", total_images)
print("Total images converted:", converted_images)
print("Thermal dataset saved at:", OUTPUT_DATASET)
print("===================================")