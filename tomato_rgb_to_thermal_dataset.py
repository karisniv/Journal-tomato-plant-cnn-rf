import cv2
import os
import numpy as np

# =====================================
# INPUT DATASET (TOMATO RGB IMAGES)
# =====================================
INPUT_DATASET = r"C:\projects\tomato journal svm rf\archive\valid"

# =====================================
# OUTPUT DATASET (THERMAL IMAGES)
# =====================================
OUTPUT_DATASET = r"C:\projects\tomato journal svm rf\archive\thermalaa_valid"

os.makedirs(OUTPUT_DATASET, exist_ok=True)

print("Starting Tomato RGB → Pseudo Thermal conversion...\n")

total_images = 0
converted_images = 0

# =====================================
# PROCESS EACH DISEASE FOLDER
# =====================================
for class_name in os.listdir(INPUT_DATASET):

    class_path = os.path.join(INPUT_DATASET, class_name)

    if not os.path.isdir(class_path):
        continue

    print("Processing class:", class_name)

    # Create corresponding output folder
    output_class_path = os.path.join(OUTPUT_DATASET, class_name)
    os.makedirs(output_class_path, exist_ok=True)

    for img_name in os.listdir(class_path):

        img_path = os.path.join(class_path, img_name)

        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        total_images += 1

        img = cv2.imread(img_path)

        if img is None:
            print("Skipping:", img_name)
            continue

        # =====================================
        # STEP 1: Split RGB channels
        # =====================================
        B, G, R = cv2.split(img)

        # =====================================
        # STEP 2: Vegetation Index (Excess Green)
        # ExG = 2G - R - B
        # Works well for plant leaves
        # =====================================
        ExG = 2 * G.astype(np.float32) - R.astype(np.float32) - B.astype(np.float32)

        # Normalize index
        ExG = cv2.normalize(ExG, None, 0, 255, cv2.NORM_MINMAX)

        ExG = ExG.astype(np.uint8)

        # =====================================
        # STEP 3: CLAHE Contrast Enhancement
        # =====================================
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(ExG)

        # =====================================
        # STEP 4: Pseudo Thermal Mapping
        # =====================================
        thermal = cv2.applyColorMap(enhanced, cv2.COLORMAP_JET)

        # =====================================
        # SAVE IMAGE
        # =====================================
        output_path = os.path.join(output_class_path, img_name)

        cv2.imwrite(output_path, thermal)

        converted_images += 1

print("\n======================================")
print("Tomato Thermal Dataset Created")
print("Total Images Found:", total_images)
print("Total Images Converted:", converted_images)
print("Output Dataset:", OUTPUT_DATASET)
print("======================================")