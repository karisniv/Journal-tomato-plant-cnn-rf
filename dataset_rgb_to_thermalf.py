import cv2
import os

# ===============================
# INPUT DATASET PATH
# ===============================
INPUT_DATASET = r"C:\projects\tomato journal svm rf\archive\train"

# ===============================
# OUTPUT DATASET PATH
# ===============================
OUTPUT_DATASET = r"C:\projects\tomato journal svm rf\archive\thermaltrain"

# Create output folder
os.makedirs(OUTPUT_DATASET, exist_ok=True)

print("Starting RGB → Thermal conversion...\n")

# ===============================
# PROCESS EACH CLASS FOLDER
# ===============================
for class_name in os.listdir(INPUT_DATASET):

    class_path = os.path.join(INPUT_DATASET, class_name)

    if not os.path.isdir(class_path):
        continue

    print("Processing class:", class_name)

    # Create same class folder in output
    out_class_path = os.path.join(OUTPUT_DATASET, class_name)
    os.makedirs(out_class_path, exist_ok=True)

    # Process images
    for img_name in os.listdir(class_path):

        img_path = os.path.join(class_path, img_name)

        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img = cv2.imread(img_path)

        if img is None:
            continue

        # ===============================
        # RGB → GRAYSCALE
        # ===============================
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Histogram equalization
        gray_eq = cv2.equalizeHist(gray)

        # Thermal conversion
        thermal = cv2.applyColorMap(gray_eq, cv2.COLORMAP_JET)

        # Save image
        out_path = os.path.join(out_class_path, img_name)

        cv2.imwrite(out_path, thermal)

print("\nConversion completed successfully!")
print("Thermal dataset saved at:", OUTPUT_DATASET)