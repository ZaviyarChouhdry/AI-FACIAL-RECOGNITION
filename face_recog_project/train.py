import face_recognition
import os
import numpy as np
import pickle
import cv2
from PIL import Image # Keeping this import just for environment compatibility, though core logic uses cv2

# --- Configuration ---
SOURCE_DIR = "images_source" # Folder with original base images (e.g., /huda/huda_base.jpg)
MODEL_PATH = "trained_model.pkl"
AUGMENTATIONS_PER_IMAGE = 50 # Generates 50 augmented + 1 original for each person

known_encodings = []
known_names = []
print("🔍 Starting robust training and augmentation...")

# Iterate through every person's folder in the source directory
for name in os.listdir(SOURCE_DIR):
    # Note: Using the folder name directly for the person's name
    person_path = os.path.join(SOURCE_DIR, name)
    if not os.path.isdir(person_path):
        continue

    print(f"\n➡️ Processing: {name.upper()}")

    # Find the single original image in the folder
    original_image_files = [f for f in os.listdir(person_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not original_image_files:
        print(f"   ❌ No image found in source for {name}. Skipping.")
        continue

    # Use the first found image as the base for augmentation and encoding
    base_img_path = os.path.join(person_path, original_image_files[0])
    
    # 1. Load the original image once using OpenCV
    original_img = cv2.imread(base_img_path)
    if original_img is None:
        print(f"   ❌ Failed to read base image: {base_img_path}. Skipping.")
        continue

    # --- Step 2: Augmentation and Encoding Loop Setup ---
    
    # Create a list of images to process: 1 original + N augmented
    images_to_process = [(original_img, "Original")]
    
    # Generate augmented images in memory
    for i in range(AUGMENTATIONS_PER_IMAGE):
        img = original_img.copy()

        # Random rotation (-20 to 20 degrees)
        angle = np.random.randint(-20, 21)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)
        # Use BORDER_REPLICATE to avoid black borders, which confuse face detectors
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # Random horizontal flip
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)

        # Random brightness adjustment
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h_, s_, v_ = cv2.split(hsv)
        value = np.random.randint(-50, 51)
        v_ = cv2.add(v_, value)
        v_ = np.clip(v_, 0, 255)
        final_hsv = cv2.merge((h_, s_, v_))
        img = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
        
        images_to_process.append((img, f"Augmented_{i+1}"))


    # --- Step 3: Encoding Process ---
    # --- Step 3: Encoding Process (Aggressive Array Fix) ---
    for img_data, img_label in images_to_process:
        try:
            # 1. OpenCV's default color is BGR, Dlib expects RGB. Convert in memory.
            rgb_image = cv2.cvtColor(img_data, cv2.COLOR_BGR2RGB)
            
            # 2. AGGRESSIVE FIX: Ensure it is a standard 3-channel, 8-bit array
            # Dlib requires (H, W, 3) and data type uint8
            if rgb_image.ndim == 3 and rgb_image.shape[2] == 3 and rgb_image.dtype == np.uint8:
                image_to_encode = rgb_image
            else:
                # If conversion failed unexpectedly, force it to uint8
                image_to_encode = np.ascontiguousarray(rgb_image, dtype=np.uint8)
            
            # Get face encodings
            encodings = face_recognition.face_encodings(image_to_encode)
            
            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(name)
                print(f"   ✔ Encoded: {img_label}")
            else:
                print(f"   ❌ No face found in: {img_label}")

        except Exception as e:
            # If this fails, the error message should now contain the specific traceback
            print(f"   ❌ Fatal error during encoding {img_label}: {e}")
            
# --- (Rest of the script remains the same) ---
            
# --- Step 4: Save Model ---
print("\n💾 Saving model...")
data = {"encodings": known_encodings, "names": known_names}

with open(MODEL_PATH, "wb") as f:
    pickle.dump(data, f)

print(f"\n✅ Training completed! Total Encoded Faces: {len(known_encodings)}")
print("📁 Model saved as:", MODEL_PATH)