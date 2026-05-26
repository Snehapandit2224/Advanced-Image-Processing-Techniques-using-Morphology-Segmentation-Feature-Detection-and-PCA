import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os # Import the os module for folder operations

# --- Configuration ---
INPUT_FILENAME = '19167.jpg'
SRN = "PES1UG23CS583" # IMPORTANT: Replace with your actual SRN
OUTPUT_FOLDER = f"{SRN}_Assignment_2_Output"

# Create the output folder if it doesn't exist
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)
    print(f"Created output folder: {OUTPUT_FOLDER}")

# Define a function for saving images into the folder
def save_output_image(filename_prefix, image):
    """Saves the image into the designated output folder."""
    filename = os.path.join(OUTPUT_FOLDER, f"{SRN}_{filename_prefix}.png")
    try:
        cv2.imwrite(filename, image)
        print(f"Saved: {filename}")
    except Exception as e:
        print(f"Error saving {filename}: {e}")

# --- 1. Data Preparation ---

img_bgr = cv2.imread(INPUT_FILENAME)

if img_bgr is None:
    print(f"Error: Image '{INPUT_FILENAME}' not loaded. Check the file path.")
    exit()

# Convert to Grayscale
gray_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
rows, cols = gray_img.shape

# Save the Input Grayscale Image
save_output_image("Input_Grayscale", gray_img)

# --- 2. Feature Detection ---

# --- A. MSER (Maximally Stable Extremal Regions) ---
mser = cv2.MSER_create()
regions, _ = mser.detectRegions(gray_img)

mser_output = img_bgr.copy()
hulls = [cv2.convexHull(p.reshape(-1, 1, 2)) for p in regions]
cv2.polylines(mser_output, hulls, 1, (0, 255, 0), 2)
save_output_image("MSER_Regions", mser_output)


# --- B. Harris Corner Detection ---
dst = cv2.cornerHarris(gray_img, blockSize=2, ksize=3, k=0.04)
dst = cv2.dilate(dst, None)

harris_output = img_bgr.copy()
harris_output[dst > 0.01 * dst.max()] = [0, 0, 255]
save_output_image("Harris_Corners", harris_output)


# --- C. SIFT (Scale-Invariant Feature Transform) Keypoint Detection ---
sift = cv2.SIFT_create()
keypoints, descriptors = sift.detectAndCompute(gray_img, None)

sift_output = cv2.drawKeypoints(gray_img, keypoints, img_bgr.copy(),
                                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
save_output_image("SIFT_Keypoints", sift_output)


# --- 3. Dimensionality Reduction (PCA) ---
flattened_img = gray_img.reshape(rows, cols).astype(np.float64)

scaler = StandardScaler()
data_scaled = scaler.fit_transform(flattened_img)

n_components = 50 
pca = PCA(n_components=n_components)
pca.fit(data_scaled)
data_pca = pca.transform(data_scaled)

reconstructed_scaled = pca.inverse_transform(data_pca)
reconstructed_img_flat = scaler.inverse_transform(reconstructed_scaled)
reconstructed_img = reconstructed_img_flat.reshape(rows, cols).astype(np.uint8)

save_output_image(f"PCA_Reconstruction_{n_components}", reconstructed_img)

print("\n--- Code Execution Complete ---")
print(f"Five required output images have been saved in the folder: {OUTPUT_FOLDER}")
