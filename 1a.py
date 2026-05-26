import cv2
import numpy as np
import os
# Ensure you have 'scikit-image', 'scipy', and 'matplotlib' installed: 
# pip install scikit-image scipy matplotlib
from skimage.morphology import skeletonize, thin, convex_hull_image
from scipy.ndimage import binary_fill_holes
from matplotlib import pyplot as plt

# --- CONFIGURATION ---

# 1. Input Image Path: Replace with the actual path to your uploaded image file.
# NOTE: The provided image is 'f2_a00083_jpg.rf.62a886502c11f1578f3e8ba082f4948c.jpg'
INPUT_IMAGE_PATH = "f2_a00083_jpg.rf.62a886502c11f1578f3e8ba082f4948c.jpg" 
OUTPUT_DIR = "morphology_outputs"

# --- ADJUSTABLE PARAMETERS (Tune these for best results) ---

# 2. Threshold Value: Used to convert grayscale to binary.
# The fabric is bright, the damage is dark. We aim for white=fabric (255), black=defect (0).
# A value of 150-170 should separate the bright fabric from the dark hole/shadows.
THRESHOLD_VALUE = 160 

# 3. Kernel Size: Determines the extent of dilation/erosion. 
# Use a square kernel, e.g., (5, 5) for noticeable effects.
KERNEL_SIZE = (5, 5) 

# --- UTILITY FUNCTIONS ---

def load_and_preprocess_image(path):
    """Loads the image, converts it to grayscale, and applies binary thresholding."""
    if not os.path.exists(path):
        print(f"Error: Input file not found at {path}")
        return None
    
    # Load the image
    img = cv2.imread(path)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply binary thresholding (fabric threads are white, defects are black)
    # THRESH_BINARY ensures values > THRESHOLD_VALUE become 255 (white)
    _, binary_img = cv2.threshold(gray, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)
    
    print(f"Image loaded and preprocessed. Using THRESHOLD_VALUE: {THRESHOLD_VALUE}")
    save_image(binary_img, "0_Binary_Input", OUTPUT_DIR)
    return binary_img

def save_image(img, operation_name, output_dir):
    """Saves the output image to the specified directory."""
    # Ensure the image is in 8-bit format for saving
    if img.dtype == bool:
        img_to_save = (img * 255).astype(np.uint8)
    else:
        img_to_save = img.astype(np.uint8)
        
    filepath = os.path.join(output_dir, f"{operation_name}.png")
    cv2.imwrite(filepath, img_to_save)
    print(f"Saved: {filepath}")

# --- MAIN MORPHOLOGICAL OPERATIONS ---

def perform_morphological_operations(binary_img, kernel):
    """Performs the 12 requested morphological operations."""
    
    results = {}
    
    # Ensure all image inputs for skimage are boolean (True/False)
    # White (255) is the foreground object (threads), so True means thread.
    binary_bool = binary_img.astype(bool) 
    
    # 1. Dilation (OpenCV)
    results["1_Dilation"] = cv2.dilate(binary_img, kernel, iterations=1)
    
    # 2. Erosion (OpenCV)
    results["2_Erosion"] = cv2.erode(binary_img, kernel, iterations=1)
    
    # 3. Opening (OpenCV) - Erosion followed by Dilation. Removes small white noise/protrusions.
    results["3_Opening"] = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, kernel)
    
    # 4. Closing (OpenCV) - Dilation followed by Erosion. Closes small black holes/gaps.
    results["4_Closing"] = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel)
    
    # 5. Top-hat Transformation (OpenCV) - Original - Opening. Highlights bright objects smaller than the kernel.
    results["5_TopHat"] = cv2.morphologyEx(binary_img, cv2.MORPH_TOPHAT, kernel)
    
    # 6. Black-hat Transformation (OpenCV) - Closing - Original. Highlights dark objects smaller than the kernel (defects/holes).
    results["6_BlackHat"] = cv2.morphologyEx(binary_img, cv2.MORPH_BLACKHAT, kernel)
    
    # 7. Skeletonization (skimage) - Reduces objects to a single-pixel skeleton.
    results["7_Skeletonization"] = skeletonize(binary_bool)
    
    # 8. Thinning (skimage) - Similar to skeletonization but can be used iteratively.
    # Removed max_iter=15 due to TypeError on some scikit-image versions.
    results["8_Thinning"] = thin(binary_bool)
    
    # 9. Thickening (skimage/dual approach) - Thinning of the background, then complement.
    # Note: Thinning is applied to the object (True values). 
    # To thicken the object, we thin the background (False values) and invert.
    background_bool = ~binary_bool
    # Removed max_iter=15 due to TypeError on some scikit-image versions.
    thin_background = thin(background_bool)
    results["9_Thickening"] = ~thin_background
    
    # 10. Convex Hull Extraction (skimage) - Finds the smallest convex polygon enclosing the object(s).
    results["10_ConvexHull"] = convex_hull_image(binary_bool)
    
    # 11. Hole Filling (scipy.ndimage) - Fills holes (black regions surrounded by white object).
    # Since the defect is the largest 'hole', this operation effectively 'repairs' the fabric.
    results["11_HoleFilling"] = binary_fill_holes(binary_bool)
    
    # 12. Boundary Extraction (OpenCV) - Dilation - Erosion (Morphological Gradient). 
    # Highlights the outline of the fabric structure and the hole.
    results["12_BoundaryExtraction"] = cv2.morphologyEx(binary_img, cv2.MORPH_GRADIENT, kernel)
    
    return results

# --- EXECUTION ---

if __name__ == "__main__":
    
    # 1. Setup output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 2. Load and preprocess image
    binary_image = load_and_preprocess_image(INPUT_IMAGE_PATH)
    
    if binary_image is None:
        exit()

    # 3. Define the kernel
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, KERNEL_SIZE)
    
    # 4. Perform operations
    output_images = perform_morphological_operations(binary_image, morph_kernel)
    
    # 5. Save all results
    print("\n--- Saving Output Images ---")
    for name, img in output_images.items():
        save_image(img, name, OUTPUT_DIR)
        
    print(f"\nAll 12 images have been processed and saved in the '{OUTPUT_DIR}' directory.")
