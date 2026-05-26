import cv2
import numpy as np
import os
from skimage.segmentation import slic
from sklearn.cluster import KMeans
from matplotlib import pyplot as plt

# --- CONFIGURATION ---

# IMPORTANT: The INPUT_IMAGE_PATH has been updated to use the X-ray image you provided.
INPUT_IMAGE_PATH = "b58cc135cac9794b08ab56944bc5859b.png" 
OUTPUT_DIR = "xray_outputs"

# --- PARAMETERS ---

# Canny Edge Detection
CANNY_THRESHOLD_LOW = 50  # Lower threshold (adjust between 50-100)
CANNY_THRESHOLD_HIGH = 150 # Higher threshold (adjust between 150-250)

# K-means Clustering
K_MEANS_CLUSTERS = 3       # Number of regions to segment into (e.g., lungs, bone, background/abnormal)

# SLIC Superpixels
SLIC_N_SEGMENTS = 250      # Target number of superpixels
SLIC_COMPACTNESS = 15      # Higher values favor more compact, squarer superpixels

# --- UTILITY FUNCTIONS ---

def load_grayscale_image(path):
    """Loads the image in grayscale format."""
    if not os.path.exists(path):
        print(f"Error: Input file not found at {path}. Please check INPUT_IMAGE_PATH.")
        return None
    
    # Load image as grayscale (0)
    img = cv2.imread(path, 0)
    
    if img is None:
        print("Error: Image could not be read. Ensure the path is correct and the file is a valid image.")
        return None
        
    print(f"Image loaded successfully (Grayscale, Shape: {img.shape})")
    return img

def save_image(img, filename, output_dir):
    """Saves the output image to the specified directory."""
    filepath = os.path.join(output_dir, filename)
    
    # Matplotlib needs to be used for saving segmented images to correctly handle colors
    if filename.endswith(".png"):
         # For simple grayscale/Canny, use cv2
        if img.dtype == np.uint8 or len(img.shape) == 2:
            cv2.imwrite(filepath, img)
        else: # For color images (SLIC/K-means visualization)
            plt.imsave(filepath, img, cmap='viridis')
    
    print(f"Saved: {filepath}")

# --- TASK 1: CANNY EDGE DETECTION ---

def perform_canny_edge_detection(img):
    """Applies Canny Edge Detector to the grayscale image."""
    
    # Apply Gaussian blur to smooth the image and reduce noise before edge detection
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    
    # Apply Canny
    edges = cv2.Canny(blurred, CANNY_THRESHOLD_LOW, CANNY_THRESHOLD_HIGH)
    return edges

# --- TASK 2: K-MEANS CLUSTERING ---

def perform_kmeans_segmentation(img):
    """Applies K-means clustering for intensity-based segmentation."""
    
    # 1. Reshape the image data into a 2D array of (pixels x 1 feature: intensity)
    pixels = img.reshape((-1, 1))
    pixels = np.float32(pixels)
    
    # 2. Define criteria and apply K-means
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(pixels, K_MEANS_CLUSTERS, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    # 3. Convert back to original shape and 8-bit image format
    # Replace each pixel with the color of its cluster center (for visualization)
    centers = np.uint8(centers)
    segmented_img = centers[labels.flatten()]
    segmented_img = segmented_img.reshape(img.shape)
    
    return segmented_img

# --- TASK 3: SLIC SUPERPIXELS ---

def perform_slic_segmentation(img):
    """Applies SLIC superpixel segmentation."""
    
    # SLIC requires a 3-channel image, so convert grayscale to 3-channel
    # This also allows for color visualization later.
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Perform SLIC segmentation
    segments = slic(img_color, n_segments=SLIC_N_SEGMENTS, compactness=SLIC_COMPACTNESS, sigma=1, enforce_connectivity=True)
    
    # To visualize, we outline the boundaries of the superpixels
    # We use a custom function to color the superpixels based on their mean intensity
    out_img = np.zeros(img_color.shape, dtype="uint8")
    for (i, segVal) in enumerate(np.unique(segments)):
        mask = segments == segVal
        # Use the mean color of the superpixel for uniform coloring
        color = np.mean(img_color[mask], axis=0).astype("uint8")
        out_img[mask] = color
        
    return out_img, segments

# --- EXECUTION ---

if __name__ == "__main__":
    
    # 1. Setup output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 2. Load the input image
    xray_img = load_grayscale_image(INPUT_IMAGE_PATH)
    
    if xray_img is None:
        exit()

    print("\n--- Performing Image Analysis Tasks ---")
    
    # Task 1: Canny Edge Detection
    canny_edges = perform_canny_edge_detection(xray_img)
    save_image(canny_edges, "canny_edges.png", OUTPUT_DIR)
    
    # Task 2: K-means Clustering
    kmeans_result = perform_kmeans_segmentation(xray_img)
    save_image(kmeans_result, "kmeans_segmentation.png", OUTPUT_DIR)
    
    # Task 3: SLIC Superpixels
    slic_result, _ = perform_slic_segmentation(xray_img)
    save_image(slic_result, "slic_superpixels.png", OUTPUT_DIR)
    
    print(f"\nAll output images have been processed and saved in the '{OUTPUT_DIR}' directory.")
