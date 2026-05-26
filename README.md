 Advanced Image Processing Techniques

This repository contains implementations of multiple image processing assignments focused on morphology, segmentation, feature detection, and dimensionality reduction using Python and OpenCV.

---

# Assignment 1a — Damaged Fabric Restoration using Morphological Operations

## Objective
Detect and analyze defects in damaged fabric images using morphological image processing techniques.

## Dataset / Input
- Damaged fabric image:
  - `f2_a00083_jpg.rf.62a886502c11f1578f3e8ba082f4948c.jpg`

## Operations Performed
1. Dilation
2. Erosion
3. Opening
4. Closing
5. Top-hat Transformation
6. Black-hat Transformation
7. Skeletonization
8. Thinning
9. Thickening
10. Convex Hull Extraction
11. Hole Filling
12. Boundary Extraction

## Technologies Used
- Python
- OpenCV
- scikit-image
- NumPy
- SciPy
- Matplotlib

## Key Learning Outcomes
- Understanding structural transformations
- Defect enhancement and restoration
- Binary morphology analysis
- Shape and boundary extraction

---

# Assignment 1b — Chest X-ray Abnormality Detection

## Objective
Analyze grayscale chest X-ray images using edge detection and segmentation techniques.

## Dataset / Input
- Chest X-ray image:
  - `b58cc135cac9794b08ab56944bc5859b.png`

## Techniques Implemented

### Edge Detection
- Canny Edge Detection

### Segmentation
- K-means Clustering
- SLIC Superpixel Segmentation

## Analysis Goals
- Highlight anatomical structures
- Detect possible lung abnormalities
- Compare segmentation quality

## Technologies Used
- OpenCV
- Scikit-Learn
- scikit-image
- Matplotlib
- NumPy

---

# Assignment 2 — Feature Detection and PCA

## Objective
Detect meaningful image features and perform dimensionality reduction using PCA.

## Dataset / Input
- Leaf image:
  - `19167.jpg`

## Techniques Implemented

### Feature Detection
- MSER (Maximally Stable Extremal Regions)
- Harris Corner Detection
- SIFT Keypoint Detection

### Dimensionality Reduction
- Principal Component Analysis (PCA)
- Image Reconstruction using PCA Components

## Key Concepts Covered
- Feature extraction
- Corner and blob detection
- Scale-invariant descriptors
- Image compression and reconstruction

---

# Installation

## Clone Repository

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

## Install Dependencies

```bash
pip install numpy matplotlib scipy scikit-image scikit-learn opencv-python
```

---

# Running the Programs

## Assignment 1a

```bash
python 1a.py
```

## Assignment 1b

```bash
python 1b.py
```

## Assignment 2

```bash
python 2.py
```

---

# Results Summary

## Morphological Operations
- Successfully highlighted damaged fabric regions
- Black-hat and hole filling gave the best defect visibility

## Chest X-ray Analysis
- Canny emphasized rib structures
- K-means segmented intensity regions
- SLIC superpixels best highlighted subtle abnormalities

## Feature Detection & PCA
- MSER detected stable regions
- Harris detected corners along boundaries
- SIFT extracted robust local descriptors
- PCA reconstructed compressed image representations

---

# Libraries Used

- OpenCV
- NumPy
- Matplotlib
- scikit-image
- Scikit-Learn
- SciPy

---

# Academic Purpose

This repository was created as part of Digital Image Processing coursework and is intended for educational and learning purposes.
