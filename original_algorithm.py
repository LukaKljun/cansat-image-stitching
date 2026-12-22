import cv2
import numpy as np
import os
from datetime import datetime

# Function to parse timestamp from filename
def parse_timestamp(filename):
    """
    Parse timestamp from filename like 'Screenshot 2025-03-17 210345.png'.
    Returns: datetime object
    """
    parts = filename.split()
    date_str = parts[1]  # e.g., '2025-03-17'
    time_str = parts[2].split('.')[0]  # e.g., '210345'
    time_formatted = f"{time_str[0:2]}:{time_str[2:4]}:{time_str[4:6]}"
    return datetime.strptime(f"{date_str} {time_formatted}", '%Y-%m-%d %H:%M:%S')

# Function to compute homography between two images
def compute_homography(img1, img2):
    """
    Compute homography matrix from img2 to img1 using ORB feature matching.
    Returns: homography matrix H or None if insufficient matches
    """
    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)
    
    if des1 is None or des2 is None:
        return None
    
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    
    if len(matches) < 10:
        return None
    
    points1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    points2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    
    H, _ = cv2.findHomography(points2, points1, cv2.RANSAC, 5.0)
    return H

# Main function
def main():
    # Directory containing images (update this to your image folder)
    directory = "pictures"
    image_files = [f for f in os.listdir(directory) if f.endswith(".png")]
    
    if len(image_files) < 2:
        print("Need at least 2 images to process.")
        return
    
    # Sort images by timestamp
    image_data = []
    for f in image_files:
        try:
            timestamp = parse_timestamp(f)
            image_data.append((f, timestamp))
        except Exception as e:
            print(f"Error parsing {f}: {e}")
            continue
    image_data.sort(key=lambda x: x[1])
    image_files = [data[0] for data in image_data]
    print("Processing images:", image_files)
    
    # Load images
    images = [cv2.imread(os.path.join(directory, f)) for f in image_files]
    images = [img for img in images if img is not None]
    if len(images) < 2:
        print("Not enough valid images loaded.")
        return
    
    # Initialize transformations with identity for the first image
    transformations = [np.eye(3)]
    
    # Compute cumulative transformations to align with the first image
    for i in range(1, len(images)):
        H = compute_homography(images[i-1], images[i])
        if H is None:
            print(f"Warning: Could not compute homography for {image_files[i]}. Using identity.")
            H = np.eye(3)
        T_prev = transformations[-1]
        T = np.dot(T_prev, H)
        transformations.append(T)
    
    # Compute the canvas size
    all_corners = []
    for i, T in enumerate(transformations):
        h, w = images[i].shape[:2]
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        transformed_corners = cv2.perspectiveTransform(corners[None, :, :], T)[0]
        all_corners.append(transformed_corners)
    
    all_points = np.vstack(all_corners)
    min_x, min_y = np.min(all_points, axis=0)
    max_x, max_y = np.max(all_points, axis=0)
    
    canvas_width = int(np.ceil(max_x - min_x))
    canvas_height = int(np.ceil(max_y - min_y))
    
    # Translation matrix to shift to positive coordinates
    T_trans = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]])
    
    # Final transformations
    final_transformations = [np.dot(T_trans, T) for T in transformations]
    
    # Optional: Save individual transformed images (uncomment if needed)
    for i, (img, T_final) in enumerate(zip(images, final_transformations)):
        warped = cv2.warpPerspective(img, T_final, (canvas_width, canvas_height))
        cv2.imwrite(os.path.join(directory, f"transformed_{i}.png"), warped)
    
    # Create the canvas and stitch the images
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    for i, img in enumerate(images):
        T_final = final_transformations[i]
        warped = cv2.warpPerspective(img, T_final, (canvas_width, canvas_height))
        mask = warped > 0  # Only update non-zero pixels
        canvas[mask] = warped[mask]  # Later images overwrite earlier ones
    
    # Save the stitched map
    map_path = os.path.join(directory, "stitched_map.png")
    cv2.imwrite(map_path, canvas)
    print(f"Stitched map saved as: {map_path}")

if __name__ == "__main__":
    main()