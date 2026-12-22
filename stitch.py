"""CanSat image stitching using ORB, Hamming matching and RANSAC homography."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def estimate_homography(reference, moving):
    """Estimate a transformation mapping the moving image into the reference."""
    orb = cv2.ORB_create(nfeatures=2000)
    kp1, desc1 = orb.detectAndCompute(reference, None)
    kp2, desc2 = orb.detectAndCompute(moving, None)
    if desc1 is None or desc2 is None:
        raise ValueError("Insufficient features in one of the images.")
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc1, desc2)
    if len(matches) < 10:
        raise ValueError(f"Only {len(matches)} feature matches; at least 10 required.")
    reference_points = np.float32([kp1[m.queryIdx].pt for m in matches])
    moving_points = np.float32([kp2[m.trainIdx].pt for m in matches])
    h, mask = cv2.findHomography(moving_points, reference_points, cv2.RANSAC, 5.0)
    if h is None or mask is None or int(mask.sum()) < 8 or not np.isfinite(h).all():
        raise ValueError("Unable to find a reliable homography.")
    return h, len(matches), int(mask.sum())


def stitch(images, max_pixels=40_000_000):
    """Stitch an ordered image sequence and return a panorama and match statistics."""
    images = list(images)
    if len(images) < 2:
        raise ValueError("At least two overlapping images are required.")
    transforms = [np.eye(3)]
    stats = []
    for reference, moving in zip(images, images[1:]):
        h, match_count, inliers = estimate_homography(reference, moving)
        transforms.append(transforms[-1] @ h)
        stats.append((match_count, inliers))
    corners = []
    for image, transform in zip(images, transforms):
        height, width = image.shape[:2]
        points = np.float32([[0, 0], [width, 0], [width, height], [0, height]])[None]
        corners.append(cv2.perspectiveTransform(points, transform)[0])
    all_corners = np.vstack(corners)
    if not np.isfinite(all_corners).all():
        raise ValueError("Non-finite transformed image bounds.")
    left, top = np.floor(all_corners.min(axis=0)).astype(np.int64)
    right, bottom = np.ceil(all_corners.max(axis=0)).astype(np.int64)
    width, height = int(right-left), int(bottom-top)
    if width <= 0 or height <= 0 or width * height > max_pixels:
        raise ValueError(f"Unsafe canvas dimensions: {width} x {height}")
    translation = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], dtype=float)
    panorama = np.zeros((height, width, 3), dtype=np.uint8)
    for image, transform in zip(images, transforms):
        matrix = translation @ transform
        warped = cv2.warpPerspective(image, matrix, (width, height))
        mask = cv2.warpPerspective(np.ones(image.shape[:2], dtype=np.uint8), matrix,
                                   (width, height), flags=cv2.INTER_NEAREST).astype(bool)
        panorama[mask] = warped[mask]
    return panorama, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory of overlapping images in capture order")
    parser.add_argument("--output", type=Path, default=Path("output/stitched_map.png"))
    args = parser.parse_args()
    files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
                   and not p.name.startswith(("transformed_", "stitched_map")))
    images = []
    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        images.append(image)
    result, stats = stitch(images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), result):
        raise OSError(f"Could not write {args.output}")
    for i, (matches, inliers) in enumerate(stats, 1):
        print(f"Pair {i}: {matches} matches, {inliers} RANSAC inliers")
    print(f"Saved {result.shape[1]} x {result.shape[0]} panorama to {args.output}")


if __name__ == "__main__":
    main()
