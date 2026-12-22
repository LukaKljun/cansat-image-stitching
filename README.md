# CanSat Image Stitching

Computer vision project developed in the context of CanSat to combine overlapping camera images into a larger map. The original implementation is provided alongside a cleaned-up command-line version with validation of feature matches and canvas dimensions.

## How it works

- ORB detects and describes keypoints in the overlapping images.
- A Hamming-distance matcher finds corresponding features.
- RANSAC estimates a projective homography, rejecting inconsistent matches.
- Homographies are accumulated into a common coordinate system.
- Perspective warping and a validity mask assemble the final panorama.

## Demonstration

The examples below are **synthetic test images**, not original flight images.

| First input | Second input |
|---|---|
| ![First overlapping image](demo/01.png) | ![Second overlapping image](demo/02.png) |

![Synthetic stitched panorama](results/stitched_demo.png)

The synthetic test produced a 720 × 332 panorama from 727 feature matches (537 RANSAC inliers). The command-line implementation was also checked locally on two original overlapping photographs; those photographs are not redistributed.

## Run

```bash
pip install -r requirements.txt
python make_demo.py
python stitch.py --input demo --output output/stitched_map.png
```

For different images, point the input option at a directory of sequential photos with substantial overlap. Files are sorted lexicographically. The stitcher stops on an unreliable match rather than silently producing an invalid panorama.

## Files

- original_algorithm.py — original CanSat implementation.
- stitch.py — portable command-line version with additional checks.
- make_demo.py — deterministic synthetic example.

This is a research prototype; it does not perform bundle adjustment, geometric calibration, or seam optimisation. Results depend on overlap, texture and camera geometry.
