# CanSat Image Stitching

My CanSat project to combine overlapping images into a larger map using OpenCV. The repository includes the original Python algorithm, the exact timestamped images used in the project and a stitched-map example.

## Result

![Stitched map from five original project images](results/stitched_five_images.png)

The image above was regenerated from the original five-image sequence using `stitch.py`. The [original saved map](results/original_five_images.png) is also included.

## How it works

- ORB detects features in consecutive images.
- Hamming-distance matching finds corresponding keypoints.
- RANSAC estimates a homography and removes incorrect matches.
- Perspective transformations align each image in a common coordinate system.

## Run

```bash
pip install -r requirements.txt
python stitch.py --input pictures1 --output output/stitched_map.png
```

The original implementation is also included as `original_algorithm.py` (with shortened Slovenian comments). Run it from the project directory with `python original_algorithm.py`; it uses `pictures/` and writes the warped images and stitched map there.

## Original image sets

All three original input sets were tested with the command-line implementation:

| Folder | Input images | Output (pixels) | RANSAC inliers per pair |
| --- | ---: | --- | --- | --- |
| `pictures/` | 2 | 4624 × 3865 | 254 |
| `pictures1/` | 5 | 669 × 484 | 492, 151, 599, 340 |
| `pictures3/` | 7 | 3468 × 4624 | 61, 257, 353, 216, 97, 123 |

Use any of these folders with the `--input` option. The filenames preserve their original capture order. The inputs include original project aerial-image examples; they are not synthetic images. Some visible seams and black borders remain because this prototype uses image warping rather than blending or bundle adjustment.
