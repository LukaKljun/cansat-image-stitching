"""Generate an original, deterministic pair of overlapping test images."""
from pathlib import Path
import cv2
import numpy as np
from stitch import stitch


def main():
    rng = np.random.default_rng(42)
    canvas = np.full((330, 720, 3), (240, 239, 230), dtype=np.uint8)
    for _ in range(90):
        x, y = map(int, rng.integers([15, 15], [705, 315]))
        radius = int(rng.integers(3, 13))
        color = tuple(int(c) for c in rng.integers(30, 200, 3))
        cv2.circle(canvas, (x, y), radius, color, -1)
        cv2.line(canvas, (x-8, y+5), (x+12, y-9), (50, 65, 75), 1)
    for i, x in enumerate(range(70, 650, 140), 1):
        cv2.rectangle(canvas, (x, 135), (x+45, 193), (57, 91, 125), 2)
        cv2.putText(canvas, str(i), (x+12, 173), cv2.FONT_HERSHEY_SIMPLEX, .8, (35, 40, 50), 2)
    first, second = canvas[:, :475].copy(), canvas[:, 245:].copy()
    output = Path("demo")
    output.mkdir(exist_ok=True)
    cv2.imwrite(str(output / "01.png"), first)
    cv2.imwrite(str(output / "02.png"), second)
    panorama, stats = stitch([first, second])
    results = Path("results")
    results.mkdir(exist_ok=True)
    cv2.imwrite(str(results / "stitched_demo.png"), panorama)
    print("Synthetic demo:", panorama.shape, stats)


if __name__ == "__main__":
    main()
