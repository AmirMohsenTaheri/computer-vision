# OpenCV Document Scanner

A Python document scanning pipeline built with **OpenCV** and **NumPy** that detects a paper sheet on a desk, approximates its four corners, applies a perspective warp to flatten it, enhances readability, and exports both intermediate debug images and final scans.

## Features

- **Resolution-aware resizing:** Resizes the input image to `640x640` (`INTER_CUBIC`) for faster contour detection while tracking separate `scale_x` and `scale_y` factors to map corners back to the original image.
- **Edge & contour detection:** Converts to grayscale, applies Gaussian blur, runs Canny edge detection, and closes gaps with morphological dilation.
- **Four-corner extraction with fallback:** Uses `convexHull` and multi-epsilon `approxPolyDP` to find a convex quadrilateral, with a `minAreaRect` fallback and dimension guards to avoid degenerate/empty warps.
- **Corner ordering & perspective warp:** Orders points (`TL`, `TR`, `BR`, `BL`), computes target dimensions, and applies `getPerspectiveTransform` + `warpPerspective` (with optional rotation).
- **Scan enhancement:** Applies **CLAHE** contrast normalization followed by Gaussian adaptive thresholding for a clean black-and-white scan.
- **Safe output paths:** Supports script-relative paths (`BASE_DIR`) so running from another working directory (such as VS Code) does not trigger `PermissionError` in protected folders.

## Project Structure

```text
openCV-proj/
├── main.py
├── image/
│   └── 1.jpg
│   └── 2.jpg
│   └── 3.jpg
├── output/              # Generated automatically on run
│   ├── out_contours_640.jpg
│   ├── out_corners_640.jpg
│   ├── out_warped_color.jpg
│   └── out_scanned_bw.jpg
└── README.md
```

## Requirements

- Python 3.10+
- `opencv-python` (`cv2`)
- `numpy`

Install dependencies:

```bash
pip install opencv-python numpy
```

## Usage

1. Place your input image at `image/3.jpg` (or update `IMAGE_PATH` in `main.py`).
2. Run the script from the project root:

```bash
python main.py
```

If you run from another working directory or IDE, anchor paths to the script location to avoid `PermissionError: [WinError 5] Access is denied`:

```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(BASE_DIR, "image", "3.jpg")
OUT_DIR = os.path.join(BASE_DIR, "output")
```

## Outputs

- `output/out_contours_640.jpg`: All detected contours drawn on the `640x640` preview.
- `output/out_corners_640.jpg`: Selected document boundary in red on the `640x640` preview.
- `output/out_warped_color.jpg`: Perspective-corrected color scan from the original image.
- `output/out_scanned_bw.jpg`: Enhanced black-and-white scanned document.

## ✅ You can find me at:
1. [![Linkedin](https://i.sstatic.net/gVE0j.png) LinkedIn](https://www.linkedin.com/in/amirmohsen-taheri)
2. [![GitHub](https://i.sstatic.net/tskMh.png) GitHub](https://github.com/AmirMohsenTaheri)
4. **Gmail** : **amirmohsentaheri.k@gmail.com**