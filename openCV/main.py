import os
import cv2 as cv
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """ordering: TL, TR, BR, BL"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


# -------------------------------- Upload IMG (1) --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_PATH = os.path.join(BASE_DIR, "image", "3.jpg")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)

img = cv.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"img not find: {IMAGE_PATH}")

orig_h, orig_w = img.shape[:2]
target_w, target_h = 640, 640

main_img = cv.resize(img, (target_w, target_h), interpolation=cv.INTER_CUBIC)
scale_x = orig_w / float(target_w)
scale_y = orig_h / float(target_h)

# print("Resized shape:", main_img.shape[:2])

# -------------------------------- Preprocessing (2) --------------------------------------------------
gray = cv.cvtColor(main_img, cv.COLOR_BGR2GRAY)
blur = cv.GaussianBlur(gray, (7, 7), cv.BORDER_DEFAULT)


canny = cv.Canny(blur, 50, 150)
kernel = cv.getStructuringElement(cv.MORPH_RECT, (5, 5))
canny_dilated = cv.dilate(canny, kernel, iterations=2)

# -------------------------------- Contour Detection (3) -----------------------------------------------
contours, hierarchy = cv.findContours(canny_dilated, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
print(f"num of contour = {len(contours)}")

contour_canvas = main_img.copy()
cv.drawContours(contour_canvas, contours, contourIdx=-1, color=(0, 255, 0), thickness=2)
cv.imshow("contours_all", contour_canvas)

# -------------------------------- Corner Detection (4) ------------------------------------------------
img_area = target_w * target_h
contours_sorted = sorted(contours, key=cv.contourArea, reverse=True)

doc_contour = None
for i, c in enumerate(contours_sorted[:10]):
    area = cv.contourArea(c)
    if area < img_area * 0.20:
        continue

    hull = cv.convexHull(c)
    peri = cv.arcLength(hull, True)

    for eps in (0.015, 0.02, 0.03, 0.05, 0.08):
        approx = cv.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv.isContourConvex(approx):
            doc_contour = approx
            print(f"found 4 corner: index={i}, eps={eps}, area={area:.0f}")
            break
    if doc_contour is not None:
        break


if doc_contour is None and contours_sorted:
    rect_box = cv.minAreaRect(contours_sorted[0])
    (cx, cy), (bw, bh), angle = rect_box
    if bw > 100 and bh > 100:
        print("4-side corner not found, using: minAreaRect.")
        doc_contour = cv.boxPoints(rect_box).reshape(4, 1, 2).astype("float32")
    else:
        raise RuntimeError("No valid contour found for the sheet; adjust the Canny thresholds.")

preview_corners = main_img.copy()
cv.polylines(preview_corners, [doc_contour.astype(np.int32)], isClosed=True, color=(0, 0, 255), thickness=3)
cv.imshow("detected_corners", preview_corners)

# -------------------------------- Perspective Transformation (5) ---------------------------------------
pts = doc_contour.reshape(4, 2).astype("float32")
pts[:, 0] = np.clip(pts[:, 0] * scale_x, 0, orig_w - 1)
pts[:, 1] = np.clip(pts[:, 1] * scale_y, 0, orig_h - 1)

rect = order_points(pts)
(tl, tr, br, bl) = rect

widthA = np.linalg.norm(br - bl)
widthB = np.linalg.norm(tr - tl)
maxWidth = int(max(widthA, widthB))

heightA = np.linalg.norm(tr - br)
heightB = np.linalg.norm(tl - bl)
maxHeight = int(max(heightA, heightB))

if maxWidth < 50 or maxHeight < 50:
    raise ValueError(f"The output dimensions are invalid.{maxWidth}x{maxHeight}")

pad = 4
dst = np.array(
    [
        [pad, pad],
        [maxWidth - 1 - pad, pad],
        [maxWidth - 1 - pad, maxHeight - 1 - pad],
        [pad, maxHeight - 1 - pad],
    ],
    dtype="float32",
)

M = cv.getPerspectiveTransform(rect, dst)
warped = cv.warpPerspective(img, M, (maxWidth, maxHeight))

# warped = cv.rotate(warped, cv.ROTATE_90_CLOCKWISE)

cv.imshow("warp_color", warped)

# -------------------------------- Image Enhancement (6) -----------------------------------------------
warped_gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)

clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced_gray = clahe.apply(warped_gray)

scanned_bw = cv.adaptiveThreshold(
    enhanced_gray,
    255,
    cv.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv.THRESH_BINARY,
    blockSize=31,
    C=15,
)
cv.imshow("scanned_bw", scanned_bw)


cv.imwrite(os.path.join(OUT_DIR, "out_contours_640.jpg"), contour_canvas)
cv.imwrite(os.path.join(OUT_DIR, "out_corners_640.jpg"), preview_corners)
cv.imwrite(os.path.join(OUT_DIR, "out_warped_color.jpg"), warped)
cv.imwrite(os.path.join(OUT_DIR, "out_scanned_bw.jpg"), scanned_bw)

cv.waitKey(0)
cv.destroyAllWindows()