"""ĐẶC TRƯNG HÌNH DẠNG: CONTOUR, AREA, PERIMETER VÀ CIRCULARITY."""
import cv2
import numpy as np
from common.utils import _largest_contour


def smooth_contour_perimeter(contour, window=9):
    """Tính chu vi trên contour làm trơn bằng trung bình trượt vòng tròn."""
    points = contour.reshape(-1, 2).astype(np.float64)
    point_count = len(points)
    if point_count < window * 2:
        return float(cv2.arcLength(contour, True))

    padding = window // 2
    extended = np.vstack([points[-padding:], points, points[:padding]])
    kernel = np.ones(window, dtype=np.float64) / window
    smooth_x = np.convolve(extended[:, 0], kernel, mode="valid")
    smooth_y = np.convolve(extended[:, 1], kernel, mode="valid")
    smoothed = np.stack([smooth_x, smooth_y], axis=1)
    differences = smoothed - np.roll(smoothed, -1, axis=0)
    return float(np.sqrt((differences ** 2).sum(axis=1)).sum())


def extract_shape_features(mask):
    """Trích đúng ba đặc trưng hình dạng: area, perimeter và circularity."""
    contour = _largest_contour(mask)
    if contour is None or cv2.contourArea(contour) <= 0:
        return {
            "area_px": 0,
            "perimeter_px": 0.0,
            "circularity": 0.0,
        }

    area_px = int(cv2.countNonZero(mask))
    contour_area = float(cv2.contourArea(contour))
    perimeter = smooth_contour_perimeter(contour)
    circularity = (
        min(1.0, 4.0 * np.pi * contour_area / (perimeter ** 2))
        if perimeter > 0
        else 0.0
    )
    return {
        "area_px": area_px,
        "perimeter_px": perimeter,
        "circularity": float(circularity),
    }
