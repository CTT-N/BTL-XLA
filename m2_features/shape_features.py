"""ĐẶC TRƯNG KÍCH THƯỚC VÀ HÌNH DẠNG.

Thay đổi tối ưu:
- Bổ sung ``include_hu`` cho phép bỏ phép tính 7 Hu Moments ở luồng dự đoán nhanh.
- Mặc định ``include_hu=True`` nên test, calibration và mã gọi cũ không đổi.
- Khi tắt Hu, key ``hu`` vẫn được trả về dưới dạng mảng 0 có 7 phần tử để
  tương thích ``FEATURE_KEYS`` và ``validate_features``.

Các đại lượng area, perimeter, circularity, đường kính hiệu dụng và aspect ratio
vẫn được tính như trước; không thay đổi thuật toán quyết định phân loại.
"""

import cv2
import numpy as np
import config
from common.utils import _largest_contour


def smooth_contour_perimeter(contour, window=9):
    """Tính chu vi trên contour đã làm trơn bằng trung bình trượt vòng tròn."""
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
    return float(
        np.sqrt(((smoothed - np.roll(smoothed, -1, axis=0)) ** 2).sum(axis=1)).sum()
    )


def compute_hu_moments(mask, log_scale=True):
    """Tính 7 Hu Moments; log_scale giúp các giá trị dễ so sánh hơn."""
    moments = cv2.moments(mask, binaryImage=True)
    hu = cv2.HuMoments(moments).flatten()
    if log_scale:
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return hu


def extract_shape_features(mask, cfg=None, *, include_hu=True):
    """Trích đặc trưng hình dạng.

    ``include_hu`` mặc định True để bảo toàn hành vi cũ. Nếu False, ``hu`` là
    mảng 0 (7,) và không gọi cv2.HuMoments.
    """
    cfg = cfg or config.SHAPE
    contour = _largest_contour(mask)

    if contour is None or cv2.contourArea(contour) <= 0:
        return {
            "area_px": 0,
            "perimeter_px": 0.0,
            "circularity": 0.0,
            "d_e_px": 0.0,
            "aspect_ratio": 1.0,
            "hu": np.zeros(7, dtype=np.float64),
        }

    area_px = int(cv2.countNonZero(mask))
    contour_area = float(cv2.contourArea(contour))
    perimeter = smooth_contour_perimeter(contour)
    circularity = (
        min(1.0, 4.0 * np.pi * contour_area / (perimeter ** 2))
        if perimeter > 0
        else 0.0
    )
    equivalent_diameter = 2.0 * np.sqrt(area_px / np.pi)

    _, (width, height), _ = cv2.minAreaRect(contour)
    aspect_ratio = (
        max(width, height) / min(width, height)
        if min(width, height) > 0
        else 1.0
    )

    hu = (
        compute_hu_moments(mask, cfg["hu_log_scale"])
        if include_hu
        else np.zeros(7, dtype=np.float64)
    )

    return {
        "area_px": area_px,
        "perimeter_px": perimeter,
        "circularity": float(circularity),
        "d_e_px": float(equivalent_diameter),
        "aspect_ratio": float(aspect_ratio),
        "hu": hu,
    }
