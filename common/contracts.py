"""HỢP ĐỒNG DỮ LIỆU CHUNG GIỮA M1, M2 VÀ M3."""
from dataclasses import dataclass
from typing import Tuple, Dict, Any
import numpy as np


@dataclass
class FruitObject:
    """Một quả đã được M1 tách khỏi nền trong một frame."""
    track_id: int
    frame_idx: int
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    crop_bgr: np.ndarray
    mask: np.ndarray
    contour: np.ndarray


# Các key M2 trả về và validate_features kiểm tra.
# hist_h (Hue Histogram) và hu (Hu Moments) đã được loại khỏi pipeline.
FEATURE_KEYS = (
    # Màu sắc
    "ripe_ratio",
    # Khuyết tật
    "defect_ratio",
    "n_spots",
    "defect_area_px",
    "defect_mask",
    # Hình dạng / kích thước
    "area_px",
    "perimeter_px",
    "circularity",
)


def validate_features(feat: Dict[str, Any]) -> None:
    """Raise KeyError nếu feature dict thiếu key bắt buộc."""
    missing = [key for key in FEATURE_KEYS if key not in feat]
    if missing:
        raise KeyError(f"Feature dict thiếu key: {missing}")


GRADE_1 = "LOAI 1"
GRADE_2 = "LOAI 2"
GRADE_3 = "LOAI 3"
GRADES = (GRADE_1, GRADE_2, GRADE_3)


def is_pass(label: str) -> bool:
    """Loại 1, Loại 2 = đạt; Loại 3 = không đạt."""
    return label in (GRADE_1, GRADE_2)
