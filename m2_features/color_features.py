"""TRÍCH ĐẶC TRƯNG MÀU: HSV, COLOR SLICING VÀ RIPE RATIO."""
import cv2
import numpy as np
import config
from common.utils import ellipse_kernel


def ripe_pixel_mask(h, s, v, fruit_cfg):
    """Tạo mask pixel nằm trong các dải HSV được xem là màu đạt."""
    in_range = np.zeros(h.shape, dtype=bool)
    for index, (hue_low, hue_high) in enumerate(fruit_cfg["ripe_hue_ranges"]):
        saturation_low, saturation_high = fruit_cfg["ripe_s"][index]
        value_low, value_high = fruit_cfg["ripe_v"][index]
        in_range |= (
            (h >= hue_low)
            & (h <= hue_high)
            & (s >= saturation_low)
            & (s <= saturation_high)
            & (v >= value_low)
            & (v <= value_high)
        )
    return in_range


def extract_color_features(
    crop_bgr,
    mask,
    fruit="apple",
    fruit_cfg=None,
    cfg=None,
    *,
    return_debug=False,
):
    """Dùng HSV/Color Slicing để tính ripe_ratio; không tạo feature mean HSV hay Histogram."""
    fruit_cfg = fruit_cfg or config.FRUIT_CFG[fruit]
    cfg = cfg or config.DEFECT

    fruit_area = int(cv2.countNonZero(mask))
    if fruit_area == 0:
        features = {"ripe_ratio": 0.0}
        if return_debug:
            return features, {"ripe_mask": np.zeros_like(mask, dtype=np.uint8)}
        return features

    kernel_size = int(cfg["smooth_k"]) | 1
    smoothed = cv2.GaussianBlur(crop_bgr, (kernel_size, kernel_size), 0)
    hsv = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV)

    equivalent_diameter = 2.0 * np.sqrt(fruit_area / np.pi)
    erosion_size = max(
        int(cfg["erode_px"]),
        int(round(cfg["erode_ratio"] * equivalent_diameter)),
    )
    if erosion_size > 0:
        inner_mask = cv2.erode(
            mask,
            ellipse_kernel(2 * erosion_size + 1),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    else:
        inner_mask = mask.copy()

    if cv2.countNonZero(inner_mask) < 50:
        inner_mask = mask.copy()

    full_inside = mask > 0
    core_inside = inner_mask > 0
    rim_mask = full_inside & ~core_inside

    h_core = hsv[..., 0][core_inside]
    s_core = hsv[..., 1][core_inside]
    v_core = hsv[..., 2][core_inside]

    ripe_core = ripe_pixel_mask(h_core, s_core, v_core, fruit_cfg)
    ripe_core_count = int(ripe_core.sum())
    rim_count = int(rim_mask.sum())
    total_count = int(full_inside.sum())

    features = {
        # Giữ giả định hiện tại: toàn bộ dải viền được tính là đạt.
        "ripe_ratio": float((ripe_core_count + rim_count) / total_count)
        if total_count > 0
        else 0.0,
    }

    if return_debug:
        raw_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        ripe_full = ripe_pixel_mask(
            raw_hsv[..., 0],
            raw_hsv[..., 1],
            raw_hsv[..., 2],
            fruit_cfg,
        ) & full_inside
        ripe_mask = ripe_full.astype(np.uint8) * 255
        return features, {"ripe_mask": ripe_mask}

    return features
