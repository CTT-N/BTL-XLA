"""PHÂN TÍCH MÀU SẮC.

Thay đổi tối ưu:
- Bổ sung ``include_histogram`` để luồng dự đoán nhanh có thể bỏ qua Hue Histogram.
- Bổ sung ``return_debug`` để trả ``ripe_mask`` đã tạo trong cùng lần chuyển HSV,
  tránh pipeline phải chuyển HSV và tính lại mặt nạ màu chín lần thứ hai.
- Mặc định giữ nguyên hành vi cũ: vẫn tính histogram và chỉ trả feature dict.

Lưu ý: khi ``include_histogram=False``, key ``hist_h`` vẫn tồn tại với mảng 0
đúng kích thước để tương thích ``common/contracts.py``. Không dùng chế độ này
cho hiệu chỉnh/calibration hoặc phân tích histogram.
"""

import cv2
import numpy as np
import config
from common.utils import ellipse_kernel


def compute_color_histogram(crop_bgr, mask, bins=32):
    """Tính histogram Hue chuẩn hóa trên các pixel thuộc mask."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], mask, [bins], [0, 180]).flatten()
    total = hist.sum()
    return hist / total if total > 0 else hist


def _circular_mean_hue(h_vals):
    """Tính trung bình Hue theo vòng tròn vì Hue=0 và Hue=179 gần nhau."""
    if h_vals.size == 0:
        return 0.0
    ang = h_vals.astype(np.float64) * 2.0 * np.pi / 180.0
    mean_angle = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    return float((mean_angle * 180.0 / (2.0 * np.pi)) % 180.0)


def ripe_pixel_mask(h, s, v, fruit_cfg):
    """Tạo mặt nạ pixel có màu nằm trong các dải màu chín của từng loại quả."""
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
    bins=None,
    cfg=None,
    *,
    include_histogram=True,
    return_debug=False,
):
    """Trích đặc trưng màu.

    Mặc định trả dict giống phiên bản cũ. Nếu ``return_debug=True``, trả
    ``(features, debug_data)``; ``debug_data['ripe_mask']`` là mặt nạ uint8
    {0,255} được tạo từ chính ảnh HSV đã làm mịn dùng để tính ripe_ratio.

    ``include_histogram=False`` chỉ bỏ phép tính histogram; key ``hist_h``
    vẫn được giữ với mảng 0 để không phá vỡ hợp đồng feature.
    """
    fruit_cfg = fruit_cfg or config.FRUIT_CFG[fruit]
    bins = int(bins or config.COLOR["hist_bins"])
    cfg = cfg or config.DEFECT

    fruit_area = int(cv2.countNonZero(mask))
    if fruit_area == 0:
        features = {
            "mean_h": 0.0,
            "mean_s": 0.0,
            "mean_v": 0.0,
            "hist_h": np.zeros(bins, dtype=np.float32),
            "ripe_ratio": 0.0,
        }
        if return_debug:
            return features, {"ripe_mask": np.zeros_like(mask, dtype=np.uint8)}
        return features

    # Giữ nguyên bước làm mịn và cách tính đặc trưng màu của phiên bản gốc.
    kernel_size = int(cfg["smooth_k"]) | 1
    smooth = cv2.GaussianBlur(crop_bgr, (kernel_size, kernel_size), 0)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)

    # Co mask để tách vùng ruột và dải viền.
    equivalent_diameter = 2.0 * np.sqrt(fruit_area / np.pi)
    erosion_size = max(
        int(cfg["erode_px"]),
        int(round(cfg["erode_ratio"] * equivalent_diameter)),
    )
    if erosion_size > 0:
        inner = cv2.erode(
            mask,
            ellipse_kernel(2 * erosion_size + 1),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    else:
        inner = mask.copy()

    if cv2.countNonZero(inner) < 50:
        inner = mask.copy()

    full_inside = mask > 0
    core_inside = inner > 0
    rim_mask = full_inside & ~core_inside

    h_core = hsv[..., 0][core_inside]
    s_core = hsv[..., 1][core_inside]
    v_core = hsv[..., 2][core_inside]

    ripe_core = ripe_pixel_mask(h_core, s_core, v_core, fruit_cfg)
    ripe_core_count = int(ripe_core.sum())
    rim_count = int(rim_mask.sum())
    total_count = int(full_inside.sum())

    if include_histogram:
        histogram = compute_color_histogram(smooth, inner, bins)
    else:
        histogram = np.zeros(bins, dtype=np.float32)

    features = {
        "mean_h": _circular_mean_hue(h_core),
        "mean_s": float(s_core.mean()) if s_core.size else 0.0,
        "mean_v": float(v_core.mean()) if v_core.size else 0.0,
        "hist_h": histogram,
        # Giữ nguyên giả định ban đầu: toàn bộ dải viền được tính là đạt.
        "ripe_ratio": float((ripe_core_count + rim_count) / total_count)
        if total_count > 0
        else 0.0,
    }

    if return_debug:
        # Giữ nguyên cách tạo mask minh họa của phiên bản trước: dùng ảnh crop
        # gốc (chưa GaussianBlur). Việc này chỉ phục vụ hiển thị; ripe_ratio
        # phía trên vẫn được tính từ ảnh đã làm mịn như thuật toán ban đầu.
        raw_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        ripe_full = ripe_pixel_mask(
            raw_hsv[..., 0], raw_hsv[..., 1], raw_hsv[..., 2], fruit_cfg
        ) & full_inside
        ripe_mask = ripe_full.astype(np.uint8) * 255
        return features, {"ripe_mask": ripe_mask}

    return features
