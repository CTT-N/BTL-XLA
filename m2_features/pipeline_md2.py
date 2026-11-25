"""Pipeline trích đặc trưng M2.

Thay đổi tối ưu:
- Khi ``return_debug=True``, lấy ``ripe_mask`` trực tiếp từ lần trích màu,
  không chuyển HSV và tính ripe mask lại ở pipeline.
- Gọi ``detect_defects`` đúng một lần; nếu cần debug thì bật ``debug=True``
  ngay trong lần gọi đó và chuyển dữ liệu debug ra ngoài.
- Bổ sung ``include_optional_features``. Mặc định True để giữ nguyên dữ liệu
  test/calibration; đặt False để bỏ Hue Histogram và Hu Moments trong luồng
  dự đoán nhanh. Các key vẫn tồn tại theo FEATURE_KEYS với mảng 0 thay thế.
- Feature dict và cách tính ba đặc trưng quyết định (defect_ratio,
  circularity, ripe_ratio) không thay đổi.
"""

from typing import Any, Dict, Literal, Tuple, overload
import numpy as np
import config
from common.contracts import FruitObject, FEATURE_KEYS, validate_features
from .color_features import extract_color_features
from .defect_detection import detect_defects
from .shape_features import extract_shape_features


@overload
def extract_all_features(
    obj: FruitObject,
    fruit: str = "apple",
    cfg=None,
    *,
    return_debug: Literal[True],
    include_optional_features: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]: ...


@overload
def extract_all_features(
    obj: FruitObject,
    fruit: str = "apple",
    cfg=None,
    return_debug: Literal[False] = False,
    *,
    include_optional_features: bool = True,
) -> Dict[str, Any]: ...


def extract_all_features(
    obj: FruitObject,
    fruit: str = "apple",
    cfg=None,
    return_debug: bool = False,
    *,
    include_optional_features: bool = True,
):
    """Trích xuất feature dict; có thể trả thêm dữ liệu minh họa khi debug.

    Args:
        obj: FruitObject do M1 tạo.
        fruit: ``apple`` hoặc ``orange``.
        cfg: cấu hình defect tùy chọn; mặc định dùng config.DEFECT.
        return_debug: bật các ảnh trung gian phục vụ giao diện.
        include_optional_features: tính Hue Histogram và Hu Moments hay không.

    Returns:
        Feature dict nếu return_debug=False; nếu True trả
        ``(features, debug_data)``. debug_data gồm ripe_mask, defect_mask và
        defect_result (kết quả detect_defects chứa debug_steps).
    """
    fruit_cfg = config.FRUIT_CFG[fruit]

    shape = extract_shape_features(
        obj.mask,
        include_hu=include_optional_features,
    )

    color_result = extract_color_features(
        obj.crop_bgr,
        obj.mask,
        fruit,
        fruit_cfg,
        cfg=cfg or config.DEFECT,
        include_histogram=include_optional_features,
        return_debug=return_debug,
    )

    if return_debug:
        color, color_debug = color_result
    else:
        color = color_result
        color_debug = None

    # Chỉ một lần gọi detect_defects cho cả feature lẫn ảnh debug.
    defect = detect_defects(
        obj.crop_bgr,
        obj.mask,
        cfg or config.DEFECT,
        fruit_cfg,
        debug=return_debug,
    )

    raw_features = {**color, **defect, **shape}
    features = {key: raw_features[key] for key in FEATURE_KEYS}
    validate_features(features)

    if not return_debug:
        return features

    debug_data = {
        "ripe_mask": color_debug["ripe_mask"],
        "defect_mask": defect["defect_mask"],
        "defect_result": defect,
        "defect_debug_steps": defect.get("debug_steps", {}),
    }
    return features, debug_data
