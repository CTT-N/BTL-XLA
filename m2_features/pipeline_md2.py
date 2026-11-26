"""PIPELINE TRÍCH ĐẶC TRƯNG M2."""
from typing import Any, Dict, Literal, Tuple, overload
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
) -> Tuple[Dict[str, Any], Dict[str, Any]]: ...


@overload
def extract_all_features(
    obj: FruitObject,
    fruit: str = "apple",
    cfg=None,
    return_debug: Literal[False] = False,
) -> Dict[str, Any]: ...


def extract_all_features(obj, fruit="apple", cfg=None, return_debug=False):
    """Trích toàn bộ feature dict; tùy chọn trả thêm ảnh trung gian debug."""
    fruit_cfg = config.FRUIT_CFG[fruit]
    defect_cfg = cfg or config.DEFECT

    shape_features = extract_shape_features(obj.mask)
    color_result = extract_color_features(
        obj.crop_bgr,
        obj.mask,
        fruit,
        fruit_cfg,
        cfg=defect_cfg,
        return_debug=return_debug,
    )

    if return_debug:
        color_features, color_debug = color_result
    else:
        color_features = color_result
        color_debug = None

    # Chỉ gọi detect_defects một lần cho cả feature và ảnh debug.
    defect_features = detect_defects(
        obj.crop_bgr,
        obj.mask,
        defect_cfg,
        fruit_cfg,
        debug=return_debug,
    )

    raw_features = {**color_features, **defect_features, **shape_features}
    features = {key: raw_features[key] for key in FEATURE_KEYS}
    validate_features(features)

    if not return_debug:
        return features

    debug_data = {
        "ripe_mask": color_debug["ripe_mask"],
        "defect_mask": defect_features["defect_mask"],
        "defect_result": defect_features,
        "defect_debug_steps": defect_features.get("debug_steps", {}),
    }
    return features, debug_data
