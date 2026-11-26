"""M1 - TÁCH QUẢ KHỎI NỀN BẰNG BACKGROUND SURFACE + RGB DISTANCE.

Luồng duy nhất:
1. Ước lượng nền dạng mặt cong bằng khớp đa thức.
2. Tính khoảng cách Euclid RGB giữa pixel và nền tại đúng vị trí pixel.
3. Dùng Otsu trên bản đồ khoảng cách, giới hạn ngưỡng trong [min_dist, max_dist].
4. Loại bóng đổ có sắc độ gần nền nhưng tối hơn nền.
5. Morphological Opening/Closing và lấp lỗ.
"""
import cv2
import numpy as np
import config


def _ellipse(k):
    k = max(1, int(k)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _poly_design(xn, yn):
    """Ma trận thiết kế [1, x, y, x², xy, y², (x²+y²)²]."""
    return np.stack(
        [
            np.ones_like(xn),
            xn,
            yn,
            xn * xn,
            xn * yn,
            yn * yn,
            (xn * xn + yn * yn) ** 2,
        ],
        axis=-1,
    )


def estimate_background_surface(img, ring_frac=0.08, n_iter=3, exclude=None):
    """Ước lượng nền dạng mặt cong (H,W,3) bằng bình phương tối thiểu lặp."""
    height, width = img.shape[:2]
    scale = max(1, int(round(max(height, width) / 160)))
    small = cv2.resize(
        img,
        (max(8, width // scale), max(8, height // scale)),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)

    small_h, small_w = small.shape[:2]
    yy, xx = np.mgrid[0:small_h, 0:small_w]
    x_norm = (xx / (small_w - 1)) * 2 - 1
    y_norm = (yy / (small_h - 1)) * 2 - 1
    design = _poly_design(x_norm, y_norm).reshape(-1, 7).astype(np.float64)
    pixels = small.reshape(-1, 3).astype(np.float64)

    ring_px = max(2, int(round(ring_frac * min(small_h, small_w))))
    ring = (
        np.minimum(
            np.minimum(xx, small_w - 1 - xx),
            np.minimum(yy, small_h - 1 - yy),
        ) < ring_px
    ).ravel()

    fit_set = ring
    if exclude is not None:
        excluded_small = cv2.resize(
            (exclude > 0).astype(np.uint8),
            (small_w, small_h),
            interpolation=cv2.INTER_NEAREST,
        ).ravel() > 0
        if (~excluded_small).sum() >= 0.12 * small_h * small_w:
            fit_set = ~excluded_small

    inliers = fit_set.copy()
    coefficients = None
    for _ in range(n_iter):
        if inliers.sum() < 30:
            break
        coefficients, *_ = np.linalg.lstsq(
            design[inliers], pixels[inliers], rcond=None
        )
        residual = np.linalg.norm(design @ coefficients - pixels, axis=1)
        residual_limit = max(
            12.0,
            3.0 * float(np.median(residual[fit_set])) + 6.0,
        )
        inliers = fit_set & (residual < residual_limit)

    if coefficients is None:
        # Trường hợp dữ liệu không đủ để khớp: dùng trung vị pixel trên dải viền.
        constant_background = np.median(pixels[ring], axis=0)
        return np.tile(constant_background.astype(np.float32), (height, width, 1))

    surface = design @ coefficients
    lower = np.percentile(pixels[inliers], 1, axis=0) - 15.0
    upper = np.percentile(pixels[inliers], 99, axis=0) + 15.0
    surface = np.clip(surface, lower, upper).reshape(small_h, small_w, 3)
    surface = surface.astype(np.float32)
    full_size = cv2.resize(surface, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(full_size, 0, 255)


def _bg_dist_mask(img, cfg):
    """Tính mask ở độ phân giải làm việc rồi phóng về kích thước gốc."""
    height, width = img.shape[:2]
    scale = max(1, int(np.ceil(max(height, width) / cfg.get("work_size", 480))))
    if scale == 1:
        return _bg_dist_mask_core(img, cfg)

    small = cv2.resize(
        img,
        (max(1, width // scale), max(1, height // scale)),
        interpolation=cv2.INTER_AREA,
    )
    small_mask = _bg_dist_mask_core(small, cfg)
    full_mask = cv2.resize(
        small_mask, (width, height), interpolation=cv2.INTER_LINEAR
    )
    return (full_mask > 127).astype(np.uint8) * 255


def _bg_dist_mask_core(img, cfg):
    """Tính RGB Distance, Otsu, refit nền và loại bóng đổ."""
    image_float = img.astype(np.float32)

    def make_distance_mask(background):
        distance = np.sqrt(((image_float - background) ** 2).sum(axis=2))
        distance_u8 = np.clip(distance, 0, 255).astype(np.uint8)
        otsu_threshold, _ = cv2.threshold(
            distance_u8,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        threshold = float(
            np.clip(otsu_threshold, cfg["min_dist"], cfg["max_dist"])
        )
        return distance > threshold

    background = estimate_background_surface(img, cfg.get("bg_ring", 0.08))
    foreground = make_distance_mask(background)

    if cfg.get("bg_refit", True) and foreground.any():
        radius = max(8, int(0.05 * min(img.shape[:2])))
        exclusion = cv2.dilate(
            foreground.astype(np.uint8) * 255,
            _ellipse(2 * radius + 1),
        )
        background = estimate_background_surface(
            img,
            cfg.get("bg_ring", 0.08),
            exclude=exclusion,
        )
        foreground = make_distance_mask(background)

    if cfg["suppress_shadow"]:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        background_hsv = cv2.cvtColor(
            np.clip(background, 0, 255).astype(np.uint8),
            cv2.COLOR_BGR2HSV,
        )
        shadow = (
            (hsv[..., 1].astype(np.int16)
             < background_hsv[..., 1].astype(np.int16) + cfg["shadow_dS"])
            & (hsv[..., 2] < background_hsv[..., 2])
            & (hsv[..., 2] > 0.4 * background_hsv[..., 2])
        )
        foreground &= ~shadow

    return foreground.astype(np.uint8) * 255


def clean_mask(mask, open_k=5, close_k=9, fill_holes=True):
    """Morphological Opening/Closing và lấp lỗ trong vùng quả."""
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(open_k))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, _ellipse(close_k))

    if fill_holes:
        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        filled = np.zeros_like(cleaned)
        cv2.drawContours(filled, contours, -1, 255, -1)
        cleaned = filled

    return cleaned


def segment_fruits(frame_pre, cfg=None, return_raw=False):
    """Tạo mask nhị phân; 255 là vùng quả, 0 là nền."""
    cfg = cfg or config.SEGMENT
    if cfg.get("method", "bg_dist") != "bg_dist":
        raise ValueError("Phiên bản tinh giản chỉ hỗ trợ SEGMENT.method='bg_dist'.")

    raw_mask = _bg_dist_mask(frame_pre, cfg)
    mask = clean_mask(
        raw_mask,
        cfg["open_k"],
        cfg["close_k"],
        cfg["fill_holes"],
    )
    if return_raw:
        return mask, raw_mask
    return mask
