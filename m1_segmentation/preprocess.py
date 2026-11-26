"""M1 - TIỀN XỬ LÝ ẢNH.

Chỉ sử dụng Median Blur và Gaussian Blur. Ảnh tiền xử lý dùng cho tách nền;
crop truyền sang M2 vẫn được lấy từ frame BGR gốc để không làm sai màu.
"""
import cv2
import config


def preprocess_frame(frame_bgr, cfg=None):
    """Áp dụng Median Blur và Gaussian Blur lên frame BGR."""
    cfg = cfg or config.PREPROCESS

    median_k = max(1, int(cfg["median_k"]) | 1)
    out = cv2.medianBlur(frame_bgr, median_k)

    gaussian_k = max(1, int(cfg["gaussian_k"]) | 1)
    out = cv2.GaussianBlur(out, (gaussian_k, gaussian_k), cfg["gaussian_sigma"])
    return out
