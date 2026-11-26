"""CẤU HÌNH TẬP TRUNG CHO PIPELINE PHÂN LOẠI CHẤT LƯỢNG TRÁI CÂY.

M1: Median/Gaussian Blur, Background Surface, RGB Distance, Otsu,
    Shadow Suppression, Morphology.
M2: HSV/Color Slicing/Ripe Ratio, Radial Anomaly, Local Reference,
    RGB Distance/Otsu/Morphology, Contour/Area/Perimeter/Circularity.
M3: Rule-based Classification, Threshold Calibration, Majority Voting.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")

# ---------------------------------------------------------------- M1
PREPROCESS = dict(
    median_k=5,          # Median Blur: khử nhiễu xung
    gaussian_k=5,        # Gaussian Blur: làm mịn ảnh
    gaussian_sigma=1.0,
)

SEGMENT = dict(
    method="bg_dist",   # Phân đoạn bằng khoảng cách RGB tới nền dạng mặt cong
    bg_ring=0.08,        # Bề rộng dải viền dùng để khớp nền
    work_size=480,       # Cạnh dài tối đa khi xử lý mask ở độ phân giải làm việc
    bg_refit=True,       # Khớp lại nền bằng pixel ngoài vùng quả sơ bộ
    min_dist=30,         # Ngưỡng Otsu được giới hạn trong [min_dist, max_dist]
    max_dist=60,
    suppress_shadow=True,
    shadow_dS=25,
    open_k=5,
    close_k=9,
    fill_holes=True,
    min_area=8100,
)

TRACKER = dict(max_dist=80, max_missing=5)

# ---------------------------------------------------------------- M2
# Dải màu được xem là đạt để tính ripe_ratio. Hue theo thang OpenCV 0..179.
FRUIT_CFG = {
    "apple": dict(
        ripe_hue_ranges=[(0, 11), (13, 18), (165, 179)],
        ripe_s=[(70, 193), (70, 230), (70, 193)],
        ripe_v=[(90, 255), (90, 255), (90, 255)],
        radial_sat_max=40.0,
        radial_hue_ranges=[(0, 14), (14, 18)],
    ),
    "orange": dict(
        ripe_hue_ranges=[(12, 24)],
        ripe_s=[(180, 255)],
        ripe_v=[(115, 255)],
        radial_sat_max=170.0,
        radial_hue_ranges=[(0, 11), (25, 45)],
    ),
}

DEFECT = dict(
    smooth_k=5,
    erode_px=8,
    erode_ratio=0.06,
    ref_sigma_ratio=0.12,
    d0_min=32.0,
    use_otsu=True,
    d_global_min=70.0,
    radial_sat_power=2.0,
    radial_sat_thr=28.0,
    radial_val_thr=20.0,
    dark_v=45,
    highlight_s_max=210,
    highlight_v_min=195,
    open_k=5,
    close_k=5,
    min_spot_area_ratio=0.002,
    min_spot_area_px=15,
)

# ---------------------------------------------------------------- M3
VIDEO = dict(
    fps=25,
    width=960,
    height=540,
    belt_color=None,
    flatten_bg=True,
    fruit_size=320,
    speed_px=10,
    gap_px=180,
    feather=28,
    y_jitter=15,
)

PIPELINE = dict(
    zone=(0.35, 0.65),
    vote_frames=3,
    vote_step=2,
)

# Luật phân loại. calibrate.py chỉ hiệu chỉnh các ngưỡng được thiết kế để tìm kiếm.
THRESHOLDS = dict(
    g1_max_defect=5.0,
    g1_min_circ=0.85,
    g1_min_ripe=0.80,
    g2_max_defect=10.0,
    g3_max_circ=0.70,
    g3_max_ripe=0.30,
)

DISPLAY = dict(font_scale=0.6, thickness=2)
