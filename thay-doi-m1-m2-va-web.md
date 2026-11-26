# Ghi chú tinh giản pipeline M1, M2 và Web

## Phạm vi thay đổi

- M1 chỉ còn Median Blur, Gaussian Blur và phương pháp phân đoạn `bg_dist` dựa trên Background Surface, RGB Distance, Otsu, Shadow Suppression và Morphology.
- M2 màu chỉ xuất `ripe_ratio`; HSV và Color Slicing vẫn được dùng nội bộ để xác định pixel đạt.
- M2 hình dạng chỉ xuất `area_px`, `perimeter_px` và `circularity`.
- Hue Histogram, Hu Moments, các thống kê mean HSV, đường kính hiệu dụng và aspect ratio không còn được tính/trả về như feature.
- M2 defect đổi tên bước debug từ tên gây nhầm với K-means sang `3_radial_anomaly_vis`; thuật toán thực tế là Radial Anomaly Detection dùng `numpy.polyfit`.
- M3 tiếp tục giữ Rule-based Classification, Threshold Calibration, video tracking và Majority Voting.

## Các file mã nguồn được cập nhật

- `config.py`
- `common/contracts.py`
- `m1_segmentation/preprocess.py`
- `m1_segmentation/segment.py`
- `m1_segmentation/test_m1.py`
- `m2_features/color_features.py`
- `m2_features/shape_features.py`
- `m2_features/defect_detection.py`
- `m2_features/pipeline_md2.py`
- `m2_features/test_m2.py`
- `m3_classify_viz/calibrate.py`
- `m3_classify_viz/pipeline.py`
- `web/services.py`

## Hợp đồng feature M2 sau tinh giản

- Màu: `ripe_ratio`.
- Khuyết tật: `defect_ratio`, `n_spots`, `defect_area_px`, `defect_mask`.
- Hình dạng: `area_px`, `perimeter_px`, `circularity`.

`common/contracts.py` định nghĩa chính xác các key này trong `FEATURE_KEYS`; `extract_all_features()` lọc theo danh sách và gọi `validate_features()`.
