# Ghi chú cập nhật tối ưu M2 và Web

## Các file được thay thế

- `m2_features/pipeline_md2.py`
- `web/services.py`
- `m2_features/shape_features.py`
- `m2_features/color_features.py`

## Thay đổi chính

1. `pipeline_md2.py`
   - Chỉ gọi `detect_defects()` một lần cho mỗi đối tượng.
   - Khi `return_debug=True`, bật `debug=True` ngay trong lần gọi đó và trả thêm `defect_result`, `defect_debug_steps`, `defect_mask`.
   - Nhận `ripe_mask` trực tiếp từ `extract_color_features()`, không tự chuyển HSV/tính lại trong pipeline.
   - Bổ sung `include_optional_features=True`; khi False thì bỏ Hue Histogram và Hu Moments, nhưng vẫn giữ đủ các key trong `FEATURE_KEYS`.

2. `web/services.py`
   - `analyze_defect()` chỉ định dạng debug data được truyền vào, không gọi lại `detect_defects()`.
   - `analyze_image(..., debug=True)` mặc định giữ nguyên phản hồi chi tiết hiện tại.
   - `analyze_image(..., debug=False)` không yêu cầu ảnh debug từ M1/M2, không dựng ảnh minh họa, không mã hóa Base64; trả `steps=[]`.
   - Xóa `_draw_boundary()` và import `detect_defects` không còn sử dụng.

3. `color_features.py`
   - `include_histogram=True` mặc định giữ cách tính histogram cũ.
   - `return_debug=True` trả thêm ripe mask được tính trong cùng lần xử lý HSV.
   - Khi tắt histogram, `hist_h` vẫn tồn tại dưới dạng mảng 0 đúng số bins.

4. `shape_features.py`
   - `include_hu=True` mặc định giữ cách tính Hu Moments cũ.
   - Khi tắt Hu, `hu` vẫn tồn tại dưới dạng mảng 0 có 7 phần tử.

## Cách gọi

- Giao diện web hiện tại: `analyze_image(image_bgr, fruit)` hoặc `analyze_image(image_bgr, fruit, debug=True)`.
- Chỉ cần dự đoán nhanh: `analyze_image(image_bgr, fruit, debug=False)`.
- Calibration/test mặc định: `extract_all_features(obj, fruit)` (vẫn tính Histogram và Hu như trước).
- Dự đoán không cần đặc trưng phụ: `extract_all_features(obj, fruit, include_optional_features=False)`.

## Tương thích và lưu ý

- Không sửa `common/contracts.py`, `FEATURE_KEYS`, `validate_features()`, classifier hoặc ngưỡng phân loại.
- Không đổi các phép tính quyết định `ripe_ratio`, `defect_ratio`, `circularity`.
- Khi `include_optional_features=False`, `hist_h` và `hu` là placeholder 0; không dùng kết quả này cho calibration hoặc phân tích các đặc trưng đó.
- `debug=True` là mặc định trong `analyze_image` để không làm hỏng giao diện đang cần `steps`. Chỉ chuyển sang False ở API/luồng dự đoán nhanh.
