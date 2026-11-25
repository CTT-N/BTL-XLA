# Hệ thống phân loại chất lượng trái cây
(Classical Computer Vision - không sử dụng Deep Learning)

Mọi lệnh chạy ở thư mục gốc dự án (nơi có `config.py`).

## 1. Cài đặt

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Chuẩn bị dữ liệu thật

Dữ liệu ảnh nguồn đặt trong:

```text
data/raw/Apple/Fresh/
data/raw/Apple/Rotten/
data/raw/Orange/Fresh/
data/raw/Orange/Rotten/
```

Tạo tập `calib`, `test` và manifest:

```powershell
python -m m1_segmentation.curate_dataset
```

Sau khi chạy, cấu trúc dữ liệu dự kiến:

```text
data/
├── raw/
├── calib/
│   ├── apple/
│   │   ├── healthy/
│   │   └── rotten/
│   └── orange/
│       ├── healthy/
│       └── rotten/
├── test/
│   ├── apple/
│   │   ├── healthy/
│   │   └── rotten/
│   └── orange/
│       ├── healthy/
│       └── rotten/
└── manifest.csv
```

`manifest.csv` chứa các trường `path`, `fruit`, `label`, `split`, `original`.
Các bài test đọc đường dẫn từ manifest; không tự sinh ảnh trái cây.

## 3. Kiểm thử từng module bằng ảnh thật

### M1 - Phân đoạn

```powershell
python -m m1_segmentation.test_m1
python -m m1_segmentation.test_m1 --fruit apple --split calib --n 12
python -m m1_segmentation.test_m1 --fruit orange --split test --label rotten --n 12
```

Có thể chỉ định một thư mục ảnh:

```powershell
python -m m1_segmentation.test_m1 --folder data/calib/apple/healthy --n 12
```

M1 báo số vùng phát hiện, tỷ lệ diện tích mask và lưu ảnh minh họa vào `outputs/figures/`.
Manifest hiện chỉ có nhãn chất lượng, không có ground-truth mask; do đó không thể tính IoU định lượng nếu chưa gán mask chuẩn.

### M2 - Trích xuất đặc trưng

```powershell
python -m m2_features.test_m2
python -m m2_features.test_m2 --fruit apple --split calib --n 10
python -m m2_features.test_m2 --fruit orange --split test --label rotten
```

Hoặc chạy một ảnh cụ thể:

```powershell
python -m m2_features.test_m2 --image data/calib/apple/healthy/ten_anh.png --fruit apple
```

M2 dùng `detect_fruits()` của M1 để lấy `FruitObject`, sau đó mới gọi `extract_all_features()`.
Không sử dụng mask Otsu-S tạm trong bài test M2.

### M3 - Phân loại và tích hợp

```powershell
python -m m3_classify_viz.test_m3
python -m m3_classify_viz.test_m3 --fruit orange
python -m m3_classify_viz.test_m3 --fruit apple --n-per-label 10
python -m m3_classify_viz.test_m3 --skip-video
```

M3 gồm:
- Kiểm tra luật phân loại và majority vote bằng các giá trị đầu vào xác định.
- Kiểm tra ảnh tĩnh thật trên tập `calib`.
- Chọn ảnh thật thuộc tập `test` từ manifest.
- Gọi `make_conveyor_video()` để ghép ảnh thật thành video băng chuyền.
- Chạy pipeline video M1 -> tracker -> M2 -> classifier -> majority vote.
- Ghép kết quả với ground truth theo vị trí và tính Accuracy, Precision, Recall, F1.

Video, CSV ground truth, CSV dự đoán và confusion matrix được lưu trong `outputs/videos/` và `outputs/figures/`.

**Không đặt điều kiện cứng Accuracy >= 90% trong bài test tích hợp.** Accuracy là kết quả đánh giá thuật toán trên dữ liệu thực. Nếu thấp, cần phân tích các ảnh phân loại sai và nguyên nhân ở M1/M2/M3, không nên sửa test để che lỗi.

## 4. Hiệu chỉnh và đánh giá

Chỉ dùng `calib` để hiệu chỉnh ngưỡng:

```powershell
python -m m3_classify_viz.calibrate --fruit apple
python -m m3_classify_viz.calibrate --fruit orange
```

Đánh giá trên tập test:

```powershell
python -m m3_classify_viz.calibrate --fruit apple --split test
python -m m3_classify_viz.calibrate --fruit orange --split test
```

Không dùng tập `test` để chọn lại ngưỡng. Việc đó gây rò rỉ dữ liệu đánh giá và làm kết quả báo cáo lạc quan hơn thực tế.

## 5. Kiểm thử video băng chuyền độc lập

Tạo video từ ảnh thật trong manifest:

```powershell
python -m m3_classify_viz.make_video --fruit apple --split test --n 5
python -m m3_classify_viz.make_video --fruit orange --split test --n 5
```

Mặc định mỗi lệnh lấy tối đa 5 ảnh `healthy` và 5 ảnh `rotten`.
Video và file ground truth được lưu trong `data/videos/`.

## 6. Trang web minh họa pipeline

```powershell
python web/app.py
```

Mở `http://127.0.0.1:5000`.

## 7. Quy ước và giới hạn đánh giá

- Chỉ chỉnh ngưỡng bằng tập `calib`; tập `test` chỉ dùng để đánh giá cuối cùng.
- Nhãn `healthy` kỳ vọng được phân loại LOAI 1 hoặc LOAI 2; nhãn `rotten` kỳ vọng LOAI 3.
- `test_m1.py` hiện kiểm tra số vật thể, tỷ lệ mask và ảnh biên. Để tính IoU cần tạo ground-truth mask cho ảnh thật.
- `test_m2.py` dùng mask từ M1; nếu M1 phân đoạn sai thì đặc trưng M2 cũng bị ảnh hưởng. Khi đọc kết quả cần xem ảnh minh họa.
- Video băng chuyền là video mô phỏng chuyển động từ ảnh thật, không phải video quay thực tế. Nó kiểm tra tích hợp tracker và bỏ phiếu theo thời gian, nhưng không thay thế kiểm thử trên camera/video thực.
- Mô hình có thể bỏ sót vết hỏng cùng màu vỏ hoặc rất mờ; các trường hợp này cần được ghi nhận trong báo cáo.