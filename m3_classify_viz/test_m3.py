"""
TEST MODULE 3 - KIỂM THỬ PHÂN LOẠI VÀ TÍCH HỢP TRÊN ẢNH THẬT.

Chạy từ thư mục gốc dự án:
    python -m m3_classify_viz.test_m3
    python -m m3_classify_viz.test_m3 --fruit orange
    python -m m3_classify_viz.test_m3 --fruit apple --n-per-label 10
    python -m m3_classify_viz.test_m3 --skip-video

Nguồn dữ liệu:
- Kiểm tra ảnh tĩnh: data/manifest.csv, split=calib.
- Kiểm thử video: ảnh thật trong data/manifest.csv, split=test.
- Video đầu vào được tạo bằng make_conveyor_video(); không tạo quả/ảnh giả lập.

Chú ý:
- Bài test không tự đặt ngưỡng Accuracy >= 90%, vì đó là tiêu chí đánh giá mô hình
  trên dữ liệu thực chứ không phải điều kiện kiểm tra cú pháp/tính toàn vẹn pipeline.
- Accuracy, Precision, Recall, F1 và số quả ghép được vẫn được in ra để đánh giá.
"""

import argparse
import os

import cv2

import config
from common.contracts import (
    GRADE_1,
    GRADE_2,
    GRADE_3,
)
from common.utils import imread, imwrite
from m1_segmentation.pipeline_m1 import detect_fruits
from m2_features.pipeline_md2 import extract_all_features
from .classifier import classify_rule_based, majority_grade, load_thresholds
from .make_video import select_from_manifest, make_conveyor_video
from .pipeline import run_pipeline
from .evaluate import binary_metrics, evaluate_video, print_metrics


def test_classifier():
    """Kiểm tra luật phân loại bằng các giá trị đặc trưng xác định."""
    thresholds = dict(config.THRESHOLDS)
    good_shape_color = {"circularity": 0.95, "ripe_ratio": 0.95}

    assert classify_rule_based(
        {"defect_ratio": 0.2, **good_shape_color}, thresholds
    )[0] == GRADE_1

    # Ngưỡng g1_max_defect=5.0: giá trị đúng bằng 5% thuộc LOAI 2.
    assert classify_rule_based(
        {"defect_ratio": 5.0, **good_shape_color}, thresholds
    )[0] == GRADE_2

    assert classify_rule_based(
        {"defect_ratio": 9.0, **good_shape_color}, thresholds
    )[0] == GRADE_2

    assert classify_rule_based(
        {"defect_ratio": 25.0, **good_shape_color}, thresholds
    )[0] == GRADE_3

    assert classify_rule_based(
        {"defect_ratio": 0.2, "circularity": 0.6, "ripe_ratio": 0.9},
        thresholds,
    )[0] == GRADE_3

    assert classify_rule_based(
        {"defect_ratio": 0.2, "circularity": 0.8, "ripe_ratio": 0.9},
        thresholds,
    )[0] == GRADE_2

    assert classify_rule_based(
        {"defect_ratio": 0.2, "circularity": 0.95, "ripe_ratio": 0.2},
        thresholds,
    )[0] == GRADE_3

    assert classify_rule_based(
        {"defect_ratio": 0.2, "circularity": 0.95, "ripe_ratio": 0.5},
        thresholds,
    )[0] == GRADE_2

    assert majority_grade([GRADE_1, GRADE_3, GRADE_3]) == GRADE_3
    assert majority_grade([GRADE_1, GRADE_3]) == GRADE_3

    print("[OK] Luật phân loại và bỏ phiếu đa số.")


def _get_real_items(fruit, split, n_per_label, seed=0):
    """Chọn ảnh thật từ manifest và kiểm tra số lượng/tồn tại của file."""
    manifest_path = os.path.join(config.DATA_DIR, "manifest.csv")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            f"Không tìm thấy {manifest_path}. "
            "Hãy chạy m1_segmentation.curate_dataset trước."
        )

    items = select_from_manifest(
        manifest_path,
        config.DATA_DIR,
        fruit,
        split,
        n_per_label,
        seed=seed,
    )

    expected_count = n_per_label * 2
    if len(items) != expected_count:
        raise ValueError(
            f"Manifest chỉ cung cấp {len(items)}/{expected_count} ảnh "
            f"cho fruit={fruit}, split={split}. "
            "Cần đủ ảnh healthy và rotten."
        )

    missing = [item["path"] for item in items if not os.path.isfile(item["path"])]
    if missing:
        preview = "\n".join(missing[:5])
        raise FileNotFoundError(
            f"Có {len(missing)} ảnh trong manifest không tồn tại. "
            f"Một số đường dẫn:\n{preview}\n"
            "Hãy kiểm tra data/manifest.csv và thư mục data."
        )

    return items


def test_static_image_pipeline(fruit="apple", n_per_label=3):
    """
    Kiểm tra ảnh tĩnh thật qua M1 -> M2 -> M3 trên tập calib.

    Tập calib được dùng ở đây để smoke-test. Không dùng kết quả này để báo cáo
    hiệu năng cuối cùng; đánh giá cuối cùng dùng split=test.
    """
    items = _get_real_items(fruit, "calib", n_per_label)
    y_true_fail = []
    y_pred_fail = []
    detected_count = 0
    thresholds = load_thresholds(fruit)

    print(
        f"\n=== KIỂM THỬ ẢNH TĨNH THẬT: {fruit}, "
        f"calib, {len(items)} ảnh ==="
    )

    for item in items:
        image = imread(item["path"])

        objects, _ = detect_fruits(image)

        # healthy -> False (không đạt là positive=False)
        # rotten  -> True
        actual_fail = item["label"] == "rotten"
        y_true_fail.append(actual_fail)

        if not objects:
            # Không phát hiện được quả được tính là lỗi hệ thống/không đạt
            # trong phép đo end-to-end, không âm thầm bỏ mẫu này.
            predicted_fail = True
            predicted_label = "NO_OBJECT"
            reason = "M1 khong phat hien duoc qua"
        else:
            detected_count += 1
            if len(objects) > 1:
                print(
                    f"[CẢNH BÁO] {os.path.basename(item['path'])}: "
                    f"M1 phát hiện {len(objects)} vùng; chọn vùng lớn nhất."
                )

            fruit_object = max(objects, key=lambda obj: cv2.countNonZero(obj.mask))
            features = extract_all_features(fruit_object, fruit)
            predicted_label, reason = classify_rule_based(features, thresholds)
            predicted_fail = predicted_label == GRADE_3

        y_pred_fail.append(predicted_fail)
        print(
            f"{os.path.basename(item['path']):<42} "
            f"GT={item['label']:<7} PRED={predicted_label:<9} "
            f"{reason}"
        )

    metrics = binary_metrics(y_true_fail, y_pred_fail)
    print_metrics(metrics, f"Ảnh tĩnh thật - {fruit} - calib")
    print(f"Số ảnh M1 phát hiện được quả: {detected_count}/{len(items)}")

    return metrics


def test_end_to_end(fruit="apple", n_per_label=5):
    """
    Tạo video băng chuyền từ ảnh thật của tập test, sau đó chạy M1 -> M2 -> M3.

    Video, ground truth CSV, kết quả phân loại và confusion matrix được lưu
    trong outputs/videos/ và outputs/figures/.
    """
    items = _get_real_items(fruit, "test", n_per_label)

    video_dir = os.path.join(config.OUT_DIR, "videos")
    figure_dir = os.path.join(config.OUT_DIR, "figures")
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(figure_dir, exist_ok=True)

    video_input = os.path.join(video_dir, f"{fruit}_real_test_input.mp4")
    ground_truth_csv = os.path.join(video_dir, f"{fruit}_real_test_gt.csv")
    video_output = os.path.join(video_dir, f"{fruit}_real_test_result.mp4")
    results_csv = os.path.join(video_dir, f"{fruit}_real_test_results.csv")
    confusion_path = os.path.join(figure_dir, f"confusion_{fruit}_real_test.png")

    print(
        f"\n=== TẠO VIDEO BĂNG CHUYỀN TỪ ẢNH THẬT: "
        f"{fruit}, test, {len(items)} ảnh ==="
    )

    make_conveyor_video(
        items,
        video_input,
        gt_path=ground_truth_csv,
        seed=0,
    )

    if not os.path.isfile(video_input) or os.path.getsize(video_input) == 0:
        raise RuntimeError("Không tạo được video băng chuyền từ ảnh thật.")

    result = run_pipeline(
        video_input,
        video_output,
        fruit=fruit,
        results_csv=results_csv,
        verbose=True,
    )

    if not os.path.isfile(video_output) or os.path.getsize(video_output) < 1000:
        raise RuntimeError("Pipeline không tạo được video kết quả hợp lệ.")

    metrics = evaluate_video(
        results_csv,
        ground_truth_csv,
        fig_path=confusion_path,
        title=f"{fruit} - real images conveyor test",
    )

    print("\n=== KIỂM TRA TÍNH TOÀN VẸN VIDEO ===")
    print(f"Ảnh đầu vào             : {len(items)}")
    print(f"Quả được pipeline ghi nhận: {len(result['results'])}")
    print(f"Quả ghép được với GT     : {metrics['n_matched']}/{metrics['n_gt']}")
    print(f"Track không có lần đo    : {len(result['no_vote'])}")
    print(f"Video đầu vào            : {video_input}")
    print(f"Video kết quả            : {video_output}")
    print(f"Ground truth             : {ground_truth_csv}")
    print(f"Kết quả CSV              : {results_csv}")
    print(f"Confusion matrix         : {confusion_path}")

    if metrics["n_matched"] < metrics["n_gt"]:
        print(
            "[CẢNH BÁO] Có quả chưa ghép được với ground truth. "
            "Cần kiểm tra M1, tracker, vùng quyết định và tốc độ băng chuyền."
        )

    # Không assert Accuracy >= 90% ở đây: độ chính xác là kết quả đánh giá
    # thuật toán trên dữ liệu thực, không phải điều kiện để video test chạy thành công.
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Kiểm thử M3 trên ảnh thật và video băng chuyền từ ảnh thật."
    )
    parser.add_argument(
        "--fruit", default="apple", choices=sorted(config.FRUIT_CFG),
        help="Loại trái cây cần kiểm thử.",
    )
    parser.add_argument(
        "--n-per-label", type=int, default=5,
        help="Số ảnh healthy và số ảnh rotten trong mỗi bài test.",
    )
    parser.add_argument(
        "--skip-video", action="store_true",
        help="Chỉ kiểm tra luật phân loại và ảnh tĩnh, không tạo/chạy video.",
    )
    args = parser.parse_args()

    if args.n_per_label <= 0:
        parser.error("--n-per-label phải lớn hơn 0.")

    test_classifier()
    test_static_image_pipeline(args.fruit, n_per_label=min(args.n_per_label, 3))
    print("\n[OK] Kiểm thử ảnh tĩnh thật hoàn tất.")

    if not args.skip_video:
        test_end_to_end(args.fruit, n_per_label=args.n_per_label)

    print("\n>>> CÁC BÀI KIỂM THỬ M3 ĐÃ CHẠY XONG.")


if __name__ == "__main__":
    main()
