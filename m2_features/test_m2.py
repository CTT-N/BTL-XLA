"""
TEST MODULE 2 - KIỂM THỬ TRÍCH XUẤT ĐẶC TRƯNG TRÊN ẢNH TRÁI CÂY THẬT.

Chạy từ thư mục gốc dự án:
    python -m m2_features.test_m2
    python -m m2_features.test_m2 --fruit apple --split calib --n 10
    python -m m2_features.test_m2 --fruit orange --split test --label rotten
    python -m m2_features.test_m2 --image data/calib/apple/healthy/example.png --fruit apple

Luồng kiểm thử:
    Ảnh thật -> M1 detect_fruits() -> FruitObject -> M2 extract_all_features()

Không sử dụng make_mock_fruit() hoặc mask tạm Otsu-S.
"""

import argparse
import csv
import os

import cv2
import numpy as np

import config
from common.utils import imread, imwrite, montage
from m1_segmentation.pipeline_m1 import detect_fruits
from .pipeline_md2 import extract_all_features


def load_manifest_items(fruit="apple", split="calib", label=None, limit=None):
    """Đọc ảnh thật từ manifest, trả về các dòng có path tuyệt đối."""
    manifest_path = os.path.join(config.DATA_DIR, "manifest.csv")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            f"Không tìm thấy manifest: {manifest_path}. "
            "Hãy chạy m1_segmentation.curate_dataset trước."
        )

    with open(manifest_path, "r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    selected = [
        row for row in rows
        if row.get("fruit", "").lower() == fruit.lower()
        and row.get("split", "").lower() == split.lower()
        and (label is None or row.get("label", "").lower() == label.lower())
    ]

    if limit is not None:
        selected = selected[:max(0, int(limit))]

    for row in selected:
        row["path"] = os.path.abspath(os.path.join(config.DATA_DIR, row["path"]))

    if not selected:
        raise ValueError(
            f"Manifest không có ảnh phù hợp: fruit={fruit}, split={split}, label={label}."
        )

    return selected


def _overlay_object(obj, features):
    """Vẽ vùng khuyết tật và đường biên quả trên crop do M1 tạo."""
    visualization = obj.crop_bgr.copy()
    defect_mask = features["defect_mask"]

    tint = np.zeros_like(visualization)
    tint[:] = (255, 255, 0)  # Cyan theo thứ tự kênh BGR.
    selected = defect_mask > 0

    if np.any(selected):
        visualization[selected] = (
            0.55 * visualization[selected] + 0.45 * tint[selected]
        ).astype(np.uint8)

    defect_contours, _ = cv2.findContours(
        defect_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if defect_contours:
        cv2.drawContours(visualization, defect_contours, -1, (0, 255, 255), 2)

    cv2.drawContours(visualization, [obj.contour], -1, (0, 255, 0), 2)
    return visualization


def _print_features(name, features):
    print(
        f"{name:<38} "
        f"defect={features['defect_ratio']:6.2f}%  "
        f"spots={features['n_spots']:<3d} "
        f"circ={features['circularity']:.3f}  "
        f"ripe={features['ripe_ratio']:.3f}  "
        f"d_e={features['d_e_px']:.1f}px  "
        f"AR={features['aspect_ratio']:.2f}  "
        f"H={features['mean_h']:.1f} "
        f"S={features['mean_s']:.1f} "
        f"V={features['mean_v']:.1f}"
    )


def analyze_image(path, fruit, label="unknown"):
    """Phân đoạn ảnh bằng M1, chọn quả lớn nhất và trích đặc trưng M2."""
    image = imread(path)
    objects, full_mask = detect_fruits(image)

    if not objects:
        print(f"[M1 KHÔNG PHÁT HIỆN QUẢ] {path}")
        return None

    if len(objects) > 1:
        print(
            f"[CẢNH BÁO] {os.path.basename(path)}: M1 phát hiện "
            f"{len(objects)} vùng; M2 phân tích vùng lớn nhất."
        )

    obj = max(objects, key=lambda item: cv2.countNonZero(item.mask))
    features = extract_all_features(obj, fruit)

    _print_features(os.path.basename(path), features)

    overlay = _overlay_object(obj, features)
    visualization = montage(
        [obj.crop_bgr, obj.mask, overlay],
        ["Crop tu M1", "Mask cua qua", "Vung khuyet tat"],
        height=260,
    )

    return {
        "path": path,
        "label": label,
        "object": obj,
        "features": features,
        "visualization_image": visualization,
    }



def save_contact_sheet(results, output_path, columns=2, tile_width=900):
    """Ghép ảnh minh họa của nhiều ảnh đầu vào thành một ảnh tổng hợp dạng lưới."""
    if not results:
        raise ValueError("Không có kết quả để tạo ảnh tổng hợp.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    rows = []
    tile_height = 320
    gap = 14
    header_height = 34

    for start in range(0, len(results), columns):
        batch = results[start:start + columns]
        row_tiles = []
        for result in batch:
            source = result["visualization_image"]
            h, w = source.shape[:2]
            scale = min((tile_width - 20) / w, (tile_height - header_height - 12) / h)
            resized = cv2.resize(
                source, (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            tile = np.full((tile_height, tile_width, 3), 245, dtype=np.uint8)
            x = (tile_width - resized.shape[1]) // 2
            y = header_height + (tile_height - header_height - resized.shape[0]) // 2
            tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized

            filename = os.path.basename(result["path"])
            caption = f'{filename} | {result["label"]} | defect={result["features"]["defect_ratio"]:.2f}%'
            cv2.putText(tile, caption[:105], (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (30, 30, 30), 1, cv2.LINE_AA)
            row_tiles.append(tile)

        while len(row_tiles) < columns:
            row_tiles.append(np.full((tile_height, tile_width, 3), 245, dtype=np.uint8))
        rows.append(cv2.hconcat([
            tile if i == 0 else cv2.copyMakeBorder(
                tile, 0, 0, gap, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            for i, tile in enumerate(row_tiles)
        ]))

    sheet = cv2.vconcat([
        row if i == 0 else cv2.copyMakeBorder(
            row, gap, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        for i, row in enumerate(rows)
    ])
    imwrite(output_path, sheet)
    return output_path


def run_manifest(fruit="apple", split="calib", label=None, n=10):
    """Kiểm thử M2 trên ảnh thật trong manifest, dùng mask từ pipeline M1."""
    items = load_manifest_items(fruit, split, label, n)
    results = []
    missing = 0
    not_detected = 0

    print(
        f"Kiểm thử M2: fruit={fruit}, split={split}, "
        f"label={label or 'all'}, images={len(items)}"
    )

    for item in items:
        path = item["path"]
        if not os.path.isfile(path):
            missing += 1
            print(f"[THIẾU ẢNH] {path}")
            continue

        try:
            result = analyze_image(path, fruit, item.get("label", "unknown"))
            if result is None:
                not_detected += 1
            else:
                results.append(result)
        except Exception as error:
            print(f"[LỖI] {path}: {error}")

    print("\n=== TỔNG KẾT KIỂM THỬ M2 ===")
    print(f"Ảnh trích xuất được đặc trưng : {len(results)}")
    print(f"Ảnh M1 không phát hiện quả    : {not_detected}")
    print(f"Ảnh không tồn tại             : {missing}")

    if not results:
        raise RuntimeError(
            "Không trích xuất được đặc trưng từ ảnh nào. "
            "Kiểm tra dữ liệu ảnh và kết quả phân đoạn M1."
        )

    output_path = os.path.join(
        config.OUT_DIR, "figures",
        f"m2_summary_{fruit}_{split}_{label or 'all'}.png",
    )
    save_contact_sheet(results, output_path)
    print(f"Ảnh tổng hợp M2              : {output_path}")

    return results


def run_image(path, fruit):
    """Chạy kiểm thử M2 trên một ảnh thật được chỉ định trực tiếp."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Không tìm thấy ảnh: {path}")

    result = analyze_image(os.path.abspath(path), fruit)
    if result is None:
        raise RuntimeError("M1 không phát hiện được quả trong ảnh.")

    output_path = os.path.join(
        config.OUT_DIR, "figures",
        f"m2_summary_{fruit}_{os.path.splitext(os.path.basename(path))[0]}.png",
    )
    save_contact_sheet([result], output_path)
    print(f"Ảnh tổng hợp M2: {output_path}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Kiểm thử trích xuất đặc trưng M2 trên ảnh trái cây thật."
    )
    parser.add_argument("--image", default=None, help="Đường dẫn một ảnh thật.")
    parser.add_argument(
        "--fruit", default="apple", choices=sorted(config.FRUIT_CFG),
        help="Loại trái cây.",
    )
    parser.add_argument(
        "--split", default="calib", choices=("calib", "test"),
        help="Tập dữ liệu trong manifest. Mặc định calib.",
    )
    parser.add_argument(
        "--label", default=None, choices=("healthy", "rotten"),
        help="Lọc theo nhãn; bỏ trống để lấy cả hai nhãn.",
    )
    parser.add_argument("--n", type=int, default=10, help="Số ảnh tối đa.")
    args = parser.parse_args()

    if args.n <= 0:
        parser.error("--n phải lớn hơn 0.")

    if args.image:
        run_image(args.image, args.fruit)
    else:
        run_manifest(args.fruit, args.split, args.label, args.n)


if __name__ == "__main__":
    main()
