"""
TEST MODULE 1 - KIỂM THỬ PHÂN ĐOẠN TRÊN ẢNH TRÁI CÂY THẬT.

Chạy từ thư mục gốc dự án:
    python -m m1_segmentation.test_m1
    python -m m1_segmentation.test_m1 --fruit apple --split calib --n 12
    python -m m1_segmentation.test_m1 --fruit orange --split test --label rotten
    python -m m1_segmentation.test_m1 --folder data/calib/apple/healthy --n 12

Nguồn ảnh mặc định: data/manifest.csv.
Ảnh kết quả được lưu trong outputs/figures/.

Lưu ý:
- File này không tạo ảnh giả lập.
- Dataset hiện chỉ có nhãn chất lượng (healthy/rotten), chưa có ground-truth mask.
  Vì vậy bài test báo số vật thể, diện tích mask và ảnh biên để kiểm tra;
  không báo IoU như bài test dùng mask chuẩn.
"""

import argparse
import csv
import os

import cv2
import numpy as np

import config
from common.utils import imread, imwrite, montage
from .pipeline_m1 import detect_fruits
from .objects import extract_boundary


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def load_manifest_items(fruit="apple", split="calib", label=None, limit=None):
    """Đọc danh sách ảnh thật từ manifest và chuyển path thành đường dẫn tuyệt đối."""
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


def analyze_image(path, fruit, label, method):
    """Chạy M1 trên một ảnh thật và trả ảnh minh họa trong bộ nhớ."""
    image = imread(path)
    segmentation_config = dict(config.SEGMENT)
    segmentation_config["method"] = method

    objects, full_mask = detect_fruits(image, seg_cfg=segmentation_config)
    mask_ratio = float(cv2.countNonZero(full_mask)) / float(full_mask.size)

    boundary = extract_boundary(full_mask)
    overlay = image.copy()
    overlay[boundary > 0] = (0, 255, 0)

    title = f"{os.path.basename(path)} | {fruit}/{label} | objects={len(objects)}"
    visualization = montage(
        [image, full_mask, overlay],
        ["Anh goc", "Mask M1", "Bien phan doan"],
        height=240,
    )

    warning = len(objects) != 1 or not (0.08 < mask_ratio < 0.90)

    print(
        f"{os.path.basename(path):<42} "
        f"label={label:<7} objects={len(objects):<2} "
        f"mask_area={mask_ratio:6.1%}"
        f"{'  <-- KIEM TRA' if warning else ''}"
    )

    if len(objects) > 1:
        areas = [int(cv2.countNonZero(obj.mask)) for obj in objects]
        print(f"    Diện tích từng vùng: {areas}")

    return {
        "path": path,
        "fruit": fruit,
        "label": label,
        "n_objects": len(objects),
        "mask_ratio": mask_ratio,
        "warning": warning,
        "visualization_image": visualization,
    }



def save_contact_sheet(results, output_path, columns=2, tile_width=900):
    """Ghép ảnh minh họa của nhiều ảnh đầu vào thành một ảnh tổng hợp dạng lưới."""
    if not results:
        raise ValueError("Không có kết quả để tạo ảnh tổng hợp.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    rows = []
    tile_height = 300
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
            caption = f'{filename} | {result["fruit"]}/{result["label"]} | objects={result["n_objects"]}'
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


def run_items(items, fruit, method, summary_tag="results"):
    """Chạy M1 trên danh sách ảnh, bỏ qua ảnh bị thiếu/hỏng và tổng hợp kết quả."""
    results = []
    missing = []

    for item in items:
        path = item["path"]
        if not os.path.isfile(path):
            missing.append(path)
            print(f"[THIẾU ẢNH] {path}")
            continue

        try:
            results.append(
                analyze_image(
                    path=path,
                    fruit=fruit,
                    label=item.get("label", "unknown"),
                    method=method,
                )
            )
        except Exception as error:
            print(f"[LỖI] {path}: {error}")

    if missing:
        print(f"\n[CẢNH BÁO] Manifest có {len(missing)} đường dẫn ảnh không tồn tại.")

    if not results:
        raise RuntimeError(
            "Không xử lý được ảnh nào. Kiểm tra data/manifest.csv và thư mục data."
        )

    warning_count = sum(result["warning"] for result in results)
    print("\n=== TỔNG KẾT KIỂM THỬ M1 ===")
    print(f"Ảnh xử lý thành công : {len(results)}")
    print(f"Ảnh cần kiểm tra     : {warning_count}")
    print(f"Phương pháp          : {method}")

    output_path = os.path.join(
        config.OUT_DIR, "figures", f"m1_summary_{summary_tag}.png"
    )
    save_contact_sheet(results, output_path)
    print(f"Ảnh tổng hợp M1      : {output_path}")

    return results


def run_manifest(fruit="apple", split="calib", label=None, n=12, method=None):
    """Kiểm thử M1 bằng ảnh được chọn từ manifest."""
    method = method or config.SEGMENT["method"]
    items = load_manifest_items(fruit=fruit, split=split, label=label, limit=n)

    existing = [item for item in items if os.path.isfile(item["path"])]
    if not existing:
        raise FileNotFoundError(
            "Các đường dẫn trong manifest không trỏ tới ảnh tồn tại. "
            "Hãy kiểm tra data/ và chạy lại bước chuẩn hóa dataset."
        )

    print(
        f"Kiểm thử M1: fruit={fruit}, split={split}, "
        f"label={label or 'all'}, images={len(existing)}, method={method}"
    )
    summary_tag = f"{fruit}_{split}_{label or 'all'}_{method}"
    return run_items(existing, fruit, method, summary_tag)


def run_folder(folder, n=12, method=None, fruit="apple"):
    """Kiểm thử M1 trên một thư mục ảnh thật được chỉ định trực tiếp."""
    method = method or config.SEGMENT["method"]
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"Không tìm thấy thư mục ảnh: {folder}")

    files = [
        os.path.join(folder, name)
        for name in sorted(os.listdir(folder))
        if name.lower().endswith(IMAGE_EXTENSIONS)
    ][:max(0, int(n))]

    if not files:
        raise ValueError(f"Thư mục không có ảnh hợp lệ: {folder}")

    items = [
        {
            "path": os.path.abspath(path),
            "label": os.path.basename(os.path.dirname(path)),
        }
        for path in files
    ]
    summary_tag = f"folder_{os.path.basename(os.path.normpath(folder))}_{method}"
    return run_items(items, fruit, method, summary_tag)


def main():
    parser = argparse.ArgumentParser(
        description="Kiểm thử phân đoạn M1 trên ảnh trái cây thật."
    )
    parser.add_argument("--folder", default=None, help="Thư mục ảnh thật tùy chọn.")
    parser.add_argument(
        "--fruit", default="apple", choices=sorted(config.FRUIT_CFG),
        help="Loại trái cây trong manifest.",
    )
    parser.add_argument(
        "--split", default="calib", choices=("calib", "test"),
        help="Tập ảnh trong manifest. Mặc định dùng calib.",
    )
    parser.add_argument(
        "--label", default=None, choices=("healthy", "rotten"),
        help="Lọc theo nhãn; bỏ trống để lấy cả hai nhãn.",
    )
    parser.add_argument("--n", type=int, default=12, help="Số ảnh tối đa.")
    parser.add_argument(
        "--method", default=config.SEGMENT["method"],
        choices=("bg_dist", "otsu_s", "kmeans"),
        help="Phương pháp phân đoạn cần kiểm tra.",
    )
    args = parser.parse_args()

    if args.n <= 0:
        parser.error("--n phải lớn hơn 0.")

    if args.folder:
        run_folder(args.folder, args.n, args.method, args.fruit)
    else:
        run_manifest(args.fruit, args.split, args.label, args.n, args.method)


if __name__ == "__main__":
    main()
