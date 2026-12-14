"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


# Diện tích hộp (sửa B2)
def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    # Chiều rộng và chiều cao, kẹp về 0 cho hộp không hợp lệ
    boxes = np.asarray(boxes, dtype=float)
    width = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None)
    height = np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)

    # Diện tích = rộng × cao
    return width * height


# IoU từng cặp hộp
def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.

    Ví dụ:
        box_a = [[0, 0, 10, 10]], box_b = [[5, 0, 15, 10]]
        -> diện tích giao = 50, diện tích hợp = 100 + 100 - 50 = 150 -> IoU = 1/3 ≈ 0.333333.
    """
    # Diện tích từng hộp
    boxes_a = np.asarray(boxes_a, dtype=float)
    boxes_b = np.asarray(boxes_b, dtype=float)

    area_a = box_area(boxes_a)
    area_b = box_area(boxes_b)

    # Hình giao: góc trái trên lấy max, góc phải dưới lấy min
    intersection_boxes = np.stack(
        [
            np.maximum(boxes_a[:, 0], boxes_b[:, 0]),
            np.maximum(boxes_a[:, 1], boxes_b[:, 1]),
            np.minimum(boxes_a[:, 2], boxes_b[:, 2]),
            np.minimum(boxes_a[:, 3], boxes_b[:, 3]),
        ],
        axis=1,
    )

    # Diện tích giao và hợp
    intersection = box_area(intersection_boxes)
    union = area_a + area_b - intersection

    # IoU, bằng 0 khi một hộp rỗng hoặc hợp rỗng
    valid = (area_a > 0) & (area_b > 0) & (union > 0)
    return np.where(valid, intersection / np.where(valid, union, 1.0), 0.0)


# Cổng lọc nhãn theo thứ tự ưu tiên
def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    # Đọc dữ liệu đầu vào
    verifier_scores = np.asarray(gen_pack["verifier_scores"], dtype=float)
    verifier_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
    prompt_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float)
    ghost_count = np.asarray(gen_pack["ghost_count"])

    # Ba điều kiện loại, đánh giá theo thứ tự ưu tiên
    missing = (verifier_scores < min_score) | (box_area(verifier_boxes) <= 0)
    low_iou = ~missing & (box_iou(prompt_boxes, verifier_boxes) < min_iou)
    ghost = ~missing & ~low_iou & (ghost_count > max_ghosts)

    # Mẫu giữ lại là mẫu không thuộc điều kiện loại nào
    keep_mask = ~(missing | low_iou | ghost)

    # Báo cáo
    total = int(len(keep_mask))
    kept = int(keep_mask.sum())
    report = {
        "total": total,
        "kept": kept,
        "retention_rate": kept / total if total > 0 else 0.0,
        "dropped_missing": int(missing.sum()),
        "dropped_low_iou": int(low_iou.sum()),
        "dropped_ghost": int(ghost.sum()),
    }
    return keep_mask, report


# Đo chất lượng cổng lọc trên tập kiểm tay
def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75).

    Tham số:
        keep_mask      : mảng bool (N,) toàn bộ gen_pool từ filter_label_trust.
        audit_mask     : mảng bool (N,) đánh dấu M mẫu đã được người kiểm tay.
        audit_is_clean : mảng {0, 1} dài M (1 = mẫu thật sự sạch, 0 = mẫu lỗi nhãn).

    Trả về dict:
        - "kept_in_audit"          : số mẫu được giữ trong tập kiểm tay.
        - "clean_precision_kept"   : tỷ lệ mẫu sạch trong nhóm được giữ (0.0 nếu kept_in_audit == 0).
        - "dirty_rejection_recall" : tỷ lệ mẫu bẩn (audit_is_clean == 0) đã bị loại thành công (1.0 nếu không có mẫu bẩn).
        - "residual_noise_rate"    : 1.0 - clean_precision_kept (0.0 nếu kept_in_audit == 0).
    """
    # Chỉ xét mẫu thuộc tập kiểm tay
    audited_keep = np.asarray(keep_mask, dtype=bool)[np.asarray(audit_mask, dtype=bool)]
    is_clean = np.asarray(audit_is_clean).astype(bool)

    # Precision trên các mẫu được giữ
    kept_in_audit = int(audited_keep.sum())
    kept_clean = int(np.sum(audited_keep & is_clean))
    clean_precision_kept = kept_clean / kept_in_audit if kept_in_audit > 0 else 0.0

    # Recall loại bỏ trên các mẫu bẩn
    dirty = ~is_clean
    dirty_total = int(dirty.sum())
    dirty_rejected = int(np.sum(dirty & ~audited_keep))
    dirty_rejection_recall = dirty_rejected / dirty_total if dirty_total > 0 else 1.0

    # Kết quả
    return {
        "kept_in_audit": kept_in_audit,
        "clean_precision_kept": clean_precision_kept,
        "dirty_rejection_recall": dirty_rejection_recall,
        "residual_noise_rate": 1.0 - clean_precision_kept if kept_in_audit > 0 else 0.0,
    }
