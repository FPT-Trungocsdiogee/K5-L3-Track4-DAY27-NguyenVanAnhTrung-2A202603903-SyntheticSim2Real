"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math

import numpy as np


# Ma trận độ tương đồng cosine
def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    # Chuẩn hoá từng vector, vector không chia cho 1e-12 thay vì 0
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    A_unit = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B_unit = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)

    # Tích vô hướng giữa các vector đã chuẩn hoá
    return A_unit @ B_unit.T


# Chống rò rỉ sang tập kiểm định và khử trùng lặp nội bộ
def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    # Các ứng viên ban đầu
    embs = np.asarray(embs, dtype=float)
    val_embs = np.asarray(val_embs, dtype=float)
    candidate_idx = np.where(np.asarray(candidate_mask, dtype=bool))[0]

    # Chống rò rỉ: loại ứng viên quá giống mẫu kiểm định
    if len(val_embs) > 0 and len(candidate_idx) > 0:
        max_val_sim = cosine_sim_matrix(embs[candidate_idx], val_embs).max(axis=1)
        leaked = max_val_sim >= leak_thresh
    else:
        leaked = np.zeros(len(candidate_idx), dtype=bool)
    dropped_val_leak = int(leaked.sum())
    remaining = candidate_idx[~leaked]

    # Khử trùng lặp tham lam theo chỉ số tăng dần, so với các mẫu đã giữ
    kept: list[int] = []
    dropped_duplicate = 0
    for i in remaining:
        if kept and np.any(cosine_sim_matrix(embs[[i]], embs[kept])[0] >= dup_thresh):
            dropped_duplicate += 1
            continue
        kept.append(int(i))

    # Mặt nạ kết quả và thống kê
    final_keep_mask = np.zeros(len(embs), dtype=bool)
    final_keep_mask[kept] = True
    stats = {
        "candidates_in": int(len(candidate_idx)),
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": len(kept),
    }
    return final_keep_mask, stats


# Cỡ mẫu hiệu dụng Kish
def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    # Tổng trọng số và tổng bình phương
    w = np.asarray(weights, dtype=float).ravel()
    total = float(w.sum()) if w.size else 0.0
    if total <= 0.0:
        return 0.0

    # ESS = (tổng)^2 / tổng bình phương
    return total * total / float(np.sum(w * w))


# Chọn mẫu theo ngân sách với cân bằng lớp
def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    # Ứng viên sau lọc
    labels = np.asarray(labels).ravel()
    probs = np.asarray(v1_probs, dtype=float).ravel()
    candidates = np.where(np.asarray(keep_mask, dtype=bool))[0]
    selected_mask = np.zeros(len(labels), dtype=bool)

    if len(candidates) <= budget_k:
        selected_mask[candidates] = True
        return selected_mask

    # Xếp hạng theo độ bất định giảm dần, hoà thì chỉ số nhỏ hơn đứng trước
    uncertainty = 1.0 - np.abs(2.0 * probs - 1.0)
    ranked = sorted(candidates.tolist(), key=lambda i: (-uncertainty[i], i))

    # Định mức tối thiểu cho từng lớp
    quota = int(math.floor(budget_k * min_class_ratio))
    pos = [i for i in ranked if labels[i] == 1]
    neg = [i for i in ranked if labels[i] == 0]
    chosen = (pos[:quota] + neg[:quota])[:budget_k]

    # Phần ngân sách còn dư lấy theo độ bất định
    chosen_set = set(chosen)
    rest = [i for i in ranked if i not in chosen_set]
    chosen += rest[: budget_k - len(chosen)]

    selected_mask[chosen] = True
    return selected_mask
