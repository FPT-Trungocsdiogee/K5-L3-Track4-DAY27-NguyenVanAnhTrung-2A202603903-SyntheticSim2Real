"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


# Thống kê từng kênh đặc trưng (sửa B3)
def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    # Thống kê riêng cho từng cột
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)

    # Chặn dưới để kênh hằng số không chia cho 0
    std = np.maximum(X.std(axis=0), 1e-6)
    return mean, std


# Làm sạch lỗi render của mô phỏng
def sanitize_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loại bỏ các khung mô phỏng bị lỗi render (chứa NaN, Inf hoặc giá trị gai nhiễu |x| > max_abs).

    Nếu không làm sạch trước, một khung chứa NaN/Inf hoặc gai ±48 sẽ phá hỏng toàn bộ thống kê
    `channel_mean_std` và làm hỏng quá trình huấn luyện.

    Trả về `(clean_embs, clean_labels, stats)` với `stats` gồm:
        `total`, `dropped_nonfinite`, `dropped_outlier`, `kept` (mẫu nonfinite ưu tiên đếm trước outlier).
    """
    # Khung có NaN hoặc Inf (đếm trước)
    X = np.asarray(sim_embs, dtype=float)
    y = np.asarray(sim_labels)
    nonfinite = ~np.all(np.isfinite(X), axis=1)

    # Khung có gai vượt max_abs, chỉ xét các giá trị hữu hạn
    finite_abs = np.where(np.isfinite(X), np.abs(X), 0.0)
    outlier = ~nonfinite & np.any(finite_abs > max_abs, axis=1)

    # Giữ các khung còn lại
    keep = ~(nonfinite | outlier)
    stats = {
        "total": int(len(X)),
        "dropped_nonfinite": int(nonfinite.sum()),
        "dropped_outlier": int(outlier.sum()),
        "kept": int(keep.sum()),
    }
    return X[keep], y[keep], stats


# Ước lượng khoảng cách Sim-to-Real
def estimate_real_gap(
    sim_embs: np.ndarray,
    real_unlabeled_embs: np.ndarray,
    zero_tol: float = 1e-6,
) -> dict:
    """Ước lượng thống kê khoảng cách Sim-to-Real từ tập đặc trưng đêm mưa thật chưa gán nhãn.

    Cần tính:
        1. `dropout_p` : tỷ lệ phần tử trong `real_unlabeled_embs` bị rớt tín hiệu (`|x| <= zero_tol`).
        2. `sim_mean`, `sim_std` : trung bình và độ lệch chuẩn từng kênh của `sim_embs` (dùng `channel_mean_std`).
        3. `real_active_mean`, `real_active_std` : trên từng kênh j = 0..D-1, lấy các phần tử chưa bị rớt
           (`|real_unlabeled_embs[:, j]| > zero_tol`) để tính mean và std (chặn dưới std >= 1e-6; nếu cả kênh đều rớt
           thì lấy 0.0 và 1.0). Lý do: khi áp dropout sau bước căn chỉnh, phân phối đầu ra sẽ khớp đúng log thật!
        4. `mean_l2_gap` : chuẩn L2 `||real_active_mean - sim_mean||_2`.

    Trả về dict chứa các khoá trên.
    """
    # Tỷ lệ rớt tín hiệu trên log thật
    R = np.asarray(real_unlabeled_embs, dtype=float)
    dropout_p = float(np.mean(np.abs(R) <= zero_tol))

    # Thống kê mô phỏng theo từng kênh
    sim_mean, sim_std = channel_mean_std(sim_embs)

    # Trung bình và độ lệch chuẩn của log thật, chỉ tính trên phần tử chưa bị rớt
    active = np.abs(R) > zero_tol
    active_count = active.sum(axis=0)
    has_active = active_count > 0
    safe_count = np.maximum(active_count, 1)
    real_active_mean = np.where(has_active, np.where(active, R, 0.0).sum(axis=0) / safe_count, 0.0)
    centered_sq = np.where(active, (R - real_active_mean) ** 2, 0.0)
    real_active_var = centered_sq.sum(axis=0) / safe_count
    real_active_std = np.where(has_active, np.maximum(np.sqrt(real_active_var), 1e-6), 1.0)

    # Khoảng cách giữa hai vector trung bình
    mean_l2_gap = float(np.linalg.norm(real_active_mean - sim_mean))

    return {
        "dropout_p": dropout_p,
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "real_active_mean": real_active_mean,
        "real_active_std": real_active_std,
        "mean_l2_gap": mean_l2_gap,
    }


# Targeted Domain Randomization
def apply_targeted_dr(
    sim_embs: np.ndarray,
    gap_stats: dict,
    seed: int = 0,
    jitter_range: float = 0.15,
) -> np.ndarray:
    """Biến đổi đặc trưng mô phỏng sang miền thật kèm Domain Randomization có mục tiêu (Targeted DR).

    Các bước với `rng = np.random.default_rng(seed)` trên `S = np.asarray(sim_embs, dtype=float)`:
        1. Chuẩn hoá theo kênh: `Z = (S - sim_mean) / sim_std`.
        2. Lấy hệ số co giãn ngẫu nhiên `scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)`
           và độ dịch ngẫu nhiên `shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std`.
        3. Đưa sang miền thật: `X = Z * (real_active_std * scale) + real_active_mean + shift`.
        4. Giả lập rớt tín hiệu cảm biến: lấy `drop_mask = rng.random(S.shape) < dropout_p`, gán `X[drop_mask] = 0.0`.
        5. Trả về `X` (kiểu float).
    """
    # Bộ sinh số ngẫu nhiên tất định và dữ liệu mô phỏng
    rng = np.random.default_rng(seed)
    S = np.asarray(sim_embs, dtype=float)

    # Chuẩn hoá theo kênh của mô phỏng
    Z = (S - gap_stats["sim_mean"]) / gap_stats["sim_std"]

    # Co giãn và dịch chuyển ngẫu nhiên
    scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)
    shift = rng.normal(0.0, jitter_range, size=S.shape) * gap_stats["real_active_std"]

    # Đưa sang miền thật
    X = Z * (gap_stats["real_active_std"] * scale) + gap_stats["real_active_mean"] + shift

    # Giả lập rớt tín hiệu cảm biến
    drop_mask = rng.random(S.shape) < gap_stats["dropout_p"]
    X[drop_mask] = 0.0
    return X
