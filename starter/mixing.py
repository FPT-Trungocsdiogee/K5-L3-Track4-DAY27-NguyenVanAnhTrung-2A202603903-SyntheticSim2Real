"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np

from lib.model import train_detector_head
from starter import audit, curation, label_trust, sim_adapt


# Sai số hiệu chuẩn kỳ vọng (sửa B4)
def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    # Đầu vào và trường hợp rỗng
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0

    # Cộng dồn lỗi của từng khoảng, có trọng số theo số mẫu
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


# Trộn dữ liệu với tổng trọng số cố định
def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    # Kiểm tra khoảng alpha
    if not 0.0 <= alpha <= 0.95:
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha}")

    # Trường hợp không trộn: giữ nguyên tập thật
    real_X = np.asarray(real_X)
    real_y = np.asarray(real_y)
    budget = len(real_y)
    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(budget, dtype=float)

    # Phân bổ trọng số: thật (1 - alpha) * B, tổng hợp alpha * B, chia đều trong mỗi nguồn
    synth_X = np.asarray(synth_X)
    synth_y = np.asarray(synth_y)
    real_w = np.full(len(real_y), (1.0 - alpha) * budget / len(real_y))
    synth_w = np.full(len(synth_y), alpha * budget / len(synth_y))

    # Ghép hai nguồn
    X = np.vstack([real_X, synth_X])
    y = np.concatenate([real_y, synth_y])
    w = np.concatenate([real_w, synth_w])
    return X, y, w


# Chọn tỷ lệ trộn alpha dưới ràng buộc bảo vệ ban ngày
def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    # Dòng gốc và ngưỡng bảo vệ
    def guard(row: dict) -> float:
        return row["day_clear_f1"] if "day_clear_f1" in row else row["day_clear_recall"]

    rows = sorted(sweep_rows, key=lambda r: r["alpha"])
    base = rows[0]
    min_guard = guard(base) - max_day_drop
    min_recall = base["day_clear_recall"] - max_day_drop

    # Phân loại dòng hợp lệ và bị loại
    eligible, rejected = [], []
    for row in rows:
        ok = guard(row) + 1e-12 >= min_guard and row["day_clear_recall"] + 1e-12 >= min_recall
        (eligible if ok else rejected).append(row)

    # Chọn night_rain_recall lớn nhất, hoà thì alpha nhỏ hơn
    best = eligible[0]
    for row in eligible[1:]:
        if row["night_rain_recall"] > best["night_rain_recall"] + 1e-9:
            best = row

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": float(guard(base)),
        "min_allowed_day_clear_f1": float(min_guard),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(guard(best)),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


# Đếm TP, FP, FN, TN
def _binary_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


# Hiệu chuẩn ngưỡng quyết định
def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    # Dữ liệu, lưới ngưỡng và mặt nạ lát cắt
    y = np.asarray(y_true).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).ravel()
    day = sl == 0
    night = sl == 3
    grid = np.linspace(0.15, 0.85, 15)

    # Đo F1, recall đêm mưa và FPR ban ngày tại từng ngưỡng
    candidates = []
    for th in grid:
        pred = (p >= th).astype(int)
        _, fp_d, _, tn_d = _binary_counts(y[day], pred[day])
        tp_n, fp_n, fn_n, _ = _binary_counts(y[night], pred[night])
        fpr = fp_d / (fp_d + tn_d) if (fp_d + tn_d) > 0 else 0.0
        f1 = 2 * tp_n / (2 * tp_n + fp_n + fn_n) if (2 * tp_n + fp_n + fn_n) > 0 else 0.0
        recall = tp_n / (tp_n + fn_n) if (tp_n + fn_n) > 0 else 0.0
        candidates.append((float(th), f1, recall, fpr))

    # Nhóm ngưỡng cần xét: đạt ràng buộc FPR, hoặc nếu không có thì nhóm FPR nhỏ nhất
    feasible = [c for c in candidates if c[3] <= max_day_fpr + 1e-12]
    if feasible:
        pool = feasible
    else:
        min_fpr = min(c[3] for c in candidates)
        pool = [c for c in candidates if c[3] <= min_fpr + 1e-12]

    # Chọn F1 đêm mưa cao nhất, hoà thì ngưỡng gần 0.50 hơn
    best = pool[0]
    for c in pool[1:]:
        if c[1] > best[1] + 1e-9 or (abs(c[1] - best[1]) <= 1e-9 and abs(c[0] - 0.5) < abs(best[0] - 0.5)):
            best = c

    return {
        "threshold": best[0],
        "night_rain_f1": best[1],
        "night_rain_recall": best[2],
        "day_clear_fpr": best[3],
    }


# Thử thách mở: công thức huấn luyện det-v2
def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    # Làm sạch dữ liệu AI sinh: lọc nhãn, khử rò rỉ và trùng lặp
    keep_label, _ = label_trust.filter_label_trust(gen_pack)
    keep_gen, _ = curation.dedup_and_decontaminate(gen_pack["emb"], keep_label, real_val_X)
    gen_X = np.asarray(gen_pack["emb"], dtype=float)[keep_gen]
    gen_y = np.asarray(gen_pack["label"])[keep_gen]

    # Làm sạch mô phỏng và áp dụng Targeted DR theo log thật
    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    gap = sim_adapt.estimate_real_gap(sim_X, real_unlabeled_nr)
    sim_dr = sim_adapt.apply_targeted_dr(sim_X, gap, seed=0)

    # Tập tổng hợp sau khi làm sạch
    synth_X = np.vstack([gen_X, sim_dr])
    synth_y = np.concatenate([gen_y, sim_y])

    # Chọn alpha: trộn theo từng mốc, đo trên tập kiểm định thật
    rows = []
    for alpha in (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75):
        Xm, ym, wm = make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(real_val_y, head.predict_proba(real_val_X), real_val_slices)
        rows.append({
            "alpha": alpha,
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
        })
    alpha_star = select_mix_ratio(rows, max_day_drop=0.02)["selected_alpha"]

    # Huấn luyện mô hình cuối với alpha đã chọn, rồi hiệu chuẩn ngưỡng
    Xm, ym, wm = make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, alpha_star)
    head = train_detector_head(Xm, ym, wm)
    cal = calibrate_decision_threshold(real_val_y, head.predict_proba(real_val_X), real_val_slices, max_day_fpr=0.05)

    return {"w": np.asarray(head.w, dtype=float), "b": float(head.b), "threshold": cal["threshold"]}
