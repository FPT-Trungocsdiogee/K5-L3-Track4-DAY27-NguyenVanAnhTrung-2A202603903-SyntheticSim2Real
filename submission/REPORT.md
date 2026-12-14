# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603903
- **Họ và tên:** Nguyễn Văn Anh Trung
- **Lớp (L3/L4):** L3 - Track 4

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Tăng cao bất thường vì hiện tượng rò rỉ dữ liệu xuất hiện |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa tăng vì những dữ liệu chưa qua kiểm chứng sẽ khiến cho hệ thống bắt nhầm nhiều hơn |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không vì 360 mẫu độc lập có thể có những thông tin mà 24 khung chưa có |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, vì nếu nhiễu quá rộng có thể khiến cho hệ thống dễ bắt nhầm cảnh hơn|
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | recall và precision |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0,961, đêm mưa `night_rain` = 0,783, `macro_recall` = 0,936.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0,727, độ thổi phồng `optimism_gap` = −0,056.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Recall tổng bị chi phối bởi ban ngày. Trong tập kiểm định đúng, `day_clear` chiếm 360/612 khung (59 %) còn `night_rain` chỉ 120 khung (20 %), nên recall tổng 0,935 gần với 0,961 của ban ngày và che khuất 0,783 của đêm mưa. Trong bản chia sai, recall ban ngày tăng lên 1,000 và recall tổng lên 0,968, tức rò rỉ thổi phồng điểm ban ngày và điểm tổng. Đêm mưa chỉ còn 44 khung trong bản chia sai, nên chênh lệch −0,056 nhỏ hơn một độ lệch chuẩn của hiệu số.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Điểm xuất phát của phễu |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | 412/228 | Precision mẫu sạch trên tập kiểm tay = 1,000 |
| Bị loại do rò rỉ tập kiểm định & trùng lặp |296/116 | Sau bước này chọn theo độ bất định còn 140 mẫu |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | ESS = 215,27 | So với số lượt danh nghĩa 852 = 25,3 % |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0,242, khoảng cách chuẩn L2 `mean_l2_gap` = 7,646.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`night_rain` / `day_clear`): `real_only` 0,783 / 0,961; `raw_sim` 0,583 / 0,528; `wide_dr` 0,733 / 0,944; `targeted_dr` 0,967 / 0,928.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0,30; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): α = 0,45, 0,65, 0,85 (F1 ban ngày 0,918, 0,884, 0,818, đều dưới ngưỡng tối thiểu 0,926).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0,55 (FPR ban ngày = 0,044), sai số hiệu chuẩn `ECE` = 0,051.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0,783, F1 ban ngày = 0,966.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0,467, F1 ban ngày = 0,766.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 0,967, F1 ban ngày = 0,933.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Chỉ số này đo recall trên ảnh sinh, cùng phân phối với dữ liệu huấn luyện sinh. Khi α tăng, mô hình học nhiều ảnh sinh hơn nên chỉ số tăng từ 0,622 (α = 0) lên 0,972 (α = 0,65). Chỉ số này thưởng cho việc khớp phân phối ảnh sinh chứ không phải dữ liệu thật. Nếu dùng nó làm thước đo phát hành, α = 0,65 sẽ thắng với recall 0,972, dù F1 ban ngày trên dữ liệu thật chỉ còn 0,884.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`optimism_gap`, `starter/audit.py`): trả về honest − leaky, đảo dấu. Nếu không sửa, độ thổi phồng của bản chia sai theo khung ra âm, nên báo cáo sẽ kết luận sai về mức độ rò rỉ.
  - `B2` (`box_area`, `starter/label_trust.py`): hộp đảo (x2 < x1, y2 < y1) cho diện tích dương, ví dụ [30, 50, 10, 20] cho 600 thay vì 0. Bước lọc thiếu vật không bắt được hộp rỗng này, nên nhãn sai có thể đi qua cổng lọc.
  - `B3` (`channel_mean_std`, `starter/sim_adapt.py`): trả về một trung bình và một độ lệch chuẩn cho toàn bộ ma trận thay vì từng kênh. Mọi kênh bị chuẩn hoá theo cùng một thống kê, nên Targeted DR sai phân phối từng chiều.
  - `B4` (`expected_calibration_error`, `starter/mixing.py`): lấy trung bình không trọng số qua các khoảng. Trong ví dụ của test, một khoảng chỉ có 1 mẫu (sai số 0,95) có trọng số bằng khoảng có 9 mẫu (sai số 0,15), cho ECE 0,55 thay vì 0,23. ECE sai làm việc chọn mô hình được hiệu chuẩn bị lệch.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  - Dự đoán 1 (lệch): recall đêm mưa không tăng mà giảm nhẹ, từ 0,783 xuống 0,727. Recall tổng tăng từ 0,935 lên 0,968. Chênh lệch nhỏ hơn một độ lệch chuẩn nên chưa đủ để kết luận.
  - Dự đoán 2 (lệch): trộn ảnh sinh chưa lọc ở α = 0,30 làm recall đêm mưa giảm còn 0,467 và F1 ban ngày còn 0,766, không tăng như dự đoán. Dữ liệu chưa kiểm chứng làm mô hình kém đi ở cả hai nhóm.
  - Dự đoán 3 (đúng): 24 khung ×15 không tương đương 360 mẫu độc lập. ESS chỉ 215, khoảng 25 % số lượt danh nghĩa 852.
  - Dự đoán 4 (đúng): Targeted DR cho recall đêm mưa 0,967, cao hơn wide DR (0,733) và raw sim (0,583). Wide DR làm giảm recall đêm mưa, còn recall ban ngày giảm nhẹ (0,944).
  - Dự đoán 5 (đúng một phần): khi α = 0,85, recall ban ngày giảm còn 0,789 và F1 còn 0,818, bị loại bởi ràng buộc bảo vệ. File kết quả không đo precision, nên phần precision chưa kiểm chứng được.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  - Lặp lại CP1 với nhiều seed hoặc bootstrap để biết chênh lệch recall đêm mưa giữa hai cách chia có ý nghĩa thống kê không. Bản chia sai chỉ có 44 khung đêm mưa.
  - Không dùng `corrupted_synth_test_recall` làm tiêu chí phát hành. Dùng F1 đêm mưa và F1 ban ngày trên dữ liệu thật, cộng với ECE.
  - Kiểm tra `det-v2` trên gói ẩn Release Pack trước khi phát hành, vì ràng buộc bảo vệ ban ngày chỉ cho phép tụt 4 %.
  - Bổ sung precision ban ngày vào bảng sweep để kiểm chứng dự đoán 5.
  - Với ECE 0,051 và FPR ban ngày 0,044, ngưỡng 0,55 còn sát giới hạn FPR 0,05. Cần đo lại trên dữ liệu mới.
