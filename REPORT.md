# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), giữ nguyên cho mọi vòng.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 104 box: `car` 87, `truck` 7, `pedestrian` 10. Hai ảnh không có vật đạt tiêu chí (0 box): `d19_139`, `d19_267`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng danh sách gợi ý của `al.py init --seed 42` và giữ nguyên, không đổi ảnh nào. 20 ảnh trải đều 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh. Mục tiêu là cho model ở vòng đầu thấy nhiều bối cảnh nhất có thể (đường phố ban ngày, ngược sáng chiều tà, bóng cây đậm, ngã tư, dãy xe đỗ) thay vì nhiều khung gần giống nhau của một đoạn. Trong cùng một đoạn, các ảnh cách nhau ít nhất 3,2 giây (khoảng cách nhỏ nhất ở R07), nên không có cặp ảnh gần trùng. Các đoạn R02, R09, R10 chỉ có 6 ảnh trong pool nhưng vẫn được lấy 2–3 ảnh, nên được đại diện nhiều hơn tỷ lệ của chúng. Kết quả gán: 20 ảnh, 46 box (`car` 35, `truck` 5, `pedestrian` 6); 4 ảnh không có vật đạt tiêu chí (0 box): `d19_039`, `d19_155`, `d19_195`, `d19_278`.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - Xe thùng lưới thấp nhìn từ phía sau, có hai bánh lộ ngoài thân và không thấy cabin: coi là rơ-moóc che xe kéo, không gán; xe kéo không lộ đủ để nhận lớp nên cũng bỏ (`d19_007`, `d19_047`, cùng một xe).
  - Người thấy qua khung lưới của rơ-moóc nhưng không xác định được đứng dưới đường hay đứng trên xe: không gán (`d19_007`, `d19_047`).
  - Xe chuyên dụng gắn bảng đèn mũi tên ở công trường: gán `truck`, box gồm cả bảng đèn vì bảng gắn cố định trên xe (`d19_137`).
  - Bóng người mờ, không chắc là người hay cột/biển cạnh xe công trường: bỏ (`d19_137`).
  - Dãy xe đỗ xa sát ngưỡng: chỉ gán xe đo được cao từ 16 px và còn tách được thành từng xe; xe 14–15 px bỏ (`d19_064`, `d19_116`, `d19_165`).
  - Nhóm người đứng sát nhau cạnh xe tải: mỗi người tách được một box, cho phép chồng nhau (`d19_249`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.712 | 0.806 | 0.760 | 0.782 | 0.853 | 0.385 | 0.898 |
| round0 | 20 | 0.766 | 0.899 | 0.683 | 0.776 | 0.845 | 0.670 | 0.782 |
| round1 | 35 | 0.796 | 0.844 | 0.779 | 0.810 | 0.902 | 0.667 | 0.821 |
| round2 | 50 | 0.868 | 0.837 | 0.837 | 0.837 | 0.892 | 0.821 | 0.889 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 53 / 6 / 0 / 14 / 5 | `d19_243` (điểm bất định 0,90): dãy xe đỗ xa, nhỏ và che nhau nên confidence của nhiều box nằm quanh 0,5. `d19_238` (0,83): hai SUV đứng sát nhau, model gộp thành một box. `d19_271` (0,80): xe van trắng bị cắt ở mép phải, model phân vân car hay truck. |
| round2 | 15 / 15 | 42 / 2 / 0 / 9 / 2 | `d19_107` (0,75): ngược sáng chiều tà, hàng xe chờ đèn che nhau một phần. `d19_129` (0,72): dãy xe đỗ trong bóng tối, có bán tải thùng thường dễ lẫn `car`/`truck`. `d19_102` (0,65): xe thùng lưới lớn ngay trước đầu xe che phần lớn khung hình, model không đưa ra box nào cho nó. `d19_057`, `d19_061` (0,50): model không phát hiện gì nên nhận điểm 0,5 theo quy tắc "ảnh không box có thể đang bỏ sót"; soát lại thì đúng là không có vật đạt tiêu chí. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2, 50 ảnh) đạt mAP50 0,868 so với 0,712 của baseline (+0,156). Theo lớp: `car` 0,853 → 0,892 (+0,039), `truck` 0,385 → 0,821 (+0,436), `pedestrian` 0,898 → 0,889 (−0,009). Precision tăng từ 0,806 lên 0,837 và recall tăng từ 0,760 lên 0,837. mAP50 tăng ở mọi vòng (0,712 → 0,766 → 0,796 → 0,868), nhưng từng lớp không tăng đều: `pedestrian` tụt còn 0,782 ở round0 rồi mới hồi lại.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất. Baseline dùng định nghĩa "truck" của COCO, gọi cả bán tải và xe van là truck, nên trên bộ test có tới 10 FP `truck` so với 5 TP. Sau khi train trên nhãn theo guideline (bán tải thùng thường, van có kính = `car`; xe thùng kín, xe tải = `truck`), FP `truck` giảm còn 2. Lớp kém nhất là `pedestrian`: AP50 không vượt baseline và precision chỉ 0,64 (7 TP, 4 FP, 3 FN). Lý do: cả ba vòng chỉ có 16 box người (6 + 6 + 4), người trong ảnh nhỏ và hay bị xe che, mà cấu hình `freeze 23` chỉ cho học phần đầu ra nên model khó học thêm từ vài ví dụ. Bộ test cũng chỉ có 7 `truck` và 10 `pedestrian`, nên mỗi box đúng hay sai làm AP các lớp này dao động mạnh (xem mục 5).
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - **Bỏ sót (FN):** `d19_272`, xe thùng trắng (`truck`, 0,122 → 62,175) bị cắt ở mép trái và bị chiếc sedan phía trước che một phần; model round2 không có dự đoán nào trên 0,25 ở vị trí này. Giả thuyết: chỉ thấy được một nửa thùng xe, không thấy cabin hay bánh trước. Dữ liệu train có ít `truck` bị cắt ở mép (khoảng 14 box truck trong 50 ảnh), nên model không đủ tự tin.
  - **Nhận nhầm (FP):** `d19_037`, chiếc bán tải trắng cỡ lớn cắt ngang đường được gán `car` (thùng sau thường, theo guideline). Model phát hiện đúng `car` nhưng đồng thời ra thêm box `truck` (conf 0,31) trùng gần như cùng vị trí (IoU 0,85 với nhãn `car`). Giả thuyết: bán tải full-size nhìn ngang rất giống xe tải nhỏ, và trong COCO các xe này thường thuộc "truck". Train 50 ảnh đã kéo model về `car` nhưng chưa đủ để xóa hẳn dự đoán `truck`, và NMS chạy theo từng lớp nên hai box khác lớp cùng tồn tại.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Ảnh vòng 0 được chọn để trải đều 7 đoạn ghi, nhiều ảnh thoáng và ít vật (2,3 box/ảnh, 4 ảnh 0 box). Ảnh model chọn tập trung vào cảnh khó: dãy xe đỗ dày và che nhau (`d19_243`, `d19_089`, `d19_129`), ngược sáng hoặc bóng tối (`d19_107`, `d19_211`), xe lớn ở gần (`d19_102`), xe bị cắt ở mép (`d19_271`). Vì vậy mật độ box cao hơn: 4,9 box/ảnh ở round1 và 3,5 box/ảnh ở round2. Ở round2 model còn lấy 2 ảnh không có dự đoán nào (`d19_057`, `d19_061`), vì quy tắc chấm điểm cho ảnh rỗng 0,5 để đề phòng model bỏ sót hoàn toàn; hai ảnh này soát lại đúng là không có vật đạt tiêu chí. Pre-label của model cũng đổi công việc từ vẽ từ đầu sang chủ yếu sửa: round2 giữ nguyên 42/53 box, phải thêm 9 box mà model bỏ sót (chủ yếu `truck` và người bị che).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Môi trường train** Tôi chạy `tools/train.py` trên GPU của laptop (NVIDIA RTX 3050 6 GB) thay vì Colab, theo cách README cho phép ở mục xử lý sự cố. Script, cấu hình (`CONFIG` trong `tools/train.py`), weight `yolo26n.pt` và phiên bản `ultralytics==8.4.215` giống hệt notebook; mã nguồn là bản sạch của repo, không có `.git`, `out`, `results`. Mọi vòng (baseline, round0, round1, round2) đều chạy trên cùng máy nên so sánh giữa các vòng nhất quán. Số liệu có thể lệch nhẹ so với khi chạy trên GPU T4 của Colab do khác phần cứng.
- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ gồm 30 ảnh từ ba đoạn R04, R05, R06 (mỗi đoạn 10 ảnh), nên bối cảnh hẹp hơn nhiều so với pool. Số box của các lớp hiếm rất ít: `truck` 7, `pedestrian` 10. Chỉ cần một box đúng hay sai là recall `truck` thay đổi khoảng 14 điểm, nên phần lớn mức tăng mAP50 ở round2 (0,796 → 0,868) đến từ AP `truck` (0,667 → 0,821), con số này không ổn định. Tôi chỉ chạy một seed (19) cho mỗi vòng nên chưa đo được phương sai giữa các lần train; chênh lệch nhỏ như `car` 0,902 → 0,892 nằm trong mức nhiễu. Kết luận chắc chắn hơn là model sau train đã học đúng quy ước `car`/`truck` của guideline. Mức tăng tuyệt đối chỉ nên coi là ước lượng thô.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2 (50 ảnh train, đúng ngân sách 80 ảnh gán gồm cả test) vì đây là vòng cuối bắt buộc; vòng 3 không cộng điểm. `selections/round3.txt` và `prelabels/round3.xml` do lần train round2 sinh ra vẫn được giữ trong repo. Nếu có thêm hai giờ, tôi sẽ: (1) gán vòng 3 (15 ảnh model chọn) và ưu tiên soát kỹ `pedestrian` và `truck` bị che hoặc cắt mép; (2) train lại round2 với vài seed khác để đo độ dao động của mAP50 trước khi kết luận; (3) thử giảm `freeze` để model học thêm đặc trưng cho người nhỏ; (4) rà lại nhãn round1 còn nghi ngờ (`d19_238` hai SUV gộp một box, `d19_271` box chưa chạm mép phải).
