# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO). Baseline và mọi vòng đều dùng weight này với cùng cấu hình: 50 epoch, `imgsz=640`, `freeze=23`. Tôi train trên Kaggle (GPU) bằng `tools/train.py` của lab, ultralytics 8.4.215.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, lấy từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Tổng cộng 103 box: `car` 82, `truck` 11, `pedestrian` 10. Khoảng một nửa số box (51/103) cao dưới 30 px.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi chạy `al.py init --seed 42` và giữ nguyên danh sách gợi ý. Danh sách này rải đều 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh), và hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Tôi muốn tập train đầu tiên có đủ kiểu cảnh: ngã tư, đường thẳng, bãi đỗ, thay vì nhiều ảnh gần giống nhau. Sau khi gán, vòng 0 có 48 box (`car` 36, `truck` 6, `pedestrian` 6). Có 4 ảnh không có vật nào đạt tiêu chí: `d19_039`, `d19_155`, `d19_195`, `d19_278`.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - Xe nhà di động (RV, motorhome) và xe thùng lớn chở đồ tôi gán `truck`, vì thân xe kín và không giống xe gia đình chở người (ví dụ `d19_272`).
  - Xe bị cắt ở mép ảnh tôi vẫn gán nếu cao từ 16 px và nhìn ra là xe, kể cả khi phần thấy được rất hẹp (ví dụ box `car` rộng 5 px ở mép phải `d19_051`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.707 | 0.827 | 0.786 | 0.806 | 0.890 | 0.359 | 0.873 |
| round0 | 20 | 0.698 | 0.843 | 0.835 | 0.839 | 0.933 | 0.457 | 0.706 |
| round1 | 35 | 0.784 | 0.852 | 0.893 | 0.872 | 0.943 | 0.477 | 0.933 |
| round2 | 50 | 0.759 | 0.863 | 0.854 | 0.859 | 0.931 | 0.426 | 0.921 |

Số TP / FP / FN ở ngưỡng tin cậy 0,25, lấy từ `metrics.json`:

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 68 / 7 / 14 | 6 / 9 / 5 | 7 / 1 / 3 |
| round0 | 75 / 6 / 7 | 5 / 8 / 6 | 6 / 2 / 4 |
| round1 | 77 / 12 / 5 | 6 / 2 / 5 | 9 / 2 / 1 |
| round2 | 75 / 10 / 7 | 5 / 2 / 6 | 8 / 2 / 2 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 49 / 7 / 4 / 8 / 10 | `d19_238` (điểm 0,927, 10 box ở conf ≥ 0,05). Ảnh chụp ở ngã tư, bên phải có nhiều xe nhỏ ở xa (bãi đỗ, một xe tải chở giá đỡ) và một người đứng sát cột đèn, nên nhiều box có conf quanh 0,5. `d19_097` (0,916) và `d19_060` (0,901) cũng là cảnh đông, nhiều vật nhỏ. |
| round2 | 15 / 15 | 35 / 10 / 0 / 4 / 1 | `d19_121` (0,873). Ngã tư rộng, xe đỗ nhỏ ở hai mép ảnh và một người đứng cạnh ghế đá ở xa, kích thước gần ngưỡng 16 px. `d19_048` và `d19_061` (0,5) được chọn vì model không thấy box nào. `d19_048` là đường vắng, các xe ở xa đều thấp hơn 16 px, nên tôi duyệt ảnh này với 0 box. |

Ở vòng 1 tôi sửa nhiều hơn hẳn vòng 2: 4 box đổi lớp và 10 box bị xóa, so với 0 và 1 ở vòng 2. Sau vòng 1 model ít nhận nhầm hơn, nên ở vòng 2 tôi chủ yếu kéo lại cạnh box (10 box) và thêm vật bị sót (4 box). 15 ảnh của vòng 2 không có box `truck` nào.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2, 50 ảnh) tốt hơn baseline: mAP50 tăng từ 0,707 lên 0,759, precision từ 0,827 lên 0,863, recall từ 0,786 lên 0,854. Theo lớp, AP50 `car` tăng từ 0,890 lên 0,931, `truck` từ 0,359 lên 0,426, `pedestrian` từ 0,873 lên 0,921. Kết quả tốt nhất là round1 (mAP50 0,784), round2 thấp hơn 0,025. Round0 thấp hơn baseline một chút (0,698) dù recall tăng, do AP50 `pedestrian` tụt từ 0,873 xuống 0,706 khi model chỉ có 6 box người để học.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Nhìn số lỗi thì `car` cải thiện rõ nhất: số xe bị sót giảm từ 14 xuống 7. Baseline COCO hay gọi SUV, pickup và van là `truck`. Ở `d19_037`, `d19_084`, `d19_184` và `d19_220`, box `truck` của baseline trùng với xe `car` trong nhãn test (IoU ≥ 0,91), trong khi guideline xếp các xe này vào `car`. Sau khi train trên nhãn của tôi, các lỗi này không còn và FP của `truck` giảm từ 9 xuống 2. `truck` vẫn là lớp kém nhất (AP50 0,426, sót 6/11). Tôi nghĩ lý do là có quá ít dữ liệu: 6 box ở vòng 0, 10 box ở vòng 1 và không có box nào ở vòng 2. Đó cũng có thể là lý do AP50 `truck` giảm từ 0,477 xuống 0,426 ở round2. AP50 `pedestrian` lên xuống nhiều (0,706, rồi 0,933, rồi 0,921) vì test chỉ có 10 người, mỗi người đúng hay sai làm recall đổi 0,1.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót:* `d19_272` (round2). Model sót 4 trong 5 box `truck` và chỉ nhận ra chiếc xe tải chở thang ở giữa (conf 0,34). Bị sót gồm xe thùng trắng bên trái (x 57 đến 119), hai xe nhà di động ở mép trái (x 1 đến 70) và bên phải (x 339 đến 383), cùng một xe nhỏ ở xa (x 232 đến 257). Với hai trong số đó, model có dự đoán ở đúng vị trí nhưng gọi là `car` (IoU 0,74 và 0,79). Giả thuyết của tôi: tập train có rất ít `truck`, còn xe nhà di động và xe thùng nhìn từ phía sau có dạng hộp, khá giống SUV hay van, nên model nghiêng về `car` vì lớp này có nhiều mẫu hơn. Một ví dụ khác là `d19_170`: hai xe đỗ trong bãi bên phải (xe đỏ x 259 đến 321, xe bạc x 350 đến 395, cao 19 và 24 px) bị sót ở cả 4 phase. Hai xe này bị bụi cây và thân cây che gần hết phần dưới, chỉ còn thấy nóc và kính. Tôi đoán thiếu bánh xe và cản thì model khó nhận ra là xe.
  - *Nhận nhầm:* `d19_253` (round2). Model dự đoán `pedestrian` với conf 0,59 ở x 440 đến 466. Đó là người đang đạp xe ở mép phải, mà guideline không cho gán. Giả thuyết: weight COCO gộp mọi người vào lớp `person`, kể cả người đi xe đạp, và nhãn train của tôi có quá ít trường hợp người đi xe đạp bị bỏ qua để model học được ranh giới này. Cũng trong ảnh này, hai người đứng sát nhau (x 259 đến 272) chỉ được dự đoán thành một box, nên sót một người.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Ảnh vòng 0 rải đều 7 đoạn ghi, trung bình 2,4 box/ảnh, trong đó có 4 ảnh trống. Ảnh model chọn ở vòng 1 đông hơn nhiều (4,5 box/ảnh), phần lớn là cảnh ngã tư có nhiều xe nhỏ ở xa, và dồn vào một đoạn ghi (6/15 ảnh từ R07). Ở vòng 2 ảnh ít đông hơn (3,3 box/ảnh), có 2 ảnh model không thấy box nào. Vòng 1 cho mức tăng lớn nhất (mAP50 +0,086) dù ít ảnh hơn vòng 0. Điều này gợi ý ảnh bất định có ích hơn ảnh chọn ngẫu nhiên, nhưng test nhỏ nên tôi chưa dám chắc. Tiêu chí bất định cũng không xét đến lớp, vì vậy vòng 2 không có ảnh nào chứa `truck`, trong khi đây là lớp thiếu dữ liệu nhất.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 11 `truck` và 10 `pedestrian`, nên chỉ một box đúng hay sai cũng làm AP50 của lớp đó đổi vài phần trăm. Vì vậy mức giảm từ 0,784 xuống 0,759 ở round2 có thể chỉ là nhiễu, chưa đủ để nói model kém đi. Test lấy từ R04, R05, R06, không trùng đoạn ghi nào với pool (R01 đến R03, R07 đến R10). Kết quả do đó đo được khả năng dùng cho đoạn ghi mới, nhưng chỉ trên ba bối cảnh đường phố này. Mỗi vòng tôi chỉ train một lần với một seed, nên chưa tách được phần chênh lệch do dữ liệu với phần do ngẫu nhiên khi train. Ngoài ra, cả test và nhãn train đều do tôi gán, nên các quy ước riêng của tôi (như xếp xe nhà di động vào `truck`) ảnh hưởng cả lúc train lẫn lúc chấm.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau round2 (50 ảnh train), dù model đã chọn sẵn 15 ảnh cho round3 trong `selections/round3.txt`. Lý do dừng: kết quả sau vòng 2 đã đáp ứng yêu cầu của bài lab. Nếu có thêm hai giờ, tôi sẽ làm vòng 3 và chủ động thêm ảnh có `truck`, chẳng hạn ưu tiên ảnh mà model dự đoán `truck` với conf thấp, vì tiêu chí bất định không cân bằng giữa các lớp. Tôi cũng sẽ train lại với vài seed để xem chênh lệch giữa round1 và round2 có lớn hơn mức nhiễu không.
