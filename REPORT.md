# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** yolo26n.pt, dùng chung cho baseline và các vòng từ round0 đến round3 với cùng cấu hình 50 epoch, imgsz 640 và freeze 23.
- **Số ảnh test và số box theo từng lớp** 30 ảnh thuộc 3 đoạn ghi R04, R05, R06. Tổng cộng có 101 box gồm 85 car, 8 truck và 8 pedestrian.
- **Cách em chọn 20 ảnh vòng 0 và lý do** Em chạy `python tools/al.py init --seed 42` để lấy 20 ảnh trải đều qua 7 đoạn ghi trong pool gồm R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh và R10 2 ảnh, các ảnh cùng đoạn cách nhau ít nhất 3 giây. Em giữ nguyên 20 ảnh này để tập train ban đầu có nhiều góc đường và ánh sáng khác nhau trước khi để model tự chọn ảnh từ vòng 1.
- **Quy ước em tự thêm khi gán nhãn**
  - Xe RV hay campervan cỡ vừa có cửa kính bên như ở ảnh d19_272 em gán là car. Các xe tải thùng, đầu kéo tách khỏi rơ-moóc và xe pickup lắp thùng cao quá cabin như ở ảnh d19_070, d19_173 thì gán là truck.
  - Những mảnh xe bị cắt quá nhỏ ở mép ảnh hoặc bị che gần hết không nhận rõ xe gì như ở ảnh d19_102, d19_107, d19_189 thì em bỏ qua.
  - Bộ test và vòng 0 dùng yolo26n.pt gán gợi ý trước rồi em rà sửa từng ảnh theo guideline; từ vòng 1 đến vòng 3 dùng pre-label của chính model vừa train xong rồi kiểm và sửa lại.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.747 | 0.867 | 0.842 | 0.854 | 0.910 | 0.467 | 0.865 |
| round0 | 20 | 0.771 | 0.906 | 0.762 | 0.828 | 0.915 | 0.601 | 0.797 |
| round1 | 35 | 0.806 | 0.912 | 0.822 | 0.865 | 0.932 | 0.645 | 0.842 |
| round2 | 50 | 0.807 | 0.904 | 0.842 | 0.872 | 0.949 | 0.652 | 0.821 |
| round3 | 65 | 0.785 | 0.896 | 0.851 | 0.873 | 0.950 | 0.596 | 0.809 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 57 / 0 / 0 / 1 / 4 | Ảnh d19_238 với uncertainty 0.9466: ngã tư có nhiều xe sát nhau kèm người đứng gần cột đèn nên độ tin cậy nhiều box dao động quanh 0,5. Vòng này cũng chọn ảnh d19_093 có xe buýt dễ nhầm sang truck và ảnh d19_258 có rơ-moóc che cạnh xe pickup. |
| round2 | 15 / 15 | 34 / 0 / 0 / 1 / 3 | Ảnh d19_117 với uncertainty 0.6549: nhiều xe ở xa và hơi ngược sáng, kích thước gần ngưỡng 16 px nên model không chắc có nên bắt hay không. Một số ảnh khác dính nhiễu như biển báo cam ở ảnh d19_095 hay vết mờ trên kính lái ở ảnh d19_101. |
| round3 | 15 / 15 | 22 / 0 / 0 / 2 / 1 | Ảnh d19_277 với uncertainty 0.4425 cùng hai ảnh 0-box d19_080 và d19_110 ở mức 0.5000: trời nắng gắt kèm bóng cây đổ đậm lên dãy xe ở xa làm biên box không rõ, độ tin cậy tụt xuống vùng phân vân. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: So với baseline đạt mAP50 0.747, các vòng sau khi train đều cao hơn: round0 lên 0.771, round1 lên 0.806, round2 đạt đỉnh 0.807 rồi round3 giảm nhẹ về 0.785. Dù mAP50 ở round3 giảm so với round2 nhưng Recall tăng đều từ 0.762 ở round0 lên cao nhất 0.851 ở round3, F1 cũng lên mức cao nhất 0.873. Xét từng lớp thì car tăng liên tục từ 0.910 lên 0.950; truck tăng từ 0.467 lên 0.652 ở round2 rồi tụt xuống 0.596 ở round3; còn pedestrian giảm từ 0.865 ở baseline xuống 0.797 ở round0, hồi lại 0.842 ở round1 rồi còn 0.809 ở round3.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - Lớp cải thiện rõ nhất so với baseline là truck, tăng từ 0.467 lên 0.652 ở round2 và đến round3 vẫn hơn baseline 0.129. Baseline COCO ban đầu bắt nhầm rất nhiều với 9 FP và precision chỉ 0.400 do gộp cả xe pickup, rơ-moóc, xe buýt và thùng rác vào truck, còn sau khi train theo guideline thì lỗi bắt nhầm giảm hẳn xuống còn 0 đến 2 FP. Lớp ổn định nhất là car, tăng đều qua cả 4 vòng từ 0.910 lên 0.950 nhờ có tới 138 box train qua 4 vòng.
  - Kém và trồi sụt nhất là pedestrian và truck ở vòng cuối. Dữ liệu model chọn ở các vòng sau bị lệch mạnh sang car: cả 65 ảnh train chỉ có 7 box truck và 11 box pedestrian, riêng round2 có 35 car nhưng 0 truck và 0 pedestrian. Khi train nhiều vòng liên tiếp phần lớn toàn car mà vẫn giữ freeze 23, model dễ giảm độ nhạy với hai lớp ít mẫu. Bộ test cũng chỉ có 8 box truck và 8 box pedestrian, nên sai thêm 1-2 box là AP50 tụt khá mạnh.
- **Lỗi theo ID ảnh** xem trên results/round3/test_predictions.csv và results/round3/preview.jpg:
  - Bỏ sót với 15 FN ở ngưỡng 0,25: Ở ảnh d19_266, model bỏ sót chiếc SUV tối màu đang mở cốp sau thuộc lớp car và người đang đứng khom lấy đồ ngay sau cốp thuộc lớp pedestrian. Có thể do cốp xe mở làm mất dáng xe quen thuộc, lại bị người đứng che chồng lên phần đuôi xe mà trong 65 ảnh train chưa có cảnh tương tự.
  - Nhận nhầm với 10 FP ở ngưỡng 0,25: Ở ảnh d19_253, model bắt nhầm người đang đạp xe sát mép phải thành pedestrian với độ tin cậy 0.627 dù guideline quy định bỏ người đang đạp xe, có lẽ do tập train thiếu ảnh người đi xe đạp nên model vẫn giữ thói quen cũ của COCO. Ngoài ra ở ảnh d19_037, model gán nhầm chiếc pickup trắng có giá nóc thành truck với độ tin cậy 0.587 thay vì car do góc chụp ngang thấy thùng xe dài gần giống xe tải nhỏ.
- **Ảnh model chọn khác gì so với ảnh em tự chọn ở vòng 0?**
  - Vòng 0 lấy đều theo từng đoạn ghi nên có khá nhiều ảnh đường trống hoặc xe đơn giản, như ảnh d19_039, d19_155, d19_195 và d19_278 đều không có box nào.
  - Từ vòng 1 trở đi, model chọn nhiều ảnh khó hơn như ngã tư đông xe ở ảnh d19_238, d19_008, xe xa ngược sáng ở ảnh d19_117, d19_288 và các ca dễ nhầm theo guideline như xe buýt ở ảnh d19_093, rơ-moóc ở ảnh d19_102 và d19_258, biển báo cam ở ảnh d19_095 hay pickup lắp thùng cao ở ảnh d19_173. Nhờ vậy chỉ thêm 15 ảnh ở vòng 1 mà mAP50 tăng từ 0.771 lên 0.806.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách em diễn giải kết quả như thế nào?**
  - Cả 30 ảnh test chỉ nằm trong 3 đoạn ghi R04, R05, R06 quay vào ban ngày trời nắng, nên điểm số chưa nói lên được model chạy thế nào nếu gặp trời tối, mưa hay tuyến đường khác. Ngoài ra truck và pedestrian mỗi lớp chỉ có đúng 8 box test nên sai số rất lớn: chỉ cần đổi kết quả 1-2 box là AP50 nhảy 5-10 điểm, kéo theo mAP50 lên xuống theo dù Recall và F1 vẫn tăng.
- **Em dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Em làm xong cả vòng 3 với 65 ảnh train rồi dừng vì đã hết các vòng active learning của bài và đến round3 thì mAP50 giảm nhẹ từ 0.807 xuống 0.785 do các ảnh model chọn thêm chủ yếu là car.
  - Nếu có thêm hai giờ, em sẽ lọc lại các ảnh còn lại trong pool để bổ sung thêm ảnh có truck, pedestrian và các ca dễ nhầm như người đi xe đạp, xe buýt, pickup nhằm cân bằng 3 lớp thay vì chỉ lấy thuần theo độ bất định, đồng thời kiểm thêm trên một nhóm ảnh mới ở đoạn ghi khác để đánh giá chắc hơn.
