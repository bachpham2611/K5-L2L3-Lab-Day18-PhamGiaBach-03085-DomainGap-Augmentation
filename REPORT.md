# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603085
Link fork GitHub: https://github.com/bachpham2611/K5-L2L3-Lab-Day18-PhamGiaBach-03085-DomainGap-Augmentation/tree/main
Nơi train và thiết bị (CPU/GPU): AMD/RTX3050

## 1. Dữ liệu và rà nhãn

Lệnh labels cho kết quả như sau. Tập test_real (24 ảnh): so với nhãn YOLO26x gán sẵn, giữ nguyên 118 box, chỉnh 6, thêm 6 và xóa 19, còn lại 130 box (103 car, 27 person). Tập train thật (30 ảnh): giữ nguyên 147, chỉnh 0, thêm 6 và xóa 30, còn lại 153 box (139 car, 14 person). Ở cả hai tập số box xóa nhiều hơn hẳn số box thêm (49 so với 12), nghĩa là lỗi chính của nhãn gán sẵn là gán thừa, ví dụ gán xe buýt, người đang đi xe hoặc vật quá nhỏ; bên cạnh đó mô hình vẫn bỏ sót vài vật nhỏ hoặc bị che nên tôi bổ sung 12 box

Trường hợp khó 1, ảnh r026 (test): ở mép trái có một nhóm người đứng sát nhau, hai box person chồng lên nhau (một box rộng 12 pixel bị cắt bởi mép ảnh ở x = 0 và một box ở x = 6 đến 19), còn ở giữa ảnh có hai người rất hẹp, rộng chỉ 9 và 6 pixel (cao 22 và 19 pixel). Khó vì người bị cắt mép và chồng nhau nên khó tách thành từng người, còn hai người nhỏ nằm sát ngưỡng loại bỏ của quy tắc (vật nhỏ hơn khoảng 12×12 pixel). Tôi giữ cả bốn box vì mỗi người vẫn có phần thân nhìn thấy rõ và box được vẽ sát phần nhìn thấy

Trường hợp khó 2, ảnh r048 (train): có nhiều ô tô đỗ ở xa, trong đó hai chiếc rộng 13×12 và 12×13 pixel (nằm đúng ở ngưỡng 12×12) và một chiếc rộng 22 nhưng cao chỉ 11 pixel. Khó vì quy tắc "khoảng 12×12" không cho ranh giới rõ, trong khi chiếc ô tô nhỏ ở xa vẫn nhìn thấy được. Tôi giữ các box này vì cạnh dài nhất của chúng đều đạt hoặc vượt ngưỡng và vật vẫn nhận ra là ô tô

Một lưu ý về dữ liệu: tập train thật chỉ có 14 person so với 139 car, nên mô hình học person từ rất ít mẫu, phù hợp với AP50 person thấp ở real_only (26,6 so với 65,2 của car).

## 2. Baseline và domain gap

Domain gap (điểm AP50): 66.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.9 | 65.2 | 26.6 | 91.7 |
| synth_only | 33 | 50 | 16 | 99.8 |

Mô hình chỉ học trên 448 ảnh mô phỏng đạt AP50 99,8 trên ảnh mô phỏng nhưng chỉ 33,0 trên 24 ảnh thật, nên domain gap là 66,8 điểm. Mô hình chỉ học 30 ảnh thật đạt 45,9 trên ảnh thật, hơn synth_only 12,9 điểm dù có ít ảnh hơn nhiều. Recall của synth_only chỉ 31,5 (so với 53,8) trong khi precision cao hơn (87,2 so với 70,0): mô hình học từ simulator ít dự đoán nhầm nhưng bỏ sót nhiều vật.

Ví dụ bỏ sót trong synth_only_misses.jpg: ở ảnh r026, synth_only chỉ cho độ tin cậy 0,115 với chiếc ô tô ở khoảng x = 200 và 0,015 với người ở mép trái, đều dưới ngưỡng 0,25, trong khi real_only bắt được ô tô đó với 0,85 và người đó với 0,69. Ở ảnh r020, ô tô nhỏ ở mép trái chỉ được 0,138 (real_only cho 0,58) và nhiều ô tô nhỏ ở xa bị bỏ sót.

Khác biệt chính: ảnh thật (r026, r020) ngược sáng, bóng cây loang, nhiều ô tô nhỏ đỗ dọc đường, người chỉ rộng khoảng 10 pixel và có cả nắp capo xe thu hình. Ảnh mô phỏng CARLA (train-s-02-0055, train-s-04-0035) sạch, ít vật (thường một ô tô và một người), vật to và rõ, nền đường đồng nhất, lại có điều kiện đêm, mưa, sương mù mà ảnh thật không có. Ảnh mô phỏng còn chứa xe buýt (m025, m073), loại bị bỏ theo quy tắc nhãn ảnh thật.

## 3. Quá trình thử nghiệm

Tất cả lượt dùng 30 ảnh thật (real: 1), 400 bước, imgsz 480, freeze 10, seed 0, và ảnh synthetic lấy ngẫu nhiên theo synth.count, không lọc night/rain/fog và không dùng exclude. 【Sửa nếu bạn có lọc.】 Mốc so sánh là real_only (AP50 thật 45,9).

thu1. Giả thuyết: thêm 200 ảnh mô phỏng vào ảnh thật sẽ làm AP50 thật tăng. Thay đổi: 30 thật + 200 synth, không augmentation. Kết quả: 44,1 (car 69,2, person 19,0), giảm 1,8 so với real_only, giả thuyết không được ủng hộ; person giảm mạnh còn 19,0. Quyết định: giảm số synth để ảnh thật chiếm tỉ trọng lớn hơn.

thu2. Giả thuyết: 100 synth cân bằng hơn 200. Thay đổi: synth.count 200 xuống 100. Kết quả: 46,3 (person 25,6, car 67,0), hơn real_only 0,4 và hơn thu1 2,2, chênh nhỏ và nằm trong nhiễu của 24 ảnh. Quyết định: dùng thu2 làm nền cho các lượt sau.

thu3 (augmentation đơn giản). Giả thuyết: lật ngang tăng đa dạng hướng xe và người. Thay đổi: thêm fliplr 0,5. Kết quả: 54,0 (car 71,8, person 36,1, recall 56,9), hơn thu2 7,7 và hơn real_only 8,1. Nhận xét ảnh: 【xem thu3_batch.jpg: vật còn nhận ra không, box còn khớp sau khi lật không, nêu tên ảnh】. Quyết định: giữ.

thu4 (augmentation nâng cao). Giả thuyết: ghép mosaic giúp phát hiện vật nhỏ. Thay đổi: thêm mosaic 1,0. Kết quả: 56,0 (car 67,2, person 44,9, recall 59,2), hơn thu2 9,7 và hơn real_only 10,1, nhưng precision giảm từ 75,0 xuống 70,6. Nhận xét ảnh: 【xem thu4_batch.jpg: vật nhỏ có bị thu quá bé không, nêu tên ảnh】. Quyết định: giữ vì person cải thiện nhiều nhất.

thu5 (augmentation nâng cao, đổi phong cách). Giả thuyết: đổi màu ảnh synth bằng histogram mượn từ ảnh thật sẽ thu hẹp domain gap. Thay đổi: offline.style: "hist", copies: 1, apply_to: "synth" (thêm 100 bản sao, tổng 30+100+100). Kết quả: 44,0 (person 20,5, recall 51,5), thấp hơn thu2 2,3 và real_only 1,9, giả thuyết không được ủng hộ. Nhận xét ảnh: 【xem thu5_augmented.jpg: màu có tự nhiên không, vật có bị méo không】. Quyết định: bỏ. Đổi màu không đủ vì khác biệt nằm ở cả bố cục, mật độ và kích thước vật.

thu6 (kết hợp). Giả thuyết: kết hợp fliplr 0,5 và mosaic 1,0 sẽ tốt hơn từng thay đổi riêng. Thay đổi: augment = {"fliplr": 0.5, "mosaic": 1.0} trên nền thu2. Kết quả: 56,1 (car 67,9, person 44,2, recall 57,7, precision 70,1), hơn thu4 0,1 và thu3 2,1. Hai thay đổi không cộng dồn (+7,7 và +9,7 khi riêng lẻ, chỉ +9,8 khi kết hợp) nên giả thuyết chỉ được ủng hộ một phần; mosaic mang phần lớn lợi ích. Nhận xét ảnh: 【xem thu6_batch.jpg: ảnh vừa ghép vừa lật, box còn khớp không】. Quyết định: chọn thu6 làm cấu hình cuối, ghi rõ chênh với thu4 nằm trong nhiễu.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.9 | 65.2 | 26.6 | 53.8 | 70.0 | 91.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.0 | 50.0 | 16.0 | 31.5 | 87.2 | 99.8 |
| thu6 | 30+100+0 | 400 | 480 | 10 | 56.1 | 67.9 | 44.2 | 57.7 | 70.1 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 56.0 | 67.2 | 44.9 | 59.2 | 70.6 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 54.0 | 71.8 | 36.1 | 56.9 | 74.0 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 46.3 | 67.0 | 25.6 | 55.4 | 75.0 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 44.1 | 69.2 | 19.0 | 54.6 | 72.4 | 99.8 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 44.0 | 67.5 | 20.5 | 51.5 | 72.0 | 99.5 |

Tôi chọn thu6: 30 ảnh thật, 100 ảnh synthetic không lọc, fliplr 0,5 và mosaic 1,0, với AP50 thật 56,1, hơn real_only 10,2 điểm (45,9). thu4 chỉ dùng mosaic đạt 56,0 nên phần lớn lợi ích đến từ mosaic, còn thêm ảnh synthetic thô gần như không giúp (thu1 giảm 1,8, thu2 chỉ tăng 0,4). Giới hạn: tôi chọn cấu hình trên chính 24 ảnh thật dùng để chấm nên điểm số có thể lạc quan hơn hiệu năng thật. Lớp person chỉ có 27 vật trong tập này nên mỗi box đúng hoặc sai làm AP dao động mạnh
