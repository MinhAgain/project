# Task C — Đặc trưng cho ASHRAE GEPIII

## Vấn đề (kèm số liệu EDA)

Mục tiêu là dự đoán `meter_reading` theo giờ trên bốn meter. RMSLE trên dữ liệu gốc được tính bằng RMSE trên `log1p`, với dự đoán log được cắt về 0 khi âm. Train có **20,216,100 dòng năm 2016**. Mặt nạ chấm điểm cố định giữ **19,867,540 dòng**. Mô hình dự đoán tất cả dòng validation để tính thêm `rmsle_all_rows`.

| Meter | Loại | Số dòng train | Tỷ lệ `meter_reading` bằng 0 |
| --- | --- | ---: | ---: |
| 0 | Điện | 12,060,910 | 4.40% |
| 1 | Nước lạnh | 4,182,440 | 15.70% |
| 2 | Hơi | 2,708,713 | 12.81% |
| 3 | Nước nóng | 1,264,037 | 26.93% |

Trong 1,449 tòa, có 774 bản ghi thiếu `year_built` và 1,094 thiếu `floor_count` trước khi dùng Task A. Trong hai file thời tiết gốc, tỷ lệ thiếu `cloud_coverage`, `precip_depth_1_hr` và `wind_speed` lần lượt là 50.27%, 34.98% và 0.18%. Nhịp sử dụng theo giờ và thứ có thể thay đổi theo tòa và loại meter, nên nhóm thử lịch và profile riêng từng cặp tòa–meter.

## Các phương án đã thử

- C00 dùng `BasicFeatures`, `BasicModel`, `prepare_building`, `prepare_weather` và `make_clean_mask` theo mặc định của A/B. Mỗi fold giữ nguyên validation. Chỉ `make_clean_mask` của tập train được dùng để lọc dữ liệu trước khi `fit`.
- C01 mở rộng đặc trưng tòa nhà và thời tiết đã chuẩn bị, các cờ thiếu, `log1p(square_feet)`, giờ, thứ và `hour_of_week` với thứ Hai 0 giờ bằng 0. Mã phân loại gốc được cộng 1 để dành 0 cho dữ liệu thiếu. C01 chủ động bỏ `month` khỏi ma trận đặc trưng để đánh giá nhất quán trên các fold bị giữ nguyên tháng.
- C02 thêm độ ẩm tương đối từ công thức Magnus (chặn trong [0, 100]%), nhiệt độ cảm nhận trong bóng râm và độ giờ sưởi/làm mát từ mốc 65 °F (khoảng 18,33 °C). [Công thức Magnus](https://d-nb.info/1317186729/34#page=25) · [Nhiệt độ cảm nhận của Bureau of Meteorology](https://www.bom.gov.au/info/thermal_stress/index.shtml) · [Mốc độ-ngày của EIA](https://www.eia.gov/energyexplained/units-and-calculators/degree-days.php)
- C03 tính trung bình 24/72 giờ của nhiệt độ, điểm sương và tốc độ gió theo site, chỉ lấy quan trắc trong khoảng `[t−cửa sổ, t)`. Có ít nhất một quan trắc hợp lệ mới tính trung bình. Nguồn là lưới đã căn giờ của A trước nội suy. Cột thời tiết gốc trong C01 vẫn dùng bản chuẩn bị mặc định của A.
- C04 dùng lịch nghỉ cấp quốc gia và ngày nghỉ bù của `holidays`. Ánh xạ trong đề bài gán site 0, 2, 3, 4, 9, 14, 15 cho Mỹ, site 1 và 5 cho Anh, site 12 cho Ireland và site 7 và 11 cho Canada. Site 6, 8, 10, 13 ẩn danh được giả định dùng lịch Mỹ. [API lịch nghỉ công cộng](https://holidays.readthedocs.io/en/main/api/)
- C05 học trung bình `log1p(meter_reading)` theo `(building_id, meter)` × giờ trong tuần, theo giờ và theo thứ. Chỉ dùng train đã qua mặt nạ của fold. Khi biến đổi dòng thuộc tháng có trong lúc fit, `FeatureBuilder` loại toàn bộ tháng của dòng đó khỏi thống kê. Validation và test thuộc các tháng ngoài tập fit dùng tất cả các tháng đã học. Nhóm chưa gặp trả `NaN`.

- C06 ghép các nhóm được chấp nhận riêng lẻ, rồi đánh giá lại toàn bộ bốn meter. Chỉ chọn tổ hợp nếu giảm thêm ít nhất 0,0005 so với cấu hình đơn tốt nhất.

## Kết quả (bảng ablation)

Mỗi cấu hình hoàn thành 16 lượt fit trên bốn meter × bốn fold tháng. `delta_vs_base` trong CSV luôn lấy mốc C00. Khi xét chấp nhận, C01 so với C00 và C02 trở đi so với C01. Cải thiện RMSLE phải từ 0,0005 trở lên và ít nhất ba meter có điểm không xấu đi đáng kể. Thời gian là tổng thời gian xử lý từng lượt fit và validation theo phút.

| Mã | RMSLE | RMSLE mọi dòng | Δ với C00 | Δ theo mốc xét | Quyết định | Phút |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| C00 | 0.94719790 | 1.16505067 | +0.00000000 | +0.00000000 | baseline | 4.627 |
| C01 | 0.94257817 | 1.16712230 | -0.00461973 | -0.00461973 | accept | 5.853 |
| C02 | 0.94204245 | 1.16668827 | -0.00515545 | -0.00053572 | accept | 6.950 |
| C03 | 0.93473132 | 1.16054146 | -0.01246657 | -0.00784685 | accept | 8.606 |
| C04 | 0.94252070 | 1.16720708 | -0.00467720 | -0.00005747 | reject | 5.564 |
| C05 | 0.95183026 | 1.17556564 | +0.00463236 | +0.00925209 | reject | 6.977 |
| C06 | 0.93501576 | 1.16091042 | -0.01218214 | -0.00756241 | accept | 7.671 |

| Mã | Điện | Nước lạnh | Hơi | Nước nóng |
| --- | ---: | ---: | ---: | ---: |
| C00 | 0.58409640 | 1.21530198 | 1.35773592 | 1.45017782 |
| C01 | 0.58057101 | 1.21223889 | 1.34797795 | 1.44396101 |
| C02 | 0.57974328 | 1.21256887 | 1.34687338 | 1.44283919 |
| C03 | 0.57995983 | 1.19294236 | 1.33769788 | 1.43971920 |
| C04 | 0.57975861 | 1.21223001 | 1.34907944 | 1.44421615 |
| C05 | 0.58196788 | 1.21832531 | 1.37085401 | 1.47079316 |
| C06 | 0.58002587 | 1.19558187 | 1.33666123 | 1.43719205 |

So với C01, C03 cải thiện mạnh nhất ở meter nước lạnh (-0.01929653). C04 đổi RMSLE -0.00005747, dưới ngưỡng chấp nhận. C05 đổi RMSLE +0.00925209 và có 4/4 meter xấu đi đáng kể. Profile tính từ các tháng còn lại có thể bỏ lỡ lịch vận hành và mức tiêu thụ theo mùa của các tháng validation.

![RMSLE tổng thể và theo meter](figures/C_ablation.png)

![Cửa sổ thời tiết quá khứ trên dữ liệu thật](figures/C_weather_example.png)

## Phương án chọn và lý do

V2 dùng **C03** với `rolling`. RMSLE là **0.93473132**, chênh **-0.01246657** so với C00 (0.94719790). C06 đạt 0.93501576, chênh +0.00028443 so với C03, nên giữ cấu hình đơn. `FeatureBuilder()` và `add_weather_features(...)` mặc định dùng cấu hình v2. Xem đoạn ghép trong README để truyền lưới quan trắc trước nội suy.

## Khác gì so với báo cáo khóa trước

Theo tóm tắt trong hợp đồng dự án, khóa trước đánh giá riêng điện và dùng mã hóa thời gian sin/cos. Task C đánh giá cả bốn meter, dùng chỉ số giờ trong tuần và kiểm tra riêng các nhóm thời tiết, ngày lễ, profile tiêu thụ tránh rò rỉ theo tháng. Các kết quả ở đây dùng chính cách chia fold và mặt nạ của dự án hiện tại.

## Hạn chế, việc chưa làm

- Lịch nghỉ cấp quốc gia bỏ qua khác biệt địa phương và lịch vận hành của từng tòa, đặc biệt với 4 site dùng lịch Mỹ theo giả định.
- C03 biết các quan trắc thời tiết đã công bố trước thời điểm dự đoán. Lỗi offset của Task A có thể làm lệch đặc trưng. Cần cung cấp lưới đã căn giờ, chưa nội suy (`rolling_observations`) nếu dùng C03 trong pipeline để tái tạo đúng thí nghiệm.
- Khi huấn luyện cuối trên dữ liệu 2016, profile cho test 2017–2018 dùng tất cả tháng train. Chuyển dịch mức tiêu thụ qua năm có thể làm giảm độ ổn định.
- Mẫu xác minh dòng train/test kiểm tra schema và tương thích API. CV toàn bộ năm 2016 đánh giá mô hình LightGBM chuẩn của hợp đồng. Task D cần đánh giá lại với mô hình cuối của nhóm.

## Đề xuất thay đổi hợp đồng

Runner chia theo meter và ghi ma trận `float32` tạm để giảm đỉnh RAM. Runner dùng trực tiếp `fold_id`, `make_clean_mask`, `BasicModel` và `eval_mask` từ các module chung và A/B, đồng thời giữ thứ tự trong từng meter và cách cắt dự đoán của `run_cv`. Đã đối chiếu hai điểm RMSLE với `run_cv` trên 6.031 dòng Kaggle thật với dung sai 1e-8.

## Tái lập

Kết quả trong bảng được chạy với Python 3.12.6, NumPy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.6.0 và holidays 0.86. Đặt các file CSV Kaggle vào `data/raw`, cài `requirements-task-c.txt`, rồi chạy `python -m scripts.task_C`. Lệnh có thể tiếp tục từ `data/task_c_cache/cv_checkpoint.json`. Chạy lại từ đầu với cache mới khi thay dữ liệu hoặc cấu hình đặc trưng. Chạy `python -m scripts.report_task_C` để tạo lại báo cáo và hình sau khi C00, C01, C02, C03, C04, C05, C06 hoàn thành.
