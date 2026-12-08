# Tiến độ Task C

## Bước 1 · Bàn giao v1 (C01)

Đã hoàn thành `src/features.py` với hai giao diện `add_weather_features` và `FeatureBuilder`. Để ghép, gọi `add_weather_features(prepare_weather(weather))` trước `build_base`, sau đó `FeatureBuilder().fit(train_base_sau_khi_làm_sạch)` và `transform` trên từng tập. Với pipeline nộp bài, dùng cùng một đối tượng đã `fit` để biến đổi các khối test của meter tương ứng.

V1 dùng các trường số của tòa nhà và thời tiết, các cờ thiếu do Task A tạo, `log_square_feet`, `hour`, `dayofweek` và `hour_of_week` (thứ Hai 0 giờ là 0, Chủ nhật 23 giờ là 167). Mã phân loại gốc được cộng 1 để dành mã 0 cho giá trị thiếu hoặc mã âm. Schema được xác định khi `fit`. `add_weather_features` giữ nguyên bảng đã chuẩn bị ở mốc C01. Các nhóm đặc trưng thời tiết dẫn xuất sẽ được thử ở C02/C03.

### Kiểm tra đã chạy

- Đọc trực tiếp ZIP Kaggle. Dùng 50.000 dòng đầu của `train.csv` và 50.000 dòng test (12.500 dòng đầu của mỗi meter). Cả hai mẫu đều có đủ bốn meter.
- Ghép với metadata và 420.864 dòng thời tiết đã chuẩn bị của 16 site. Trên mẫu điện, `make_clean_mask` giữ 27.922/30.310 dòng. `FeatureBuilder.fit` chạy trên phần mẫu điện được giữ.
- Cả hai tập trả 22 cột cùng tên, cùng thứ tự và cùng kiểu dữ liệu. Đã kiểm tra thứ tự dòng, index lặp, cờ thiếu, công thức tính giờ trong tuần, `log_square_feet`, mã phân loại thiếu/âm và việc biến đổi test khi thiếu `meter_reading`.
- Tại mốc bàn giao v1, công việc dừng ở kiểm tra tích hợp. Kết quả CV được ghi ở các bước sau.

## Bước 2 · Mốc C00

Đã cài LightGBM 4.6.0 trong môi trường cục bộ của dự án. Hoàn tất C00 trên toàn bộ 20.216.100 dòng train của bốn meter với bốn fold tháng, cấu hình `BasicFeatures`, `BasicModel`, `make_clean_mask` và `prepare_weather` của Task A. RMSLE **0,94719790**, RMSLE mọi dòng **1,16505067**. Đã ghi kết quả vào `results/ablation_C.csv` và `results/details_C.json`.

Runner đọc train theo khối, giữ thứ tự dòng trong meter, ghi ma trận tạm ra đĩa và lưu checkpoint sau mỗi fold. Đã đối chiếu hai cách tính RMSLE với `run_cv` trên mẫu 6.031 dòng với dung sai 1e-8. Đã kiểm tra thực thi `run_cv` với cả bốn nhóm đặc trưng trên mẫu và biến đổi được bảng test không có target.

## Bước 3 · Ablation C01–C05

Đã hoàn tất C01–C05 trên toàn bộ dữ liệu. So với C01 (0,94257817), C02 và C03 giảm RMSLE lần lượt 0,00053572 và 0,00784685. C04 giảm 0,00005747, dưới ngưỡng 0,0005. C05 tăng 0,00925209, cả bốn meter đều xấu đi.

Các cửa sổ thời tiết trong ablation dùng lưới đã căn giờ trước nội suy. Profile trên dòng train loại toàn bộ tháng của dòng đó khi lấy trung bình.

## Bước 4 · Chốt v2

Đã chạy C06 ghép hai nhóm đạt ngưỡng C02 và C03. C06 đạt 0,93501576, cao hơn C03 (0,93473132). Chọn **C03** và đặt `SELECTED_GROUPS = ("rolling",)` trong `src/features.py`. V2 gồm đặc trưng v1 và sáu cột trung bình trượt 24/72 giờ.

Kiểm tra cấu hình mặc định với Task A/B và `BasicModel` trên 5.859 dòng train sau khi làm sạch. Đã dự đoán 8.141 dòng test thật của meter điện. Ma trận train/test có cùng 28 cột. Tất cả dự đoán hữu hạn và `row_id` giữ nguyên thứ tự.

## Bước 5 · Bàn giao

`reports/task_C.md` và hai hình `C_*.png` dựa trên số liệu CV đã chạy. `results/ablation_C.csv` và `results/details_C.json` có kết quả C00–C06. `task_C.zip` dùng để ghép vào dự án nhóm. `ashrae_project.zip` chứa dự án nguồn, mã A/B/C và hướng dẫn chạy lại.
