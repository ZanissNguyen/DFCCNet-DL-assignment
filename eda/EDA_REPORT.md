# Dense-Chicken — Báo cáo EDA

## 1. Phạm vi, môi trường và khả năng chạy lại

Phân tích độc lập trên dữ liệu hiện có; không huấn luyện, không dùng prediction, không chỉnh sửa ảnh/annotation/split. Báo cáo mô tả dataset và đưa ra giả thuyết cần lưu ý; không kết luận độ chính xác model.

### Luồng xử lý và vai trò thư viện

Ảnh JPG + JSON/XML → nối theo ID và kiểm tra chất lượng → tính thông số từng ảnh →
lấy ngưỡng phân nhóm trên train → tổng hợp overall/theo split → xuất CSV, metadata,
5 hình và báo cáo. Mỗi dòng CSV tương ứng một ảnh; các thông số được tính trên ảnh gốc.

| Thành phần | Vai trò trong notebook |
| --- | --- |
| Pillow | Đọc JPG, chuyển sang RGB và giải mã ảnh nhúng trong JSON |
| `json` / ElementTree | Đọc shape LabelMe và bounding box XML VOC |
| NumPy | Tính mức xám, thống kê pixel và mức giao hình học giữa các box |
| pandas | Tổng hợp bảng, thống kê, phân vị và phân nhóm |
| Matplotlib | Vẽ biểu đồ, hiển thị ảnh và overlay annotation |
| `hashlib` / SHA-256 | Kiểm tra trùng và đối chiếu dữ liệu nguồn trước/sau |

Các phép đo là xử lý thống kê trên ảnh và nhãn có sẵn; không có bước dự đoán số gà
bằng model. Công thức tham khảo OpenCV được thực hiện bằng NumPy; OpenCV và Shapely
không phải thư viện đang được gọi để tính các chỉ số này.

- Notebook: [dense_chicken_eda.ipynb](dense_chicken_eda.ipynb).
- Bảng từng ảnh: [dataset_summary.csv](dataset_summary.csv); công thức, ngưỡng và audit: [eda_metadata.json](eda_metadata.json).
- Cài môi trường CPU riêng nếu cần: `python -m pip install -r eda/requirements.txt` từ repo root; mở notebook rồi **Restart Kernel → Run All**.
- Dataset tương đối repo: `data`; mọi output ở `eda/`. Sửa `DATA_OVERRIDE` đầu notebook nếu đổi vị trí dữ liệu.
- Python 3.12.0; Windows; CPU. Không cần torch/CUDA.
- Kiểm tra SHA-256 trước/sau: **dữ liệu nguồn giữ nguyên**; manifest được lưu trong metadata.

| Thư viện | Phiên bản đã chạy |
| --- | --- |
| numpy | 2.4.2 |
| pandas | 2.3.3 |
| Pillow | 11.3.0 |
| matplotlib | 3.10.8 |
| PyYAML | 6.0.3 |
| nbformat | 5.10.4 |
| nbclient | 0.10.4 |
| ipykernel | 7.2.0 |

## 2. Dataset và chất lượng dữ liệu

**600 ID ảnh, 594 nội dung pixel độc nhất, 1616 file nguồn, 444.65 MiB.** Split lấy từ folder ảnh (không có file split JSON trong dataset này).

| Split | Ảnh | JSON đọc được | XML đọc được | Density map |
| --- | --- | --- | --- | --- |
| train | 416 | 416 | 416 | 0 |
| val | 61 | 61 | 0 | 0 |
| test | 123 | 123 | 0 | 0 |

Kích thước ảnh: 1280×720: 600 ảnh. Chế độ màu: RGB: 600. Ảnh không đọc được: 0; JSON không đọc được/thiếu: 0. ID ảnh xuất hiện nhiều lần: 0; JSON/XML không có ảnh tương ứng: 0/0.

### Schema và quy ước annotation

JSON LabelMe gồm `version`, `flags`, `shapes`, `imagePath`, `imageData`, `imageHeight`, `imageWidth`. Một shape chứa `label`, `points`, `shape_type`, `group_id`, `flags`; tọa độ `[x,y]` theo pixel ảnh gốc. `imageData` là JPEG nhúng Base64. Nối bằng stem tên file hiện tại, không dùng `imagePath` cũ.

| Shape type | Số shape | Số đỉnh / số shape |
| --- | --- | --- |
| point | 92,294 | 1 đỉnh: 92294 |
| polygon | 7,650 | 1 đỉnh: 7448; 3 đỉnh: 202 |

**Count = một điểm đầu cho mỗi shape chicken hợp lệ thuộc point hoặc polygon.** Tổng ghi nhận: 99944 điểm theo quy ước; không đồng nghĩa 99944 cá thể gà khác nhau. Polygon một đỉnh không phải contour hợp lệ; polygon ba đỉnh vẫn chỉ đóng góp một điểm theo quy ước đang có. Không suy ra nguyên nhân export từ schema.

### Cơ chế kiểm tra và ảnh hưởng đến thống kê

Ảnh `<ID>.jpg` được nối với `<ID>.json` và `<ID>.xml` theo tên file hiện tại.
`imagePath` bên trong JSON chỉ là metadata để kiểm tra vì có thể giữ tên/đường dẫn cũ.

| Kiểm tra | Cách xử lý ở mức tổng quát | Ý nghĩa kết quả |
| --- | --- | --- |
| File/ID và schema | Đọc ảnh, JSON/XML; đối chiếu ID, kích thước và tọa độ | Gắn cờ thiếu dữ liệu hoặc annotation cần kiểm tra |
| Nội dung trùng | So sánh SHA-256 byte file và pixel RGB sau giải mã | Phân biệt ID khác nhau nhưng nội dung ảnh giống nhau |
| Ảnh nhúng khác JPG | Pillow giải mã `imageData`; NumPy đo sai khác bằng PSNR, rà soát mẫu thấp hơn ngưỡng | Tín hiệu điều tra mapping, không tự chứng minh nhãn sai |
| Tìm ảnh tương ứng | So ảnh nhúng bị gắn cờ với thumbnail các JPG hiện có | Gợi ý đối chiếu nguồn, không tự ghép lại annotation |
| Bảo toàn dữ liệu | Đối chiếu SHA-256 nguồn trước/sau lượt EDA | Xác nhận lượt chạy không thay đổi file nguồn |

CSV giữ các cờ `eligible_count`, `eligible_brightness`, `eligible_overlap` cho từng
phép phân tích. Một ảnh có count nghi vấn vẫn có thể đo được brightness từ JPG.
`duplicate_of` chỉ ra bản đại diện của nội dung trùng; `reference_count` và
`reference_brightness` đánh dấu góc nhìn tham chiếu tương ứng. Đây là bộ lọc để mô tả
độ nhạy của thống kê, không xóa ảnh, sửa nhãn hoặc tạo split mới.

### Các vấn đề phải lưu ý

| Cờ | Số lượt |
| --- | --- |
| count_box_disagreement | 369 |
| embedded_pairing_review | 1 |
| json_old_filename | 184 |
| repeated_annotation_coordinate | 5 |
| tiny_box | 1 |

Cờ có thể chồng nhau trên một ảnh; số lượt không phải số ảnh lỗi độc lập. Sai `imagePath` là metadata tên cũ, không tự động làm count vô hiệu. Tọa độ lặp chỉ gắn cờ, không tự xóa nhãn.

| Các ID trùng nội dung | Split | Trùng byte file | Khác split |
| --- | --- | --- | --- |
| 445 ↔ 476 | val ↔ val | True | False |
| 448 ↔ 456 | val ↔ val | True | False |
| 471 ↔ 540 | val ↔ test | True | True |
| 472 ↔ 541 | val ↔ test | True | True |
| 518 ↔ 532 | test ↔ test | True | False |
| 537 ↔ 547 | test ↔ test | True | False |

Có **2 nhóm ảnh trùng giữa các split**. Điều này làm các tập tương ứng không hoàn toàn độc lập về nội dung. Chỉ kiểm tra trùng tuyệt đối theo pixel/SHA-256; chưa loại trừ ảnh gần trùng hoặc quan hệ khung hình.

| ID cần rà soát ảnh nhúng | Split | Count ghi nhận | PSNR với JPG (dB) | JPG gần nhất (thumbnail) |
| --- | --- | --- | --- | --- |
| 582 | test | 41 | 11.52 | 581 |

Ngưỡng PSNR rà soát: 25.0 dB. Tìm thumbnail gần nhất chỉ giúp điều tra, không tự ghép lại nhãn. Các ID trên không tham gia góc nhìn count tham chiếu hoặc chọn ảnh đại diện. Cần người phụ trách dữ liệu xác minh nguồn trước khi sửa.

ID 582: JPG gần nhất theo thumbnail là 581; payload imageData giống hệt các JSON ID 581, 582. Đây là bằng chứng rà soát mapping, không đủ để tự sửa nhãn.

### Bounding box và density map

XML kiểu VOC cung cấp `filename`, `size`, `object/name`, `truncated`, `difficult`, `bndbox={xmin,ymin,xmax,ymax}`. Có 67669 box đọc hợp lệ; 6226 box đánh dấu truncated. 369 ảnh có count khác số box. Hai nguồn không có khóa nối từng đối tượng, vì vậy không mặc định tương ứng một–một.

Trong ảnh có XML: 258 ảnh có nhiều shape hơn box, 111 ảnh có nhiều box hơn shape và 47 ảnh bằng số lượng. Sai khác không tự chứng minh nguồn nào đúng; 3475 điểm đầu nằm ngoài mọi box tương ứng, cần đọc cùng giới hạn annotation.

| Đặc trưng box | Min | Median | Mean | Max |
| --- | --- | --- | --- | --- |
| width | 1.00 | 45.00 | 51.31 | 186.00 |
| height | 1.00 | 46.00 | 50.21 | 190.00 |
| area | 1.00 | 2,068.00 | 2,860.02 | 25,277.00 |

Density map hiện có: 0/600 ảnh; riêng train 0/416. Không có thì ghi **không có để kiểm tra**, không tự sinh map, không coi là lỗi chặn EDA. Khi có, notebook kiểm tra shape 2D, finite/nonnegative và so sum với count (rtol=0.001, atol=0.1), nhưng không lấy sum làm nhãn đếm.

Config train hiện khai báo `./chicken/` và annotation tổng hợp; dữ liệu đang phân tích là ảnh chia folder + JSON/XML gốc. Notebook không sửa cấu hình/pipeline train và không tạo preprocessing mới.

## 3. Phân bố count và quy mô các split

### Cách tạo count và tổng hợp phân bố

**Đầu vào:** `shapes` trong JSON đã ghép với ảnh theo ID. Thư viện `json` đọc
annotation; code giữ shape nhãn `chicken` có loại point/polygon và tọa độ hợp lệ.
Mỗi shape đóng góp một đơn vị; polygon lấy đỉnh đầu làm điểm đại diện.

$$
C_i = \text{số annotation được tính cho ảnh } i
$$

`C_i` được lưu ở `count_annotation`. Đây là count từ nhãn có sẵn, không phải dự đoán
của model. Số box XML và tổng density map không thay thế giá trị này.

pandas gom các giá trị theo overall và theo split để tính min, max, mean, median,
sample standard deviation (`ddof=1`) và tổng count. Mean là số gà trung bình/ảnh;
median là giá trị giữa khi sắp xếp; std mô tả mức phân tán giữa các ảnh.

Sau khi gán nhóm count, tỷ lệ nhóm được tính theo **số ảnh**:

$$
P_g = \frac{\text{số ảnh thuộc nhóm } g}{\text{tổng số ảnh trong tập đang xét}}\times100\%
$$

Ví dụ, tỷ lệ một nhóm trong train dùng tổng ảnh train làm mẫu số; overall dùng tổng
ảnh của dataset. Các nhóm chính là `<100`, `100–120` (gồm cả 100 và 120), `>120`.
Các ảnh có count tính được nhưng mang cờ rà soát vẫn có mặt trong biểu đồ nguyên trạng;
bảng tham chiếu ở dưới cho biết ảnh hưởng khi áp dụng bộ lọc đã công bố.

![Quy mô split và nhóm count](01_split_count_groups.png)

**Hình 1.** Panel trái là số ảnh; panel phải là thành phần nhóm count, mỗi cột tổng 100%. Nhãn trong nhóm ghi số ảnh và tỷ lệ với mẫu số là tổng ảnh của split đó. Count nghi vấn vẫn có mặt trong hình nguyên trạng.

| Split | <100 | 100-120 | >120 |
| --- | --- | --- | --- |
| Train | 127 (30.5%) | 34 (8.2%) | 255 (61.3%) |
| Validation | 20 (32.8%) | 7 (11.5%) | 34 (55.7%) |
| Test | 44 (35.8%) | 13 (10.6%) | 66 (53.7%) |

Nhóm <100: 191 ảnh (31.8%). Nhóm 100-120: 54 ảnh (9.0%). Nhóm >120: 355 ảnh (59.2%). Khoảng 100–120 hẹp hơn hai khoảng còn lại, vì vậy tỷ lệ nhỏ hơn không tự chứng minh mất cân bằng bất thường. So sánh split phải dùng cùng ranh giới và đọc thêm histogram.

![Phân bố count](02_count_distribution.png)

**Hình 2.** Histogram overall và boxplot theo split. Điểm mờ thể hiện từng ảnh; box biểu diễn Q1–Q3, đường giữa là median, tam giác là mean, whisker theo quy ước 1.5 IQR. Std trong bảng là sample std (ddof=1).

| Split | n | Min | Max | Mean | Median | Std | Tổng count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| overall | 600 | 13 | 394 | 166.57 | 141.50 | 99.93 | 99,944 |
| train | 416 | 13 | 394 | 170.20 | 144.00 | 100.37 | 70,805 |
| val | 61 | 23 | 355 | 158.31 | 133.00 | 97.09 | 9,657 |
| test | 123 | 17 | 386 | 158.39 | 133.00 | 99.92 | 19,482 |

Quan sát định lượng: overall trung bình **166.57**, median **141.50**, khoảng **13–394**; train/val/test có mean lần lượt **170.20/158.31/158.39**. Chênh lệch mean không đủ mô tả toàn bộ phân bố; đọc cùng boxplot và tỷ lệ nhóm.

Nhóm `>120` là khoảng mở rộng tới count lớn nhất, không có nghĩa mọi ảnh trong nhóm có mức độ khó giống nhau. Bản chia chi tiết bổ sung (mốc 110 chỉ phục vụ mô tả):

| Split | <100 | 100-109 | 110-120 | >120 |
| --- | --- | --- | --- | --- |
| Train | 127 (30.5%) | 19 (4.6%) | 15 (3.6%) | 255 (61.3%) |
| Validation | 20 (32.8%) | 4 (6.6%) | 3 (4.9%) | 34 (55.7%) |
| Test | 44 (35.8%) | 6 (4.9%) | 7 (5.7%) | 66 (53.7%) |

### Độ nhạy với dữ liệu nghi vấn và bản sao

Góc nhìn tham chiếu loại dòng không đủ điều kiện count, giữ một bản đại diện cho nội dung trùng theo train → val → test rồi ID tăng dần. Đây không phải split mới và không phải dữ liệu được sửa.

| Split | n tham chiếu | Min | Max | Mean | Median | Std | Tổng count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| overall | 593 | 13 | 394 | 166.49 | 141.00 | 100.10 | 98,731 |
| train | 416 | 13 | 394 | 170.20 | 144.00 | 100.37 | 70,805 |
| val | 59 | 23 | 355 | 157.53 | 131.00 | 98.24 | 9,294 |
| test | 118 | 17 | 386 | 157.90 | 132.00 | 100.09 | 18,632 |

## 4. Phân bố độ sáng

### Cách đo độ sáng bằng thư viện

**Đầu vào:** JPG gốc. Pillow đọc ảnh và chuyển sang RGB; NumPy chuẩn hóa pixel về
`[0,1]`, chuyển thành mức xám có trọng số, rồi tính các thông số trên mảng pixel.
Không resize, chuẩn hóa ImageNet hoặc augmentation trước phép đo này.

$$
B_i = \operatorname{mean}(\text{giá trị mức xám của các pixel trong ảnh } i)
$$

`B_i` là `brightness_mean`; càng lớn thì ảnh nhìn chung càng sáng theo mức pixel.
Ví dụ, 0.35 là mean mức xám trên thang `[0,1]`, không phải 35% điều kiện chiếu sáng chuẩn.

| Thông số NumPy trả về | Vai trò khi đọc dataset |
| --- | --- |
| Mean brightness | Mức sáng tổng thể của ảnh |
| Median, P10, P90 | Mô tả phần giữa, phần tối và phần sáng của phân bố pixel |
| P90 − P10 | Độ tương phản theo phân vị, giảm ảnh hưởng của một số pixel cực trị |
| Standard deviation | Độ phân tán mức xám của pixel trong ảnh |
| Std của mean các ô `4×4` | Khác biệt mức sáng giữa 16 vùng ảnh |

Các chỉ số bổ trợ giúp phân biệt ảnh có cùng mean nhưng một ảnh sáng khá đều,
ảnh khác có cả vùng sáng mạnh lẫn bóng tối. Chúng đều có thể bị ảnh hưởng bởi nền,
màu lông, số gà và vật dụng; không phải phép đo độ chói/độ rọi vật lý đã hiệu chuẩn.

### Cách chia nhóm và đọc biểu đồ

pandas lấy hai mốc phân vị 1/3 và 2/3 của brightness trên **train**: khoảng một phần ba
giá trị nằm dưới mốc đầu, khoảng hai phần ba nằm dưới mốc sau. Hai mốc được giữ nguyên
để gán nhóm cho val/test, giúp cùng một giá trị brightness được hiểu thống nhất.
Ngưỡng cụ thể và quy tắc biên được ghi ngay dưới hình.

Histogram dùng cùng khoảng chia cho mọi split; chiều cao là phần trăm số ảnh của
từng split trong khoảng đó. Vì vậy có thể so sánh các tập khác quy mô. Low/Medium/High
là mức tương đối trong dataset, không phải chuẩn thiếu/đủ ánh sáng ngoài thực tế.

![Phân bố độ sáng](03_brightness_distribution.png)

**Hình 3.** Tần suất chuẩn hóa thành phần trăm trong từng split, cùng bins và cùng ngưỡng. Không so sánh raw frequency khi số mẫu các split khác nhau.

Cách chuyển RGB sang mức xám tham khảo [OpenCV RGB↔GRAY](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html). Hiện thực dùng NumPy số thực; hệ số chi tiết có trong `brightness_metrics()` và metadata. Báo cáo diễn giải brightness bằng giá trị trung bình sau chuyển đổi, không đo lux hoặc độ chói vật lý.

Ngưỡng train: **P33.3=0.377619; P66.7=0.415057**. Low ≤ ngưỡng 1; Medium > ngưỡng 1 và ≤ ngưỡng 2; High > ngưỡng 2. Tên nhóm là tương đối trong dataset, không có ý nghĩa thiếu/đủ sáng phổ quát. Tỷ lệ gần 1/3 mỗi nhóm trên train là hệ quả của cách chia phân vị, không chứng minh độ sáng tự nhiên phân bố đều.

| Split | Low | Medium | High |
| --- | --- | --- | --- |
| Train | 139 (33.4%) | 138 (33.2%) | 139 (33.4%) |
| Validation | 22 (36.1%) | 21 (34.4%) | 18 (29.5%) |
| Test | 44 (35.8%) | 36 (29.3%) | 43 (35.0%) |

| Split | Mean brightness | Median | Mean P90−P10 | Mean std lưới 4×4 |
| --- | --- | --- | --- | --- |
| train | 0.3960 | 0.3998 | 0.6139 | 0.1270 |
| val | 0.3964 | 0.3953 | 0.6171 | 0.1307 |
| test | 0.3938 | 0.3931 | 0.6149 | 0.1283 |

Mean brightness train/val/test lần lượt 0.3960/0.3964/0.3938. Tỷ lệ High tương ứng 33.4%/29.5%/35.0%; cùng mean không chứng minh hai phân bố giống nhau hoặc môi trường chiếu sáng tương đương.

Mean đo mức sáng tổng thể; P90−P10 mô tả tương phản; std mean các ô 4×4 khảo sát sự không đồng đều theo vị trí. Cả ba đều bị ảnh hưởng bởi nền, màu lông, số gà và vật dụng. Không quy mọi khác biệt cho chiếu sáng.

## 5. Chồng lấp bounding box — chỉ train

### Cách chuyển thông tin box thành chỉ số của ảnh

**Đầu vào:** bounding box có sẵn trong XML. ElementTree đọc tọa độ; NumPy tính phần
giao của các cặp box, bỏ cặp một box với chính nó. Với mỗi box, lấy mức giao lớn nhất
với một box khác, tính tương đối trên diện tích của box đang xét (IoA).

$$
S_i = \operatorname{mean}(\text{mức giao tương đối lớn nhất của từng box trong ảnh } i)
$$

`S_i` là `overlap_score`. Ví dụ, 0.28 nghĩa là trung bình mỗi box có mức giao lớn nhất
với một hàng xóm bằng khoảng 28% diện tích của chính box đó. Nó không có nghĩa 28%
số gà bị che hoặc 28% diện tích toàn ảnh bị chồng lấp.

Tính tương đối trên diện tích box đang xét giúp nhận ra box nhỏ bị một box lớn bao phủ.
Chỉ số chỉ xét hàng xóm giao mạnh nhất, không cộng phần giao của mọi hàng xóm.
CSV còn lưu mean max-IoU (giao tương đối trên diện tích hợp) để đối chiếu; đây không
phải chỉ số chính dùng phân nhóm.

Thông số bổ trợ là tỷ lệ box đạt một ngưỡng giao:

$$
F_{\tau} = \frac{\text{số box có mức giao đạt ngưỡng }\tau}{\text{tổng số box hợp lệ trong ảnh}}
$$

Notebook tính riêng với các ngưỡng 0.10, 0.25, 0.50. Khi tổng hợp `F` giữa các ảnh,
mỗi ảnh có trọng số bằng nhau; bảng mean không phải tỷ lệ gộp tất cả box của train.

### Hai cấp ngưỡng cần phân biệt

| Cấp đánh giá | Cách sử dụng ngưỡng |
| --- | --- |
| Toàn ảnh | pandas lấy phân vị 1/3 và 2/3 của `overlap_score` dương trên train để chia Low/Medium/High |
| Từng box | Ngưỡng 0.25 đánh dấu box có mức giao cao với một hàng xóm; các box này được tô đỏ ở hình 05 |
| Kiểm tra độ nhạy | Các ngưỡng 0.10 và 0.50 cho biết tỷ lệ box thay đổi thế nào khi đổi tiêu chí |

Điểm ảnh bằng 0 giữ nhóm `None`; thiếu XML, không có box hoặc box không hợp lệ giữ
`NA`. Một box hợp lệ duy nhất cho điểm 0. Box có cạnh không quá 2 pixel được gắn cờ
và có bảng so sánh khi bỏ box nhỏ khỏi phép tính. Dataset hiện chỉ có XML ở train,
vì vậy không suy diễn mức chồng lấp của val/test từ các nhóm train.

![Phân bố chồng lấp box](04_bbox_overlap_distribution.png)

**Hình 4.** Phân bố điểm trung bình mức giao lớn nhất của từng box trên train. Điểm càng lớn thì các box trong ảnh nhìn chung giao nhau nhiều hơn theo phép đo đã mô tả. Không diễn giải trực tiếp thành tỷ lệ gà bị che khuất; các trường hợp thiếu box giữ NA.

Ngưỡng trên điểm dương của train: **0.207657 / 0.246196**; điểm 0 giữ nhóm None. Nếu ngưỡng trùng thì giữ nguyên quy tắc, không ép ba nhóm bằng nhau. Khi ngưỡng khác nhau, số ảnh mỗi nhóm gần 1/3 là hệ quả chia phân vị; không có nghĩa mức chồng lấp tự nhiên cân bằng.

| Nhóm | Số ảnh train | Tỷ lệ trong ảnh train có metric |
| --- | --- | --- |
| None | 0 | 0.0% |
| Low | 139 | 33.4% |
| Medium | 138 | 33.2% |
| High | 139 | 33.4% |

Số ảnh có metric: 416; mean score=0.2231; median=0.2293; min/max=0.0027/0.3554. Val/test không có XML trong dataset hiện tại nên **không có kết luận overlap cho hai tập này**.

| Ngưỡng mức giao từng box | Mean tỷ lệ box đạt ngưỡng / ảnh | Median tỷ lệ / ảnh |
| --- | --- | --- |
| 0.10 | 0.75 | 0.80 |
| 0.25 | 0.39 | 0.40 |
| 0.50 | 0.06 | 0.06 |

Các tỷ lệ trong bảng ở thang `[0,1]`; mean lấy trọng số bằng nhau theo ảnh, không phải gộp tất cả box. CSV giữ thông số từng ảnh để người đọc tự chọn ngưỡng. Box có cạnh ≤2 px được gắn cờ; chênh lệch score khi bỏ chúng chỉ là kiểm tra độ nhạy:

| ID | Số box nhỏ | Score gốc | Score bỏ box nhỏ | Delta |
| --- | --- | --- | --- | --- |
| 293 | 1 | 0.218521 | 0.220028 | 0.001507 |

**Giới hạn:** đây là chồng lấp hình chữ nhật, không đo phần cơ thể bị che. Một box lớn có thể bao gồm nền; max chỉ tính hàng xóm mạnh nhất, không hợp phần giao nhiều hàng xóm. Không dùng tỷ lệ cặp giao trên mọi cặp làm metric chính vì số cặp tăng theo N².

## 6. Quan hệ đặc trưng và ảnh đại diện

Các bảng kết hợp dưới đây dùng góc nhìn tham chiếu để tránh để bản sao và cờ ghép ảnh ảnh hưởng diễn giải. Ô ít ảnh chỉ là quan sát mô tả; không suy ra độ chính xác model hoặc kết luận nhân quả.

### Count × brightness — Train

| Count | Low | Medium | High |
| --- | --- | --- | --- |
| <100 | 21 | 35 | 71 |
| 100-120 | 17 | 7 | 10 |
| >120 | 101 | 96 | 58 |

### Count × brightness — Validation

| Count | Low | Medium | High |
| --- | --- | --- | --- |
| <100 | 4 | 6 | 10 |
| 100-120 | 1 | 5 | 1 |
| >120 | 15 | 10 | 7 |

### Count × brightness — Test

| Count | Low | Medium | High |
| --- | --- | --- | --- |
| <100 | 13 | 11 | 19 |
| 100-120 | 3 | 1 | 8 |
| >120 | 26 | 22 | 15 |

| Quan hệ | n | Pearson r |
| --- | --- | --- |
| count_brightness_reference | 593 | -0.17 |
| count_overlap_train_reference | 416 | 0.59 |

Pearson r ở đây là mô tả tuyến tính, chưa điều chỉnh yếu tố gây nhiễu và không kiểm định quan hệ nhân quả. Count lớn cũng có thể thay đổi tỷ lệ nền/lông gà trong ảnh. Tương quan count–overlap chỉ mô tả train.

| Nhóm count (train tham chiếu) | n | Mean overlap | Median overlap |
| --- | --- | --- | --- |
| <100 | 127 | 0.1723 | 0.1688 |
| 100-120 | 34 | 0.1997 | 0.2034 |
| >120 | 255 | 0.2516 | 0.2445 |

### Cách chọn và đọc hình 05

Hình 05 là lưới ảnh minh họa cho **các nhóm đã tính**, không phải biểu đồ tần suất.
Hàng count chọn theo số gà, hàng brightness chọn theo mức sáng, hàng overlap chọn
theo điểm chồng lấp trên train. Một ảnh sáng cao vẫn có thể ít gà vì đó là hai đặc trưng khác nhau.

Trong mỗi nhóm, code chọn ảnh có thông số liên quan gần trung vị của các ứng viên
nhất. Ứng viên cần đủ điều kiện count và brightness, giữ một đại diện nội dung trùng
và tránh mẫu ghép ảnh nghi vấn. Ảnh đã dùng được tránh khi còn ứng viên khác; nếu
bằng khoảng cách tới trung vị thì ưu tiên thứ tự split rồi ID để kết quả ổn định.
Đây là ví dụ điển hình theo một chỉ số, không bảo đảm đại diện cho mọi đặc điểm của nhóm.

| Nhãn trên mỗi ô | Cách hiểu |
| --- | --- |
| ID và split | Ảnh cụ thể được chọn và tập chứa ảnh đó |
| `count` | Số gà theo annotation của chính ảnh đó, không phải số ảnh trong nhóm |
| `brightness` | Mean mức xám của ảnh trên thang `[0,1]` |
| `overlap` | Điểm chồng lấp box của ảnh; `NA` khi thiếu dữ liệu |

Các đại lượng sau khác đơn vị hoặc khác phạm vi nên không cần bằng nhau:

| Đại lượng | Giá trị của lượt chạy | Đơn vị / phạm vi |
| --- | --- | --- |
| Quy mô dataset | 600 | Ảnh của toàn dataset |
| Ảnh được chọn cho hình 05 | 9 | Ảnh minh họa |
| Tổng count trên các ảnh hình 05 | 1,466 | Lượt đánh dấu gà trong ảnh minh họa |
| Tổng count toàn dataset | 99,944 | Lượt đánh dấu gà trên mọi ảnh |

Cộng `count` trên hình 05 là cộng lượt đánh dấu gà trong ảnh minh họa, không phải đếm số ảnh hoặc số ảnh của từng nhóm. Một con gà có thể xuất hiện trong nhiều ảnh; các tổng này không xác định số cá thể duy nhất ngoài thực tế.

![Ảnh đại diện](05_representative_samples.png)

**Hình 5.** Hàng đầu: nhóm count; hàng giữa: nhóm sáng; hàng cuối: nhóm box overlap trên train. Dấu cộng cyan là point, vàng là đỉnh đầu polygon; box đỏ có mức giao lớn nhất với một hàng xóm đạt từ 25% diện tích box đang xét. Các ảnh khác nhau nhiều đặc trưng cùng lúc, không phải so sánh thí nghiệm kiểm soát.

| Chiều phân tích | Nhóm | ID | Split | Count | Brightness | Overlap |
| --- | --- | --- | --- | --- | --- | --- |
| Count | <100 | 467 | val | 61 | 0.36 | NA |
| Count | 100-120 | 22 | train | 108 | 0.35 | 0.15 |
| Count | >120 | 101 | train | 232 | 0.43 | 0.28 |
| Brightness | Low | 516 | test | 178 | 0.35 | NA |
| Brightness | Medium | 50 | train | 100 | 0.40 | 0.19 |
| Brightness | High | 68 | train | 45 | 0.44 | 0.20 |
| Box overlap | Low | 35 | train | 71 | 0.36 | 0.16 |
| Box overlap | Medium | 130 | train | 370 | 0.39 | 0.23 |
| Box overlap | High | 197 | train | 301 | 0.40 | 0.28 |

Quan sát định tính từ ảnh đại diện: có nền chuồng và vật dụng, bóng đổ, gà gần nhau/che nhau và khác biệt kích thước biểu kiến. Các ví dụ chỉ minh họa; không gán tỷ lệ phổ biến của các hiện tượng này nếu chưa có nhãn định lượng tương ứng.

## 7. Nhận định và hàm ý cho training/evaluation

1. **Đại diện về count:** ảnh trải trên khoảng count rộng; nhóm >120 gom nhiều mức mật độ khác nhau. Đọc tỷ lệ nhóm cùng median/IQR, không chỉ mean. Các khác biệt split ở phần 3 là quan sát dataset, chưa phải khác biệt hiệu năng model.
2. **Độ sáng:** các nhóm chia theo train hỗ trợ mô tả điều kiện được đại diện trong dữ liệu. Không nên đổi ngưỡng riêng từng split hoặc đánh đồng pixel tối với thiếu sáng môi trường. Lưới 4×4 và P90−P10 giúp nhận ra ảnh cùng mean nhưng phân bố ánh sáng khác nhau.
3. **Chồng lấp:** chỉ có bằng chứng định lượng từ box train. Cần ghi rõ phạm vi khi dùng phát hiện để hình thành giả thuyết; chưa thể so độ chồng lấp val/test theo cùng metric. Kích thước/vị trí box và chênh lệch point–box là giới hạn quan trọng.
4. **Tính độc lập:** ảnh trùng giữa val/test làm hai tập chia sẻ nội dung. Bảng tham chiếu cho thấy độ nhạy của mô tả; nhóm cần xem xét vấn đề này trong luồng dữ liệu riêng, EDA không tự thay split.
5. **Tính tin cậy của nhãn:** quy ước polygon, tọa độ lặp và cờ ghép ảnh cần được công bố khi báo cáo count. Các mẫu nghi vấn phải được xác minh nguồn trước khi dùng làm bằng chứng chất lượng mô hình.
6. **Density regression:** dữ liệu hiện tại chưa cung cấp map để kiểm chứng. Không kết luận cách sinh map hay tham số Gaussian của paper. Việc tạo map và thay đổi preprocessing nằm ngoài EDA này.
7. **Giới hạn độc lập dữ liệu:** chưa có thông tin đủ về camera, thời gian, chuỗi video hoặc định danh cá thể để chứng minh 600 ảnh là 600 quan sát độc lập. Không coi tổng annotation là tổng số gà duy nhất ngoài thực tế.

## 8. Kiểm tra và cách đọc sản phẩm

### Tra cứu nhanh cơ chế trong notebook

| Nội dung báo cáo | Nơi xử lý |
| --- | --- |
| Quy tắc và phân nhóm count | Cell đọc JSON và `count_group()` |
| Đo brightness, phân vị pixel và lưới ảnh | `brightness_metrics()` |
| Tính overlap và tỷ lệ box đạt ngưỡng | `overlap_metrics()` |
| Lấy ngưỡng train và gán mức | `fit_tertiles()`, `level()` |
| Tổng hợp count và bảng tần suất | `describe_count()`, `group_table()` |
| Chọn ảnh đại diện | Cell tạo `selected_samples` |
| Kiểm tra nguồn và xuất kết quả | Cell kiểm tra SHA-256, xuất CSV/metadata và cell sinh báo cáo |

Phần giải thích trong báo cáo được đồng bộ với cell sinh Markdown của notebook;
chạy lại notebook sẽ giữ được nội dung này và điền các thống kê của lượt chạy mới.

- Đã kiểm tra miền giá trị, tổng nhóm, tính duy nhất nội dung trong góc nhìn tham chiếu, NA của overlap và đúng 5 PNG.
- CSV có count nguyên trạng, cờ `eligible_*`, `duplicate_of`, `reference_*` và `quality_flags`; không xóa dòng nguồn.
- Metadata ghi ngưỡng thực tế, công thức, phiên bản môi trường, danh sách cờ, nhóm ảnh trùng, ID đại diện và SHA-256 nguồn.
- Mọi hình trong báo cáo dùng đường dẫn tương đối; chuyển nguyên folder `eda/` để giữ liên kết. Để chạy lại notebook cần kèm dataset và repo/config hoặc điều chỉnh DATA_OVERRIDE.
- Chỉ có 5 hình xuất bản; các quan hệ bổ sung dùng bảng. Không có baseline prediction hoặc chỉ số hiệu năng training.
