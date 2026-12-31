# Tìm ảnh — backend và giao diện xem ảnh lớn

Luồng mới xử lý ảnh tĩnh trong `data/Batch*/ảnh.jpg`. Giao diện đã thay trình phát video bằng xem ảnh gần toàn màn hình, zoom 100–400%, chuyển ảnh bằng phím mũi tên và duyệt ảnh theo batch. Lưới mặc định 3 cột dùng thumbnail 640 px; ảnh gốc được tải khi phóng to. Đăng nhập DRES và các công cụ tìm kiếm ảnh được giữ lại.

Bộ dữ liệu hiện được khảo sát có **5.000 ảnh JPG**: `Batch1` 1.853 ảnh, `Batch2` 1.767 ảnh, `Batch3` 1.380 ảnh. Ảnh lấy mẫu cùng góc camera trong bếp; các chi tiết người, màu áo, đồ vật, vị trí thường quan trọng hơn bối cảnh chung.

## Chạy

Từ thư mục gốc `dsreborn`:

```powershell
.\backend\run.ps1 -Mode doctor
.\backend\run.ps1 -Mode index
.\backend\run.ps1 -Mode build
.\backend\run.ps1 -Mode serve
```

Script nằm tại `backend/run.ps1`; nếu terminal đã đứng trong `backend`, dùng `.\run.ps1 -Mode ...` tương ứng.

`doctor` kiểm tra dữ liệu/PyTorch/CUDA, không tải model. `index` tạo hoặc tiếp tục index từ cache. `build` build giao diện gốc với địa chỉ API localhost, không sửa file nguồn hay `.env` của frontend. `serve` chạy API cùng frontend đã build tại **http://127.0.0.1:8000**.

Có thể phát triển backend với `.\backend\run.ps1 -Mode dev` và chạy `.\backend\run.ps1 -Mode frontend` trong terminal khác để mở frontend gốc tại **http://localhost:5173**. Launcher truyền `VITE_API_BASE_URL=http://127.0.0.1:8000` riêng cho tiến trình Vite vì `.env` hiện có đang trỏ đến server từ xa; không sửa file `.env`. Backend hỗ trợ CORS cho hai địa chỉ localhost/127.0.0.1 trên cổng 5173.

```powershell
.\backend\run.ps1 -Mode test
```

Lệnh trên chạy kiểm thử phần mềm bằng encoder giả, không cần tải checkpoint. Không dùng kết quả kiểm thử này để khẳng định chất lượng tìm kiếm trên đề thi.

Phụ thuộc gọn nằm trong `backend/requirements-image-search.txt`. Nếu tạo môi trường mới, từ `dsreborn`:

```powershell
python -m venv env
.\env\Scripts\python.exe -m pip install -r backend\requirements-image-search.txt
```

Môi trường hiện tại đã cài `torch 2.13.0+cu126` và `torchvision 0.28.0+cu126`; `doctor` nhận GPU NVIDIA T1200 4 GB và báo `cuda_available: true`. Cấu hình `device: auto` tự dùng CUDA/FP16. Nếu tạo lại môi trường, cài các phụ thuộc cơ bản trước rồi dùng bộ wheel đã ghi trong `backend/requirements-cuda.txt`:

```powershell
.\env\Scripts\python.exe -m pip install --force-reinstall --no-deps -r backend\requirements-cuda.txt
.\backend\run.ps1 -Mode doctor
```

Các phiên bản CUDA này theo [hướng dẫn PyTorch chính thức](https://pytorch.org/get-started/previous-versions/#v2130); máy có driver/GPU khác nên dùng [bộ chọn cài đặt](https://pytorch.org/get-started/locally/) phù hợp.

## Tạo và cập nhật index

Cấu hình mặc định: `backend/configs/images.json`. Đường dẫn tương đối tính từ `dsreborn`. Có thể chọn file khác bằng biến môi trường `IMAGE_SEARCH_CONFIG`, hoặc tùy chọn toàn cục CLI `--config` đặt trước tên lệnh.

| Khóa | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `model_id` | `google/siglip2-base-patch16-224` | SigLIP2 Base đa ngôn ngữ |
| `device` | `auto` | CUDA nếu PyTorch hỗ trợ, nếu không dùng CPU; có thể chọn `cpu`/`cuda` |
| `precision` | `auto` | FP16 trên CUDA, FP32 trên CPU |
| `batch_size` | `4` | Batch inference; tự giảm khi CUDA hết VRAM |
| `region_mode` | `grid` | Toàn ảnh và 4 crop cố định chồng lấn; `none` chỉ toàn ảnh |
| `data_root` | `data` | Quét đệ quy JPG/JPEG/PNG/WebP |
| `index_root` | `artifacts/image_search` | Index tổng và cache embedding |
| `cache_root` | `models` | Cache checkpoint/processor |
| `local_files_only` | `false` | Chỉ đặt `true` sau khi model đã được tải đủ nếu muốn dùng offline |

Lần đầu cần internet để tải model. Ảnh và câu tiếng Việt dùng hai encoder tương ứng của cùng checkpoint; không cần dịch vụ dịch thuật. `revision` trong cấu hình được ghim vào phiên bản checkpoint cụ thể để cache nhất quán.

`grid` tạo vector cho toàn ảnh và 4 vùng: trên trái, trên phải, dưới trái, dưới phải. Đây là crop cố định, **không phải phát hiện người/đồ vật**. Bản hiện tại chưa tự sinh caption hay trích OCR/ASR.

Vector được chuẩn hóa L2, tìm cosine chính xác bằng FAISS `IndexFlatIP` khi thư viện khả dụng, nếu không dùng NumPy. Kết quả được gộp theo ảnh gốc. Khi dùng vùng, điểm ảnh kết hợp 0,6 × điểm toàn ảnh + 0,4 × điểm vùng tốt nhất.

Cache nằm trong `artifacts/image_search/cache/<signature>`, index tổng là `artifacts/image_search/index.npz`. Chữ ký phụ thuộc model/revision/crop/precision; mỗi ảnh được kiểm tra bằng đường dẫn, kích thước file và mtime. Chạy lại tái sử dụng ảnh không đổi; đổi model hoặc sửa ảnh yêu cầu tạo index tương ứng. Index cuối chỉ được thay khi quá trình hoàn tất. Lỗi/gián đoạn giữ cache đã có để chạy tiếp.

Chỉ khi muốn buộc tính lại toàn bộ:

```powershell
.\backend\run.ps1 -Mode index -Rebuild
```

Không chạy nhiều tiến trình tạo index vào cùng thư mục. Sau khi thêm/thay ảnh, dừng server, chạy lại `index`, rồi mở lại server để nạp index mới. Ảnh hỏng được báo qua `doctor`/status; cần sửa trước khi lập index.

ID giữ đường dẫn tương đối, ví dụ `Batch1/08_1162.jpg`; `filename` giữ `08_1162.jpg`. Không đổi tên ảnh để lập index. Tiền tố tên file không được xem là thời gian video đã xác minh.

## Đặc trưng người, màu sắc và cụm cảnh

Ba đặc trưng bổ sung được tính **riêng** với embedding SigLIP 2 và lưu ở `artifacts/image_search/features/`; chúng không sửa `index.npz` hay cache embedding. SigLIP 2 vẫn là embedding ngữ nghĩa duy nhất. Khi chưa chạy bước này, mọi API/truy vấn cũ vẫn hoạt động như trước.

```powershell
.\backend\run.ps1 -Mode features                          # người + màu + cụm (dùng cache)
.\backend\run.ps1 -Mode features -Only colors,clusters    # không nạp detector
.\backend\run.ps1 -Mode features -Only people -Rebuild    # chạy lại detector
cd backend; ..\env\Scripts\python.exe -m src.image_retrieval.cli feature-info Batch1/08_1162.jpg
```

Nên chạy `index` trước `features` để phân cụm dùng thêm embedding SigLIP 2 (chỉ đọc); nếu chưa có index, phân cụm chỉ dùng màu và bố cục. Server tự đọc lại `features.json` khi file thay đổi, không cần khởi động lại. Server **không** bao giờ nạp detector.

| Thành phần | Cách tính | Lưu trong metadata ảnh |
| --- | --- | --- |
| Người | torchvision `fasterrcnn_mobilenet_v3_large_fpn` (COCO, lớp `person`), CPU hoặc CUDA | `people.status`, `detections[]` (`bbox` pixel `[x1, y1, x2, y2]`, `confidence`), số người theo ngưỡng |
| Màu | k-means (Lab) trên ảnh thu nhỏ, histogram HSV 8×3×3, bản đồ độ sáng 16×12 | `colors.dominant[]` (`hex`, `ratio`, `name` theo bảng 11 màu của color search), histogram trong `vectors.npz` |
| Vị trí/cụm | GPS EXIF → file nhãn vị trí → tên thư mục (nếu bật) → chỉ đặc điểm ảnh | `location.source`, `gps`/`label` nếu có, `cluster_id`, `cluster_kind`, `is_geographic` |

**Trạng thái:** mỗi phần có `status` là `ok`, `error` (kèm `error`), `not_processed` hoặc `disabled`. Ảnh chưa xử lý hay lỗi trả `people_count: null`, **không** phải 0; bộ lọc số người loại các ảnh đó và báo trong `warnings`.

### Cấu hình (`features` trong `backend/configs/images.json`)

| Khóa | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `people.enabled` | `true` | Tắt để bỏ qua đếm người (`status: "disabled"`) |
| `people.model` | `fasterrcnn_mobilenet_v3_large_fpn` | Hoặc `fasterrcnn_mobilenet_v3_large_320_fpn` (nhanh hơn, kém với người nhỏ), `ssdlite320_mobilenet_v3_large` (nhẹ nhất) |
| `people.device` | `auto` | `cpu`, `cuda` hoặc `auto` (CUDA nếu có, không thì CPU) |
| `people.batch_size` | `4` | Batch nhỏ; tự giảm khi hết VRAM |
| `people.confidence_threshold` | `0.5` | Ngưỡng đếm. Đổi không cần chạy lại detector nếu ≥ `store_min_confidence`; API nhận `people_confidence` cho từng truy vấn |
| `people.store_min_confidence` | `0.25` | Ngưỡng thấp nhất được lưu; đổi giá trị này cần chạy lại `-Only people` |
| `colors.num_colors` | `5` | Số màu chủ đạo |
| `colors.histogram_bins` | `[8, 3, 3]` | Số bin H, S, V |
| `location.use_exif_gps` | `true` | Đọc GPS EXIF nếu có |
| `location.labels_file` | `null` | CSV (`image_id` hoặc `filename`, `location`) hoặc JSON `{ "image_id": "nhãn" }` |
| `location.folder_as_location` | `false` | Chỉ bật khi tên thư mục là địa điểm thật; `Batch*` **không** phải địa điểm |
| `location.gps_radius_m` | `150` | Bán kính gộp ảnh theo GPS |
| `location.semantic_threshold` / `color_threshold` / `layout_threshold` | `0.92` / `0.7` / `0.8` | Hai ảnh chỉ chung cụm khi **mọi** tín hiệu có sẵn đều vượt ngưỡng |
| `similarity.weights` | semantic 1, people 0.2, color 0.3, location 0.3 | Trọng số điểm tổng hợp |
| `similarity.people_scale` | `1.0` | Độ lệch số người làm điểm people còn 0,5 |

Thông số đã dùng được ghi vào `features.json` (`params`), nên có thể so sánh hoặc chạy lại phân cụm với `-Only clusters` sau khi đổi ngưỡng (rất nhanh, dùng cache màu).

### Phân cụm cảnh/vị trí

1. Ảnh có **GPS EXIF** được gom theo khoảng cách (`geo-xxxx`, `is_geographic: true`). Ảnh có **nhãn vị trí** (file nhãn hoặc thư mục khi bật) được gom theo nhãn (`loc-xxxx`). Ảnh khác vị trí thật không bao giờ chung cụm, dù trông giống nhau.
2. Trong mỗi nhóm, ảnh được tách tiếp theo màu, bố cục và (nếu có index) SigLIP 2; phải đạt **tất cả** ngưỡng nên không gộp chỉ vì cùng loại cảnh hay embedding gần nhau.
3. Không có metadata vị trí: cụm `vis-xxxx`, `cluster_kind: "visual_scene_estimate"`, `is_geographic: false`. Đây là **cụm khung cảnh ước lượng từ hình ảnh**, không phải địa điểm địa lý; hệ thống không tạo GPS.

Bộ Castle5000 hiện tại không có GPS/EXIF vị trí và thư mục `Batch*` chỉ là đợt dữ liệu, nên mọi cụm đều là `vis-*`. Do cùng một camera bếp, các cụm chủ yếu phản ánh thay đổi ánh sáng/bố cục/người trong khung hình, không phải địa điểm khác nhau. Lần chạy thử với cấu hình mặc định tạo 74 cụm (cụm lớn nhất 1.125 ảnh, một số cụm 1 ảnh); hạ các ngưỡng `*_threshold` để có ít cụm hơn. Trên CPU, bước màu mất khoảng 4–5 phút cho 5.000 ảnh lần đầu, chạy lại chỉ phân cụm khoảng 1 phút.

### API

| Endpoint | Mô tả |
| --- | --- |
| `GET /api/features/status` | Có dữ liệu chưa, số ảnh theo trạng thái, tham số đã dùng |
| `GET /api/features/image/{image_id}?people_confidence=0.4` | Số người, bbox, confidence, màu chủ đạo, histogram, vị trí, cụm |
| `GET /api/features/clusters` | Danh sách cụm, loại cụm, kích thước, ảnh mẫu |
| `POST /api/search` | Trường tùy chọn mới: `people_min`, `people_max`, `people_confidence`, `cluster_ids` |
| `POST /api/similar` | `combined: true` hoặc `weights` → điểm tổng hợp; mặc định vẫn chỉ SigLIP 2 |
| `GET /api/features/labels` | Khóa nhãn áo/hoa văn/hành động/màu dùng cho bộ lọc |
| `POST /api/reasoning/expand` | Xem sub-query LLM sinh ra cho một câu truy vấn |

Khi có dữ liệu đặc trưng, mỗi kết quả tìm kiếm có thêm `features` (`people_count`, `dominant_colors`, `scene_cluster`, `location_source`). Điểm tổng hợp trả `components` (semantic, people, color, location, mỗi giá trị trong [0, 1] hoặc `null`) và `weights_used`. Semantic được chuẩn hóa min-max trên tập ứng viên; people = 1 / (1 + |chênh lệch| / `people_scale`); color = giao histogram; location = 1 nếu cùng cụm, theo khoảng cách nếu hai ảnh đều có GPS, còn lại 0. Thành phần thiếu bị bỏ qua và trọng số còn lại được chuẩn hóa lại.

### Đếm người chính xác hơn

Kiểm tra trên ảnh thật cho thấy hai lỗi chính của detector nhẹ: (1) cùng một người có thêm một box "đầu + thân" nằm trong box toàn thân, làm đếm dư; (2) người đứng sát/che nhau bị gộp thành một box, làm đếm thiếu.

- **Lọc box trùng khi đọc** (`dedupe_containment`, `dedupe_iou`, `min_box_area_ratio`): box nằm gần trọn trong một box điểm cao hơn **và** chồng lấn đủ lớn thì bị bỏ. Người đứng phía sau người khác vẫn được giữ vì độ chồng lấn (IoU) thấp. Áp dụng ngay trên detections đã lưu, **không cần chạy lại detector**.
- **Detector chính xác hơn** cho cảnh đông người: đặt `"model": "fasterrcnn_resnet50_fpn_v2"` (COCO box mAP 46,7 so với 32,8 của MobileNetV3; weights ~167 MB; chậm hơn nhiều trên CPU, nên dùng GPU nếu có). Có thể tăng `min_size` (vd. 960) để bắt người nhỏ/xa. Sau khi đổi, chạy `-Only people,persons`.
- **Đo trên dữ liệu thật:** gán tay số người cho 50–100 ảnh vào CSV (`image_id,count`) rồi chạy:

```powershell
cd backend; ..\env\Scripts\python.exe -m src.image_retrieval.cli people-eval ..\people_gt.csv --thresholds 0.4,0.5,0.6,0.7
```

Kết quả cho độ chính xác đúng tuyệt đối, MAE và độ lệch (dương = đếm dư, âm = đếm thiếu) theo từng ngưỡng, có và không lọc trùng; chọn `confidence_threshold` theo dòng `best`.

### Thuộc tính từng người: loại áo, hoa văn, màu áo, hành động

Tác vụ `persons` dùng **chính SigLIP 2 đang có** (không thêm model): với mỗi người đã đếm, cắt ảnh thân trên để phân loại loại áo (áo sơ mi, áo thun, polo, áo len, hoodie, áo khoác, tạp dề, váy, áo ba lỗ) và hoa văn (trơn, kẻ caro, kẻ sọc, in hình); lấy màu áo từ pixel giữa thân (bảng 11 màu); cắt vùng quanh người rộng hơn (`context_scale`) để đoán hành động (rửa tay ở bồn rửa, rửa bát, cắt thức ăn, nấu ở bếp, uống, dùng điện thoại, mở tủ lạnh, bỏ rác, lau dọn, ngồi, đứng, đi lại...). Mỗi nhãn có top-3 và xác suất (softmax giữa các nhãn đã cho).

Embedding crop người cũng được dùng trong tìm kiếm văn bản như một "vùng" bổ sung (`persons.use_in_search`), giúp các mô tả về một người cụ thể ("người mặc áo sơ mi trắng đang rửa tay") khớp tốt hơn crop cố định 2×2. `matched_region` có thể là `person_<i>` kèm bbox.

```powershell
.\backend\run.ps1 -Mode features -Only persons     # cần đã có kết quả people; nạp SigLIP 2, không nạp detector
```

Mỗi người cần 2 lượt SigLIP 2 (thân trên + vùng ngữ cảnh). Trên máy dev (GPU T1200) mất khoảng 90 ms/crop, CPU khoảng 130 ms/crop, nên lần đầu cho cả bộ dữ liệu (~13.000 người) mất cỡ 40–60 phút; cache theo ảnh nên dừng giữa chừng (Ctrl+C) vẫn chạy tiếp được. Màu áo có hai nguồn: `color` (SigLIP zero-shot, tốt hơn với áo tối/xanh navy) và `torso_color` (pixel); bộ lọc `garment_colors` khớp nếu một trong hai đúng.

**Nhãn hành động** (cập nhật 29/11/2026): mỗi nhãn có 2–3 câu mô tả tiếng Anh (`DEFAULT_ACTIONS` trong `features/attributes.py`), điểm SigLIP được chia cho tần suất trung bình của nhãn trên toàn bộ dữ liệu, rồi nhân với ưu tiên theo vùng bếp nơi người đứng (`ACTION_ZONE_PRIORS`: rửa tay/rửa bát ở bồn rửa, nấu ở bếp, ngồi ở sofa, mở tủ lạnh ở mép phải gần camera, cắt/trộn/rót quanh đảo bếp). Độ mạnh của ưu tiên vùng chỉnh bằng `persons.action_zone_weight` (0 = tắt). Trên 134 người gán nhãn tay, nhãn top-1 đúng từ 42% lên 59%. Nhãn hành động được tính lại từ vector crop đã lưu, nên đổi câu mô tả hoặc trọng số chỉ cần `-Only persons` (khoảng 2–3 phút, không encode lại crop). `action_raw` là kết quả trước khi hiệu chỉnh. Mỗi người còn có `action_multi`: mọi nhãn có xác suất (sau hiệu chỉnh) từ `persons.action_multi_min` (mặc định 0,25) trở lên, tối đa 4; tìm kiếm và bộ lọc hành động dùng cả các nhãn này. Hai nhãn tư thế `bending_over` (cúi người) và `looking_at_camera` (nhìn vào camera) chỉ nằm trong `action_multi`, không thay nhãn hành động chính. Đã thử và bỏ "ôm", "chỉ tay", "với tay lên" vì gán sai nhiều.

**Màu áo**: nguồn chính là SigLIP (`color`). Màu theo pixel (`torso_color`) chỉ được tính khi nó nằm trong 3 màu SigLIP đoán cao nhất, vì pixel hay đọc áo xanh thành xám/đen. Màu chủ đạo của cả ảnh (`dominant`) vẫn tính bằng pixel.

**Tự đọc thuộc tính trong câu truy vấn** (`persons.auto_query_attributes`, mặc định bật): các cụm như "áo sơ mi", "xanh dương", "kẻ caro", "rửa tay" được nhận ra bằng từ khóa (không cần LLM), rồi ảnh có **một người** khớp các thuộc tính đó được cộng điểm `persons.attribute_boost` × độ khớp (0–1), và `matched_region` trỏ vào người đó. Không loại ảnh nào; phản hồi có `attribute_hints` và mỗi kết quả có `attribute_match`. Danh sách từ khóa ở `features/query_parse.py`.

**Xếp hạng lại theo từng người** (`persons.person_rerank`, mặc định bật; `features/query_people.py`): câu truy vấn được tách thành các vế theo dấu phẩy/"và", mỗi vế mô tả một người ("một người đàn ông áo sơ mi xanh dương đứng ở bếp nấu", "một phụ nữ đứng cạnh bồn rửa"). Với mọi ảnh, mỗi người được mô tả được ghép với **một người khác nhau** đã phát hiện, theo: độ giống SigLIP giữa vế câu và crop người, thuộc tính áo/màu/hoa văn/hành động của vế đó, và vùng trong bếp ("bồn rửa", "bếp nấu", "sofa", "thùng rác", "gần camera", "phía sau"; tính trên điểm chân của box). Số người suy ra từ câu ("một mình", "hai người", "năm người", "không có ai khác") được so với số người phát hiện. Điểm cuối = z(điểm SigLIP cũ) + `rerank_weight`·z(điểm ghép người) + `rerank_count_weight`·độ khớp số người; chỉ cộng/trừ điểm, không loại ảnh nào. `matched_region` trỏ vào người khớp vế đầu tiên; phản hồi có `people_query` cho biết câu được hiểu thế nào. Khi bật, trường `score` là điểm đã chuẩn hóa (không còn là cosine). Câu không mô tả người nào thì dùng luồng cũ (`attribute_boost`).

Tham số trong `features.persons`: `rerank_weight`, `rerank_attribute_weight`, `rerank_zone_weight`, `rerank_count_weight` (0..10, mặc định 1) và `zones` (`null` = vùng mặc định cho camera bếp, dạng `{tên: [x1, x2, y1, y2]}` trên khung 1280x720). Không cần chạy lại `features`; chỉ cần khởi động lại server.

Đánh giá (29/11/2026, 27 câu mô tả một cảnh cụ thể, đáp án = ảnh đích ±20 khung cùng giờ): đúng trong top 5 từ 19% lên 30%, top 60 từ 37% lên 48%. 6 câu chung chung (vd. "một người đàn ông mặc áo sơ mi xanh dương", "một người đứng một mình ở bếp nấu"), chấm bằng mắt: 19/30 lên 24/30 ảnh đúng trong top 5.

Lọc theo thuộc tính (phải đúng **cùng một người**): `POST /api/search` với `garments`, `patterns`, `actions`, `garment_colors`; khóa nhãn xem ở `GET /api/features/labels`. CLI: `search "..." --action washing_hands --garment shirt --garment-color white`.

Nhãn và câu mô tả (prompt) cấu hình ở `features.persons.garments/patterns/actions` dạng `{"khóa": {"vi": "tên tiếng Việt", "prompts": ["english prompt", ...]}}`; để `null` dùng bộ mặc định trong `features/attributes.py`. Đổi nhãn chỉ cần chạy lại `-Only persons`.

### Reasoning bằng LLM (sinh sub-query)

Khi bật nút **Reasoning** trên giao diện (hoặc `"reasoning": true` trong `/api/search`, `--reasoning` ở CLI), backend gửi **chỉ câu truy vấn chữ** (không gửi ảnh) cho LLM để sinh 2–4 câu mô tả hình ảnh thay thế (Anh + Việt) và gợi ý số người/áo/hành động. SigLIP 2 chấm điểm từng câu; điểm cuối = (1 − `variant_weight`) × điểm câu gốc + `variant_weight` × trung bình các câu viết lại. Gợi ý chỉ cộng điểm nhỏ (`hint_boost`) cho ảnh khớp, **không loại** ảnh nào. Phản hồi có trường `reasoning` để kiểm tra. Kết quả được cache trong bộ nhớ và `artifacts/image_search/reasoning_cache.json`, nên lặp lại cùng câu không gọi LLM lần nữa. Nếu LLM lỗi/không có khóa/hết thời gian, tìm kiếm chạy như bình thường kèm cảnh báo. Xem trước sub-query: `POST /api/reasoning/expand`.

| Khóa `reasoning` | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `provider` | `gemini` (trong `images.json`) | `gemini` (Google Gemini, key từ `GEMINI_API_KEY`), `anthropic` (Claude, key từ `ANTHROPIC_API_KEY`) hoặc `ollama` (model cục bộ, không cần key) |
| `gemini_model` | `auto` | `auto` tự chọn model Gemini Flash mới nhất mà key dùng được; hoặc ghi tên model cụ thể (nếu model đó bị ngừng, tự chuyển sang `auto`) |
| `model` | `claude-opus-5-5` | Model Claude; có thể đổi sang `claude-haiku-5-5` để rẻ/nhanh hơn |
| `effort` | `low` | Mức suy nghĩ của Claude; `low` cho độ trễ thấp |
| `max_sub_queries` | `4` | Số câu viết lại |
| `variant_weight` / `hint_boost` | `0.5` / `0.02` | Trọng số câu viết lại / điểm cộng mỗi gợi ý khớp |
| `ollama_url`, `ollama_model` | `http://127.0.0.1:11434`, `llama3.2:3b` | Khi dùng Ollama |

Dùng Gemini (không cần cài thêm package), đặt khóa trong terminal trước khi chạy server, không ghi vào file:

```powershell
$env:GEMINI_API_KEY = "<khóa Gemini>"
.ackend
un.ps1 -Mode serve
```

Cài đặt cho Claude: `.\env\Scripts\python.exe -m pip install anthropic`, rồi đặt khóa trong terminal trước khi chạy server (không ghi vào file cấu hình):

```powershell
$env:ANTHROPIC_API_KEY = "<khóa của bạn>"
.\backend\run.ps1 -Mode serve
```

Dùng Ollama (không cần internet sau khi tải model): cài Ollama, `ollama pull llama3.2:3b` (~2 GB), đặt `"provider": "ollama"`. Model 3B chạy được trên CPU nhưng mỗi truy vấn mới có thể mất vài giây đến vài chục giây.

### Weights và tài nguyên

- Không cần package mới ngoài `torchvision` (đã có trong `requirements-cuda.txt`; thêm vào `requirements-image-search.txt`). Màu và phân cụm không dùng model.
- Lần đầu chạy `-Mode features` có `people`, torchvision tải weights COCO vào `models/torch/hub/checkpoints/`: khoảng **74 MB** cho model mặc định, **13 MB** cho `ssdlite320_mobilenet_v3_large`. Khi `local_files_only: true`, cần chép sẵn file vào thư mục đó.
- Không cần GPU. Trên CPU, Faster R-CNN MobileNetV3 mất cỡ vài trăm ms/ảnh 1280×720 tùy máy; cache theo ảnh giúp chạy tiếp khi bị dừng (Ctrl+C).
- `-Mode features` mặc định chạy cả `persons`: nạp SigLIP 2 (đã có sẵn trong `models/`) cho crop người. Không có weights mới cho phần áo/hành động.
- Reasoning: không cần GPU. Claude cần API key và mạng (tính phí theo token, mỗi truy vấn chỉ vài trăm token); Ollama cần tải model cục bộ (~2 GB cho `llama3.2:3b`).
- Detector COCO có thể bỏ sót người bị che khuất/rất nhỏ hoặc đếm trùng; số người là ước lượng, nên kiểm tra bằng ảnh và `detections` trước khi nộp câu trả lời QA.

## API và frontend gốc

API docs tại **http://127.0.0.1:8000/docs**. Backend vẫn trả contract tương thích; các tên `video_id`/`frame_id` chỉ là định danh nhóm ảnh/tên file. Dùng **Semantic** hoặc **Auto** với mô tả ảnh; `AND` kết hợp các điều kiện trên cùng một ảnh. Các lựa chọn temporal/OCR/ASR chưa có dữ liệu được ẩn khỏi menu chính.

`aic` và `cam` là hai tên tương thích cùng trỏ đến **một bộ `data/Batch*` hiện tại**, không phải hai nguồn dữ liệu khác nhau; mặc định dùng `aic`.

| API tương thích frontend gốc | Hành vi cho bộ ảnh hiện tại |
| --- | --- |
| `GET /api/health`, `/api/config` | Kiểm tra backend và cấu hình dành cho giao diện gốc |
| `GET /api/search/models` | Các tên model tương thích của model đã cấu hình |
| `GET /api/video-ids` | Nhóm ID dạng `Batch1/08`, dùng để lọc ảnh |
| `POST /api/search` | Semantic/Auto và các điều kiện `AND` trên cùng ảnh |
| `POST /api/similarity-search` | Tìm ảnh tương tự theo ID trong contract cũ |
| `GET /api/frame-info` | Thông tin và URL ảnh gốc |
| `GET /api/surrounding-frames` | Ảnh có hậu tố gần nhất khi sắp xếp số trong cùng nhóm, không khẳng định thời gian |
| `POST /api/search/fusion` | Kết hợp các nhánh semantic; không có OCR/ASR |
| `POST /api/search/color` | Tìm theo 25 ô màu trên ảnh thật; tự tạo cache màu, không cần index embedding |
| `POST /api/search/multimodal` | Kết hợp mô tả và ảnh đính kèm bằng cùng encoder; tối đa 8 ảnh, 8 MB/ảnh |

Ví dụ `08_1002.jpg` trong `Batch1` được ánh xạ thành `video_id: "Batch1/08"`, `frame_id: 1002` để UI cũ nhận dạng; đây chỉ là **ID**, không xác minh ảnh thuộc video hoặc vị trí thời gian nào. `timestamp` để `null`, URL video/map để trống. Tên file gốc và `image_id` vẫn được giữ.

Temporal/`THEN`, OCR, ASR và rerank VLM chưa được hỗ trợ bởi luồng ảnh này; các yêu cầu tương ứng trả lỗi 501 rõ ràng. Các nút vẫn hiện trong frontend gốc. Tìm theo màu là so khớp màu chủ đạo từng ô; tìm multimodal là phối hợp vector, không phải VLM xác minh hành động.

### Đăng nhập DRES

`POST /api/dres/login` đã được bật cho `https://dres.2hbread.com`. Địa chỉ và tên tài khoản mặc định đặt trong `backend/configs/dres.json`; mật khẩu không được lưu vào mã nguồn hoặc bản build. Launcher `-Mode build` / `-Mode frontend` truyền các mặc định này cho giao diện cũ, không sửa `.env`.

Mở **Settings → DRES Submission**, kiểm tra DRES URL và Team ID, nhập mật khẩu rồi bấm **Login DRES**. Backend trả session theo contract cũ và chọn evaluation có trạng thái ACTIVE nếu có. Session ở bộ nhớ giao diện, tải lại trang cần đăng nhập lại. Có thể dán cả URL `/evaluation/list`; backend tự lấy địa chỉ gốc.

Đăng nhập website DRES trong trình duyệt và đăng nhập qua ứng dụng là hai session riêng. Mật khẩu chỉ nhập ở Settings, không được ghi vào file cấu hình hoặc bản build.

### Nộp ảnh hoặc câu trả lời lên DRES

1. Đăng nhập DRES trong Settings; giữ God Mode tắt để nộp trực tiếp tới máy chủ đã cấu hình.
2. Tìm ảnh, bấm **Queue** để đưa vào hàng đợi. Chọn đúng một ảnh bằng nút radio nếu có nhiều ảnh.
3. Bấm **Kiểm tra payload DRES** để xem tên media, task và JSON thực tế. Bước này không gửi đáp án.
4. Bấm **Submit tên_ảnh.jpg** để nộp ảnh được chọn; nút Submit trên thẻ kết quả cũng nộp đúng ảnh đó.

Backend đối chiếu `image_id` với catalog local và đọc evaluation ACTIVE/current task. Không sử dụng `frame_idx`, timestamp hoặc nhóm `Batch1/08` làm tên media.

Trong cửa sổ phóng to ảnh, để trống ô câu trả lời để nộp KIS; nhập câu trả lời để nộp QA. Task đang chạy trên DRES phải khớp với chế độ được chọn. Theo hướng dẫn Castle QA, payload QA chỉ gồm `{"text": "<câu trả lời>"}`; không gửi tên ảnh hay thông tin nhóm ảnh kèm theo.

Theo `DRES_HuongDan_Castle5000.pdf` của BTC (mục 2 và 7), tên ảnh trên DRES lấy theo cột `imageID` trong metadata: bỏ đuôi `.jpg` và thêm tiền tố **`day1_Kitchen_`**. Collection luôn là **`castle5000`**. Vì vậy `09_1573.jpg` phải nộp thành `day1_Kitchen_09_1573`; nộp `09_1573` hoặc `09_1573.jpg` sẽ gây lỗi “Could not find media item”. Tiền tố chỉ được thêm một lần nếu tên ảnh đã có sẵn.

Cấu hình trong `backend/configs/dres.json`:

```json
{
  "base_url": "https://dres.2hbread.com",
  "username": "DSReborn_NguyenHien",
  "metadata_mode": "participant",
  "media_name_format": "stem",
  "media_name_prefix": "day1_Kitchen_",
  "collection_name": "castle5000"
}
```

Không lưu mật khẩu hoặc session vào file này. Thay đổi lần này chỉ ở backend: dừng server cũ bằng **Ctrl+C** trong terminal đang chạy rồi chạy lại `.\backend\run.ps1 -Mode serve` từ `dsreborn`. Không cần tạo lại index hoặc build frontend. Launcher sẽ giữ nguyên server đang chạy nếu cổng 8000 đã được backend chiếm, nên cần dừng server cũ trước khi khởi động lại.

Preview kiểm tra đăng nhập/task và JSON, nhưng không xác nhận ảnh tồn tại trong catalog DRES khi dùng tài khoản PARTICIPANT; điều đó được server xác thực khi nhận submission. API collection chỉ dành cho ADMIN. Tùy chọn `metadata_mode: "admin"` dành cho tài khoản có quyền đọc collection; tài khoản thi dùng `participant` với quy tắc tên và collection do BTC công bố ở trên.

`POST /api/dres/submit/preview` chỉ đọc metadata và trả payload; `POST /api/dres/submit` gửi một ảnh KIS với JSON theo hướng dẫn Castle5000:

```json
{
  "answerSets": [{
    "answers": [{
      "mediaItemName": "day1_Kitchen_09_1573",
      "mediaItemCollectionName": "castle5000"
    }]
  }]
}
```

Không cần `taskId` hoặc `taskName`: DRES gắn đáp án vào task đang chạy. Payload ảnh không có `start/end` hay timestamp video. API nộp thật là `POST https://dres.2hbread.com/api/v2/submit/<EVALUATION_ID>?session=<SESSION_ID>`. Các phép preview và kiểm thử phần mềm không chứng minh một bài đã được máy chủ chấm thành công. Sau khi preview đúng tên và collection, chỉ bấm Submit cho ảnh bạn chọn làm đáp án; không nộp thử nhiều định dạng trong task đang thi vì mỗi bài sai bị phạt điểm.

Kết quả phân biệt correct/wrong/pending/rejected/error. HTTP 412 là bị bộ lọc từ chối (ví dụ trùng đáp án), không tự coi là Wrong. Khi timeout sau POST, kết quả là unknown và không tự gửi lại; kiểm tra lịch sử DRES trước khi bấm Submit lần nữa. Request có `request_id` được chống gửi trùng trong 5 phút tại tiến trình backend; cơ chế này không phải lưu trữ bền vững qua restart.

API ảnh phục vụ kiểm tra và quản lý index:

| Phương thức | Endpoint | Nội dung |
| --- | --- | --- |
| `GET` | `/api/status` | Số ảnh, batch, model/device, sẵn sàng index, tiến độ và lỗi |
| `GET` | `/api/images?batch=Batch1&offset=0&limit=60` | Duyệt ảnh; bỏ `batch` để duyệt tất cả |
| `GET` | `/api/image/Batch1/08_1162.jpg` | Trả ảnh gốc theo ID đã được catalog phát hiện |
| `POST` | `/api/index/build` | Tạo/cập nhật index nền; body `{"rebuild": false}` dùng lại cache |
| `POST` | `/api/search` | Tìm mô tả; nhận body của frontend gốc và phản hồi theo contract tương thích |
| `POST` | `/api/similar` | Tìm tương tự bằng `image_id` đã có trong index |

`POST /api/index/build` trả 202. Theo dõi `build.state` (`idle`, `running`, `complete`, `failed`), `processed`, `total`, `message` qua `/api/status`. Không có index phù hợp thì tìm trả 503 kèm hướng dẫn cập nhật.

Tìm trực tiếp bằng CLI từ thư mục `backend`:

```powershell
..\env\Scripts\python.exe -m src.image_retrieval.cli search "Người mặc áo xanh đang cầm bát" --top-k 20 --batch Batch1
```

Thêm `--no-regions` để chỉ dùng toàn ảnh. `top-k` từ 1 đến 500. Response có ảnh gốc, ID, tên file, điểm và vùng khớp; mô tả quá dài có thể bị cắt theo giới hạn token và có `warnings` trong API. Không giả định frontend gốc hiển thị mọi trường bổ sung của backend.

## Kiểm thử và giới hạn

Từ thư mục `backend`:

```powershell
..\env\Scripts\python.exe -m unittest discover -s tests -p "test_image*.py" -v
```

54 kiểm thử backend đã đạt, bao gồm submit ảnh cho tài khoản PARTICIPANT, chống gửi trùng, preview không nộp thật, phân loại verdict, và các chức năng tìm ảnh/cache. Frontend có `npm run test:submission` kiểm tra hồi quy lỗi `frame_idx=0` và không đưa timestamp vào đáp án ảnh. Đã đo tìm kiếm với mô hình thật/index đầy đủ 5.000 ảnh trên T1200.

Để đánh giá chất lượng, chuẩn bị truy vấn tiếng Việt có đáp án rồi đo Recall@10/Recall@100. Hiện đã có index 5.000 ảnh; các phép đo tốc độ không khẳng định chất lượng retrieval. Một ảnh tĩnh có thể không phân biệt chắc chắn các hành động như bắt đầu rửa, vừa đặt xuống hoặc chuẩn bị cầm.

## Tối ưu latency

`preload_model: true` trong `configs/images.json` nạp model và làm nóng CUDA trước khi server sẵn sàng. Khởi động vẫn mất vài giây nhưng truy vấn đầu không còn phải trả thêm thời gian tải model. Không cần tạo lại index vì thay đổi này.

Xếp hạng dùng tích ma trận chính xác trên 25.000 vector (5 vùng × 5.000 ảnh), gộp điểm bằng NumPy và chỉ dựng metadata cho top-k. Cache tối đa 256 embedding câu truy vấn; đổi bộ lọc/top-k vẫn tính lại kết quả. Cache thumbnail nằm trong `artifacts/image_search/thumbnails` và tách theo file/thời gian sửa/size.

Đo thử trên máy này: xếp hạng từ khoảng 100 ms xuống 3 ms, truy vấn mới sau warmup từ 154–158 ms xuống khoảng 46 ms, query lặp lại khoảng 3–4 ms. Đây là thời gian backend; tổng thời gian trình duyệt còn gồm mạng, thumbnail và render. Số liệu có thể thay đổi theo độ dài query, số mệnh đề AND và tải máy.

Mặc định `main:app` chạy backend ảnh mới. Entry point `src.api.main:app` cũng là wrapper của backend ảnh mới để tương thích lệnh khởi chạy trước đây. Bootstrap video cũ được giữ tại `src.api.video_main:app`; các cấu hình/phụ thuộc riêng của hệ thống video cũ không nằm trong luồng tối giản này.

