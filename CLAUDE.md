# CLAUDE.md — hướng dẫn lâu dài cho DS Reborn

Đọc toàn bộ file này (và mọi `CLAUDE.md`/`AGENTS.md` trong thư mục con liên quan) **trước khi** xem hoặc sửa code. Khi cập nhật file này, giữ các hướng dẫn cũ còn đúng; chỉ bổ sung/chỉnh sửa có lý do, không xóa tùy tiện.

## Mục tiêu hiện tại

- Hệ thống tìm kiếm **ảnh tĩnh** cho cuộc thi Castle5000 (DRES, task KIS và QA). Dữ liệu: `data/Batch1..3/*.jpg`, khoảng 5.000 ảnh từ **một camera tĩnh trong bếp** (`HH_frame.jpg`, tiền tố là giờ, không phải video ID đã xác minh).
- Embedding ngữ nghĩa: **SigLIP 2** (`google/siglip2-base-patch16-224`, revision ghim trong `backend/configs/images.json`). Không thay bằng Qwen/VLM hoặc model lớn hơn để lấy số người hay màu.
- Đặc trưng bổ sung (module `backend/src/image_retrieval/features/`): đếm người (detector torchvision nhẹ, CPU), màu chủ đạo + histogram từ pixel, phân cụm cảnh/vị trí, điểm tương tự tổng hợp có trọng số. Các thành phần lưu tách riêng, có thể kiểm tra độc lập.
- Thuộc tính từng người (task `persons`, `features/attributes.py`): loại áo, hoa văn, màu áo, hành động bằng **SigLIP 2 zero-shot** trên crop người (không thêm model); crop người cũng là vùng bổ sung trong tìm kiếm văn bản.
- Reasoning LLM (`src/image_retrieval/reasoning.py`): chỉ gửi câu truy vấn chữ để sinh sub-query + gợi ý; tùy chọn, có cache, lỗi thì tự lùi về tìm thường. Claude dùng SDK `anthropic` và khóa từ biến môi trường `ANTHROPIC_API_KEY` (không ghi vào file); Gemini qua REST với khóa `GEMINI_API_KEY` (provider mặc định hiện tại); hoặc Ollama cục bộ.

## Quy ước quan trọng

- Luồng mặc định: `backend/main.py` → `src/image_retrieval/api.py`. Các mô-đun video/keyframe/OCR/ASR cũ trong `backend/` **không** tham gia luồng ảnh.
- `image_id` = đường dẫn tương đối dưới `data/` (vd. `Batch1/08_1162.jpg`). Không đổi tên ảnh. `video_id`/`frame_id` chỉ là định danh tương thích frontend cũ, không phải thời gian video.
- Tên media DRES: `day1_Kitchen_` + stem (cấu hình ở `backend/configs/dres.json`). Không lưu mật khẩu/session DRES vào file.
- Giữ tương thích API hiện có: thêm trường tùy chọn với mặc định cũ, không đổi nghĩa trường cũ. Truy vấn phải chạy được khi chưa có metadata mới.
- Không xóa/ghi đè embedding (`artifacts/image_search/index.npz`, `cache/`) ngoài phạm vi cần thiết. Đặc trưng mới nằm riêng trong `artifacts/image_search/features/`.
- Kết quả chưa xử lý/lỗi phải ghi rõ trạng thái (`not_processed`, `error`), **không** biến thành 0.
- Số người: lọc box trùng được áp dụng khi đọc (không cần chạy lại detector). Đổi detector/`min_size`/`store_min_confidence` thì phải chạy lại `-Only people,persons`. Đánh giá bằng `cli people-eval <csv>` trước khi đổi ngưỡng.
- Gợi ý từ LLM chỉ cộng điểm nhẹ, không lọc bỏ ảnh; bộ lọc cứng chỉ áp dụng khi người dùng chọn rõ.
- Xếp hạng lại theo từng người (`features/query_people.py`, `persons.person_rerank`): mỗi người được mô tả trong câu ghép với một người khác nhau đã phát hiện (crop SigLIP + thuộc tính + vùng bếp), kèm độ khớp số người. Vùng bếp (`DEFAULT_ZONES`) hiệu chỉnh cho camera Castle5000 1280x720. Trước khi đổi trọng số/quy tắc, chạy `backend/evaluation/eval_kis.py` và so số liệu (top 5 hiện tại: 30% trên 27 câu).
- Nhãn hành động: prompt nhiều cách diễn đạt + chia tần suất nhãn + ưu tiên vùng bếp (`ACTION_ZONE_PRIORS`, `persons.action_zone_weight`), 59% top-1 trên 134 người gán tay (trước 42%). Chữ ký cache crop dùng `LEGACY_ACTIONS` để đổi prompt hành động không bắt encode lại crop; sau khi đổi chỉ chạy `-Only persons`. Hiện 60% top-1, 61% khi tính cả `action_multi`. Màu áo: SigLIP là nguồn chính, pixel chỉ tính khi khớp top-3 SigLIP.
- Mô tả hành động bằng VLM (`features/captions.py`, Qwen2.5-VL 3B qua Ollama, `run.ps1 -Mode captions`): chỉ dùng cho mô tả hành động tự do, cộng điểm mềm; số người/màu vẫn lấy từ detector + SigLIP. Đã chạy xong 2.185/2.187 ảnh có 1–3 người (01/12/2026). `search_weight` mặc định 0.2 theo `eval_kis --caption-weight`: 0 → top5 26%, 0.1–0.2 → 30% (MRR 0.145 → 0.188, hành động 0/7 → 1/7), 0.5 → 22%. Tốc độ ~20 s/ảnh trên T1200; chạy song song nhiều Ollama được (file `.claim` trong cache, `--ollama-url`, `--num-gpu 0 --num-thread 4` cho luồng CPU, `--no-merge` rồi `--merge-only`). Ollama phụ phải `num_gpu 0`, nếu không nó dùng GPU qua Vulkan dù đặt `CUDA_VISIBLE_DEVICES=-1`.
- Không chạy `npm run build` trực tiếp (dùng `.env` trỏ server từ xa); luôn build bằng `.\backend\run.ps1 -Mode build`.
- Tên màu dùng bảng 11 màu của `src/color_retrieval/palette.py` (`COLOR_NAMES`).
- Không có GPS/metadata vị trí thì cụm chỉ là “cụm khung cảnh ước lượng từ hình ảnh”; không khẳng định địa điểm thật, không tự tạo GPS. Không gộp ảnh chỉ vì cùng loại cảnh hoặc SigLIP gần nhau.
- Khi ghép nhiều tín hiệu thành một điểm: chuẩn hóa từng thành phần về [0, 1] và dùng trọng số cấu hình được; không nối thô các giá trị khác thang đo.
- Ghi file index/cache theo kiểu atomic (ghi tạm rồi `replace`), như `service.atomic_npz`.
- Thông báo cho người dùng và tài liệu viết bằng tiếng Việt.

## Cấu hình và chạy (PowerShell tại thư mục gốc `dsreborn`)

```powershell
.\backend\run.ps1 -Mode doctor    # kiểm tra ảnh, PyTorch, CUDA; không tải model
.\backend\run.ps1 -Mode index     # embedding SigLIP 2 (cache theo ảnh)
.\backend\run.ps1 -Mode features  # đếm người, thuộc tính người, màu, phân cụm (cache theo ảnh)
.\backend\run.ps1 -Mode build     # build frontend
.\backend\run.ps1 -Mode serve     # API + UI tại http://127.0.0.1:8000
.\backend\run.ps1 -Mode test      # kiểm thử bằng encoder/detector giả, không tải model
```

- Cấu hình chính: `backend/configs/images.json` (hoặc `IMAGE_SEARCH_CONFIG` / `--config`). Mục `features` điều khiển bật/tắt, ngưỡng, số màu, batch size, trọng số. Chi tiết: `backend/README.md` mục “Đặc trưng người, màu sắc và cụm cảnh”.
- Python dùng `env\Scripts\python.exe`; chạy module từ thư mục `backend` (`python -m src.image_retrieval.cli ...`).

## Giới hạn tài nguyên cần nhớ

- Phải chạy được trên **CPU**; GPU (CUDA) chỉ để tăng tốc. Máy dev có GPU T1200 4 GB, không giả định có GPU.
- Chỉ nạp model khi tác vụ cần (server không nạp detector; detector chỉ nạp khi có ảnh chưa có cache người).
- Xử lý theo batch nhỏ, batch size cấu hình được.
- Không âm thầm thêm dependency hoặc model lớn. Detector người mặc định: torchvision `fasterrcnn_mobilenet_v3_large_fpn` (~74 MB weights, tải về `models/torch/` khi chạy `features` lần đầu); tùy chọn nhẹ hơn `ssdlite320_mobilenet_v3_large` (~13 MB). Không cần package mới ngoài `torchvision`.
- Không push/mở PR nếu người dùng chưa yêu cầu.
