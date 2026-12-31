# DS Reborn — tìm kiếm ảnh tĩnh

Ứng dụng tìm ảnh trong các thư mục `data/Batch*/` bằng mô tả tiếng Việt, ảnh tham chiếu hoặc màu sắc. Backend dùng SigLIP2 để tạo embedding cho ảnh và câu truy vấn; frontend React hiển thị kết quả, cho xem ảnh lớn và hỗ trợ nộp đáp án KIS lên DRES.

Luồng chạy mặc định hiện tại xử lý **ảnh tĩnh**, không xử lý video. Các mô-đun trích keyframe, OCR, ASR và video retrieval cũ vẫn còn trong `backend/`, nhưng không tham gia vào API ảnh đang chạy qua `backend/main.py`.

## Dữ liệu và cấu trúc chính

```text
dsreborn/
├── backend/
│   ├── configs/images.json       # model, dữ liệu và index ảnh
│   ├── configs/dres.json         # địa chỉ DRES và quy tắc tên media
│   ├── src/image_retrieval/      # catalog, encoder, index, API, DRES
│   ├── requirements-image-search.txt
│   └── run.ps1                  # doctor, index, build, serve, dev, test
├── frontend/                    # React + Vite
├── data/Batch1/*.jpg            # ảnh đầu vào (đặt tại máy; không có trong Git)
├── data/Batch2/*.jpg
├── data/Batch3/*.jpg
├── models/                      # checkpoint tải về (tạo tự động)
└── artifacts/image_search/      # embedding cache, index, thumbnail (tạo tự động)
```

Đặt ảnh JPG/JPEG/PNG/WebP trong `data/Batch*/`. Catalog quét đệ quy dưới `data/`; mỗi ảnh có ID là đường dẫn tương đối, ví dụ `Batch1/08_1162.jpg`. Thư mục `data/`, checkpoint trong `models/` và index trong `artifacts/` được `.gitignore` loại khỏi repository. Sau khi clone, cần tự chuẩn bị bộ ảnh trước khi tạo index.

## Cài đặt

Các lệnh bên dưới chạy trong **PowerShell tại thư mục gốc `dsreborn`**. Cần Python, Node.js/npm và kết nối mạng trong lần đầu tải checkpoint SigLIP2. Backend có thể chạy trên CPU; nếu muốn dùng GPU NVIDIA, cài bản PyTorch phù hợp với máy theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/).

```powershell
python -m venv env
.\env\Scripts\python.exe -m pip install -r backend\requirements-image-search.txt
npm ci --prefix frontend
```

`env/` và `frontend/node_modules/` là thư mục cài đặt cục bộ, không cần đưa lên Git. Cấu hình mặc định ở `backend/configs/images.json`; `data_root`, `index_root` và `cache_root` được tính tương đối từ gốc dự án.

## Chạy ứng dụng

```powershell
.\backend\run.ps1 -Mode doctor  # kiểm tra ảnh, PyTorch và CUDA; không tải model
.\backend\run.ps1 -Mode index   # tạo hoặc cập nhật index; tải model nếu cần
.\backend\run.ps1 -Mode build   # build frontend với API cục bộ
.\backend\run.ps1 -Mode serve   # API + frontend tại http://127.0.0.1:8000
```

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000). Tài liệu API ở [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs); trạng thái dữ liệu và index ở `/api/status`.

Lần tạo index đầu tiên có thể mất thời gian. Lệnh `index` lưu embedding theo từng ảnh và dùng lại cache khi chạy tiếp. Sau khi thêm, xóa hoặc sửa ảnh, dừng server, chạy lại `index`, rồi khởi động lại `serve` để nạp index mới. Chỉ dùng `-Rebuild` khi cần tính lại toàn bộ embedding:

```powershell
.\backend\run.ps1 -Mode index -Rebuild
```

Để phát triển giao diện, mở hai terminal từ gốc dự án:

```powershell
# Terminal 1: API có tự nạp lại khi sửa backend
.\backend\run.ps1 -Mode dev

# Terminal 2: Vite tại http://localhost:5173
.\backend\run.ps1 -Mode frontend
```

Launcher đặt `VITE_API_BASE_URL` cho tiến trình build/Vite và đọc mặc định DRES từ `backend/configs/dres.json`; không cần sửa `frontend/.env` để chạy cục bộ. Nếu chạy `npm run dev` trực tiếp trong `frontend/`, tham khảo `frontend/.env.example` và tự đặt URL API phù hợp. Không lưu mật khẩu DRES trong `.env` hay mã nguồn.

## Pipeline tìm kiếm hiện tại

1. **Catalog:** quét ảnh trong `data/`, đọc kích thước và phát hiện ảnh hỏng.
2. **Index:** SigLIP2 tạo vector cho toàn ảnh và, với `region_mode: "grid"`, bốn vùng crop cố định chồng lấn. Đây là các vùng hình học, không phải phát hiện người hoặc vật thể.
3. **Cache và xếp hạng:** embedding được lưu trong `artifacts/image_search/cache/`; index tổng ở `artifacts/image_search/index.npz`. Vector được chuẩn hóa, so khớp cosine bằng NumPy và gộp điểm các vùng về ảnh gốc.
4. **API/UI:** mô tả tiếng Việt được mã hóa bằng cùng checkpoint với ảnh. Giao diện hỗ trợ Semantic, Auto, Fusion (các nhánh semantic), tìm ảnh tương tự, tìm bằng ảnh đính kèm và lưới màu 5 × 5. Có thể kết hợp điều kiện trên cùng ảnh bằng `AND`.

5. **Đặc trưng bổ sung (tùy chọn):** `.\backend\run.ps1 -Mode features` đếm người (detector torchvision nhẹ, chạy được trên CPU), trích màu chủ đạo/histogram từ pixel và phân cụm khung cảnh/vị trí. Kết quả lưu riêng trong `artifacts/image_search/features/`, không thay embedding SigLIP2. Xem [mục đặc trưng trong hướng dẫn backend](backend/README.md#đặc-trưng-người-màu-sắc-và-cụm-cảnh).

Pipeline ảnh hiện tại không có thứ tự thời gian, FPS hay timestamp video. `Temporal`/`THEN`, OCR, ASR và rerank VLM chưa được hỗ trợ trong luồng này. Các trường `video_id`/`frame_id` trong API chỉ là định danh tương thích với giao diện; chúng không xác nhận ảnh thuộc một video hoặc thời điểm nào.

`backend/configs/images.json` mặc định dùng `google/siglip2-base-patch16-224`, `device: "auto"` và `region_mode: "grid"`. Có thể dùng file cấu hình khác qua biến môi trường `IMAGE_SEARCH_CONFIG` hoặc tùy chọn `--config` của CLI. Xem [hướng dẫn backend](backend/README.md) để biết các khóa cấu hình, endpoint và giới hạn chi tiết.

## DRES và kiểm thử

Đăng nhập DRES trong **Settings → DRES Submission** của giao diện, nhập mật khẩu tại đó, chọn ảnh rồi kiểm tra payload trước khi nộp. Backend lấy quy tắc tên media và collection từ `backend/configs/dres.json`; không lưu mật khẩu hay session trong file này. Xem [hướng dẫn DRES](backend/README.md#đăng-nhập-dres) trước khi nộp đáp án thật.

```powershell
.\backend\run.ps1 -Mode test
npm run test:submission --prefix frontend
```

Kiểm thử backend dùng encoder giả, không cần tải checkpoint và không đo chất lượng tìm kiếm. Có thể thử truy vấn trực tiếp qua CLI sau khi index đã sẵn sàng:

```powershell
cd backend
..\env\Scripts\python.exe -m src.image_retrieval.cli search "Người mặc áo xanh đang cầm bát" --top-k 20 --batch Batch1
```

Tài liệu [PIPELINE_GUIDE.md](backend/PIPELINE_GUIDE.md) mô tả luồng video/keyframe AIC/CAM cũ để tham khảo; các lệnh trong đó không phải cách khởi chạy mặc định cho bộ ảnh `Batch*` hiện tại.
