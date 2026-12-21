# Web Chẩn đoán Tổn thương Da (Local AI)

Ứng dụng web chạy cục bộ (offline sau lần tải đầu) phục vụ phân loại 4 lớp tổn thương da: **Chickenpox (Thủy đậu)**, **Measles (Sởi)**, **Monkeypox (Đậu mùa khỉ)** và **Normal (Da bình thường)**.

Pipeline hoạt động theo 2 giai đoạn nối tiếp:

1. **Phân đoạn Hybrid:** Double CBAM CNN (`best_skin_model.keras`) → Grad-CAM (`gradcam_target_out`) → Lọc da & CIE Lab (nhánh Sởi) hoặc đa Bounding Box + `MobileSAM` (nhánh Thủy đậu / Đậu mùa khỉ).

2. **Trích xuất đặc trưng & phân loại:** Ghép **4343 đặc trưng** (Color Histogram 512 + GLCM 6 + LBP 10 + HOG 1764 + Morphology 3 + ResNet50 2048) → `StandardScaler` → `PCA` (514 chiều) → `SVM`.

## Bộ dữ liệu huấn luyện

Mô hình được huấn luyện từ bộ dữ liệu công khai trên Kaggle:
* **Nguồn:** [Infectious Skin Disease Dataset (Kaggle)](https://www.kaggle.com/datasets/gupiii/infectious-skin-disease-dataset)

## Tải các file mô hình (Models)

Do dung lượng lớn, các file mô hình tự huấn luyện không được đẩy trực tiếp lên GitHub mà được lưu trữ trên **Google Drive riêng**:
* `best_skin_model.keras`
* `pca.pkl`
* `scaler.pkl`
* `svm_model.pkl`

> **Liên hệ nhận model:** Nếu bạn cần sử dụng ứng dụng, vui lòng **liên hệ trực tiếp với tác giả (chủ repository)** để được cấp quyền truy cập và tải 4 file mô hình nói trên. Sau khi tải về, hãy đặt chúng vào đúng thư mục `models/` của dự án. *(Riêng file `mobile_sam.pt` sẽ được tải tự động theo hướng dẫn ở Mục 4.)*

## 1. Cấu trúc thư mục

Đảm bảo thư mục dự án được sắp xếp đúng như sau:

```text
skin_diagnosis_web/
├── models/
│   ├── best_skin_model.keras   # Mô hình Double CBAM CNN + Grad-CAM (từ Google Drive)
│   ├── mobile_sam.pt           # Trọng số pretrained MobileSAM (~40,7 MB)
│   ├── pca.pkl                 # Giảm chiều 4343 -> 514 (từ Google Drive)
│   ├── scaler.pkl              # Chuẩn hóa đặc trưng đầu vào (từ Google Drive)
│   └── svm_model.pkl           # Bộ phân loại SVM cuối cùng (từ Google Drive)
├── static/
│   └── index.html              # Giao diện web offline
├── app.py                      # FastAPI server
├── pipeline.py                 # Logic nạp model & suy luận
├── requirements.txt            # Danh sách thư viện
└── README.md
```

## 2. Yêu cầu hệ thống

* **Python:** Khuyến nghị Python `3.10` – `3.12` (nếu dùng Python `3.14` trên Windows, xem ghi chú vá lớp `Lambda` ở Mục 7).

* **Phần cứng:** Không bắt buộc GPU NVIDIA — hệ thống tự động chuyển sang chạy trên **CPU**.

* **Kết nối mạng:** Chỉ cần mạng ở **lần chạy đầu tiên** để tải trọng số pretrained `mobile_sam.pt` và `ResNet50`. Sau đó toàn bộ ứng dụng chạy offline.

## 3. Cài đặt môi trường (Windows PowerShell)

Mở PowerShell tại thư mục `skin_diagnosis_web/` và chạy lần lượt các lệnh sau:

```powershell
# 1. Tạo môi trường ảo
python -m venv .venv

# 2. Cài PyTorch bản thuần CPU (tiết kiệm >2 GB so với bản kèm CUDA)
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Cài các thư viện còn lại
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Nếu dùng macOS/Linux, thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`.)*

## 4. Tải file `mobile_sam.pt`

Nếu trong thư mục `models/` chưa có `mobile_sam.pt`, chạy lệnh sau (cần có mạng) để tải tự động và chuyển thẳng vào `models/`:

```powershell
.\.venv\Scripts\python.exe -c "import os, shutil; from ultralytics import SAM; SAM('mobile_sam.pt'); shutil.move('mobile_sam.pt', r'models\mobile_sam.pt') if os.path.exists('mobile_sam.pt') else None"
```

Kiểm tra lại thư mục `models/` bằng lệnh `dir models` để đảm bảo có đủ 5 file (4 file nhận từ tác giả + `mobile_sam.pt`).

## 5. Khởi chạy Web Server

```powershell
.\.venv\Scripts\python.exe app.py
```

Khi terminal hiển thị:

```text
✅ Nạp toàn bộ mô hình thành công!
   - Thiết bị PyTorch/SAM : cpu
   - Scaler yêu cầu       : 4343 chiều
   - Sau PCA              : 514 chiều
   - SVM classes          : ['Chickenpox', 'Measles', 'Monkeypox', 'Normal']
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Mở trình duyệt và truy cập: **`http://127.0.0.1:8000`**

*(Nếu mở lần đầu trước khi server lên xong, nhấn `Ctrl + F5` để tải lại trang.)*

Góc phải trên cùng của giao diện sẽ hiện chấm xanh: **`Sẵn sàng • CPU • 4343→514 chiều`**.

## 6. Kiểm tra API nhanh (Tùy chọn)

Mở một cửa sổ PowerShell khác trong lúc server đang chạy:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

Kết quả trả về `status : ready`, `device : cpu`, `expected_features : 4343`, `pca_components : 514`.

> **Lưu ý:** Hệ thống chỉ phục vụ mục đích học tập, nghiên cứu và tham khảo thị giác máy tính; không thay thế chẩn đoán hoặc chỉ định của bác sĩ.