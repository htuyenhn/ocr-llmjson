# Vietnamese OCR + Split Extractors (Rule / LLM)

Hệ thống tách biệt quy trình nhận diện chữ tiếng Việt và trích xuất thông tin có cấu trúc (JSON) thành **3 phần độc lập** qua FastAPI + Web UI:

1. **Phần 1 — OCR (`POST /ocr`):** Chạy PaddleOCR (`TextDetection`) + VietOCR (`Predictor`) một lần, lưu kết quả vào bộ nhớ tạm kèm `ocr_id` (có TTL), trả về `full_text`, `lines`, `pages`, và thống kê thời gian xử lý.
2. **Phần 2 — Extract LLM (`POST /extract/llm`):** Trích xuất JSON có cấu trúc từ kết quả OCR đã lưu qua Ollama với `format=Schema.model_json_schema()`.
3. **Phần 3 — Extract không dùng LLM (`POST /extract/rule`):** Trích xuất JSON gọn gàng bằng rule + regex từ kết quả OCR đã lưu, tốc độ tính bằng mili-giây và không phụ thuộc LLM.

## Tính năng chính

- **Không OCR lại khi thử nghiệm trích xuất:** Chạy OCR một lần để lấy `ocr_id`, sau đó chuyển đổi giữa chế độ `rule` và `llm`, đổi `schema_type` (`auto`, `cccd`, `gpkd`, `general`) hoặc đổi model Ollama nhiều lần.
- **Hỗ trợ ảnh và PDF:** Tự động render từng trang PDF sang ảnh BGR bằng PyMuPDF (`fitz`) và ghép nền trắng cho ảnh có kênh alpha.
- **Tự động nâng cấp detector (`auto_escalate`):** Khi dùng `PP-OCRv4_mobile_det` mà ảnh nhỏ (`< 600px`) hoặc số box phát hiện ít (`< 8`), có thể tự động thử lại với `PP-OCRv4_server_det`.

## Hướng dẫn cài đặt

### 1. Chuẩn bị môi trường Python

Khuyến nghị Python 3.10 – 3.12 trên Linux / macOS / Windows.

```bash
git clone <repo-url> ocr_extractor_project
cd ocr_extractor_project

python -m venv .venv
source .venv/bin/activate        # Trên Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# Chỉnh sửa các biến nếu cần (ví dụ OLLAMA_BASE_URL, OLLAMA_EXTRACT_MODEL, OCR_DEVICE)

ollama serve
ollama pull qwen3:8b

uvicorn api:app --host 0.0.0.0 --port 8000 --reload
Truy cập giao diện web tại: http://127.0.0.1:8000 và tài liệu Swagger tại http://127.0.0.1:8000/docs

##Dùng .venv với uv
deactivate 2>/dev/null || true
rm -rf .venv
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
python --version

## Dùng CPU
uv pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
uv pip install -r requirements.txt

## Dùng GPU
uv pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
uv pip install -r requirements.txt
