---

### 2. File `TECHNICAL_DOCS.md`

```markdown
# Tài liệu kỹ thuật — Vietnamese OCR + Split Extractors

## 1. Kiến trúc tổng thể

Hệ thống gồm 4 module chính:

- `pipeline.py`: Xử lý đầu vào (ảnh PNG/JPG/WEBP/BMP/TIFF hoặc PDF), phát hiện vùng chữ bằng PaddleOCR `TextDetection`, sắp xếp khung chữ theo dòng tự nhiên (`order_boxes`), cắt vùng chữ có padding (`crop_polygon`), và nhận diện chữ tiếng Việt bằng VietOCR `Predictor`.
- `extract_rule.py`: Bộ trích xuất không dùng LLM (`extract_without_llm`), nhận diện loại giấy tờ (`cccd`, `gpkd`, `general`) và bóc tách các trường cốt lõi bằng chuẩn hóa dấu tiếng Việt, mẫu regex và logic nối dòng.
- `extract_llm.py`: Bộ trích xuất dùng LLM (`extract_with_llm`), định nghĩa schema bằng Pydantic v2 (`CCCDSchema`, `GPKDSchema`, `GeneralDocumentSchema`, `AutoExtractionEnvelope`), gửi yêu cầu tới Ollama `/api/chat` kèm JSON Schema và xác thực đầu ra bằng `model_validate_json`.
- `api.py`: Cung cấp giao diện web tích hợp, endpoint `/health`, `/ocr`, `/extract/llm`, `/extract/rule`, và cơ chế cache session OCR trong RAM (`_ocr_store`) theo TTL và giới hạn số bản ghi.

## 2. Luồng dữ liệu và quản lý session OCR

1. Client gọi `POST /ocr` với file (`UploadFile`) và các tham số tùy chọn (`det_model`, `viet_weights`, `det_min_width`, `pad`, `auto_escalate`).
2. `api.py` lưu file tạm, gọi `ocr_pipeline.run_file_with_metrics(...)`, xóa file tạm trong `finally`, tạo `ocr_id` (UUIDv4) và lưu `ocr_payload` vào `_ocr_store` kèm `created_at`.
3. Khi gọi `POST /extract/llm` hoặc `POST /extract/rule`, server ưu tiên giá trị truyền trực tiếp trong request (`ocr_text`, `lines`), nếu không có thì tra cứu theo `ocr_id` qua `_get_ocr_session(req.ocr_id)`. Nhờ đó người dùng có thể thử nghiệm nhiều cấu hình trích xuất trên cùng một `ocr_id` mà không gọi lại `/ocr`.

## 3. Đặc tả API

### `GET /health`
Trả về trạng thái pipeline OCR, danh sách model hỗ trợ, trạng thái kết nối Ollama và danh sách model Ollama hiện có.

### `POST /ocr`
- **Content-Type:** `multipart/form-data`
- **Form fields:**
  - `file` (bắt buộc): Ảnh hoặc `.pdf`.
  - `det_model` (tùy chọn): `PP-OCRv4_mobile_det` | `PP-OCRv4_server_det`.
  - `viet_weights` (tùy chọn): `vgg_transformer` | `vgg_seq2seq`.
  - `det_min_width` (tùy chọn): `0..5000`.
  - `pad` (tùy chọn): `0..50`.
  - `auto_escalate` (tùy chọn): `true` | `false`.
- **Response:** `ocr_id`, `filename`, `is_pdf`, `page_count`, `models`, `elapsed_ms`, `timing`, `line_count`, `full_text`, `pages`, `lines`.

### `POST /extract/llm` & `POST /extract/rule`
- **Content-Type:** `application/json`
- **Body (`ExtractRequest`):**
  ```json
  {
    "ocr_id": "uuid-from-ocr",
    "ocr_text": null,
    "lines": null,
    "schema_type": "auto",
    "llm_model": "qwen3:8b"
  }
