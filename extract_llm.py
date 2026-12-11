import json
import os
import time
import urllib.error
import urllib.request
from typing import Literal
from pydantic import BaseModel, Field

DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_EXTRACT_MODEL", "qwen3:8b")

AVAILABLE_SCHEMA_TYPES = ["auto", "cccd", "gpkd", "general"]


class CCCDSchema(BaseModel):
    so_cccd: str | None = Field(default=None, description="Số CCCD / mã định danh cá nhân (12 chữ số nếu có)")
    ho_ten: str | None = Field(default=None, description="Họ và tên đầy đủ")
    ngay_sinh: str | None = Field(default=None, description="Ngày sinh (định dạng dd/mm/yyyy nếu có)")
    gioi_tinh: str | None = Field(default=None, description="Giới tính (Nam / Nữ / khác)")
    quoc_tich: str | None = Field(default=None, description="Quốc tịch")
    que_quan: str | None = Field(default=None, description="Quê quán / Nơi đăng ký khai sinh")
    noi_thuong_tru: str | None = Field(default=None, description="Nơi thường trú")
    ngay_het_han: str | None = Field(default=None, description="Có giá trị đến / Ngày hết hạn")


class GPKDSchema(BaseModel):
    ten_doanh_nghiep: str | None = Field(default=None, description="Tên doanh nghiệp / chi nhánh / hộ kinh doanh")
    ma_so_doanh_nghiep: str | None = Field(default=None, description="Mã số doanh nghiệp / mã số thuế / số giấy chứng nhận")
    ngay_cap: str | None = Field(default=None, description="Ngày cấp hoặc ngày đăng ký thay đổi gần nhất")
    dia_chi_tru_so: str | None = Field(default=None, description="Địa chỉ trụ sở chính hoặc địa điểm hoạt động")
    nguoi_dai_dien: str | None = Field(default=None, description="Người đại diện theo pháp luật / người đứng đầu")
    von_dieu_le: str | None = Field(default=None, description="Vốn điều lệ nếu có")


class KeyValueItem(BaseModel):
    key: str = Field(description="Tên trường thông tin")
    value: str | None = Field(default=None, description="Giá trị trích xuất được")


class GeneralDocumentSchema(BaseModel):
    loai_tai_lieu: str | None = Field(default=None, description="Loại giấy tờ hoặc tài liệu nhận diện được")
    tieu_de: str | None = Field(default=None, description="Tiêu đề chính của tài liệu nếu có")
    thong_tin_chinh: list[KeyValueItem] = Field(
        default_factory=list,
        description="Danh sách các cặp trường thông tin quan trọng trích xuất từ văn bản",
    )
    ghi_chu_loi_ocr: list[str] = Field(
        default_factory=list,
        description="Các đoạn mờ, đứt nét hoặc nghi ngờ lỗi OCR không tự suy đoán",
    )


class AutoExtractionEnvelope(BaseModel):
    detected_doc_type: Literal["cccd", "gpkd", "general"] = Field(
        description="Phân loại tài liệu dựa trên nội dung OCR"
    )
    cccd: CCCDSchema | None = Field(default=None, description="Điền khi là CCCD/CMND, ngược lại để null")
    gpkd: GPKDSchema | None = Field(default=None, description="Điền khi là Giấy phép đăng ký kinh doanh / chi nhánh, ngược lại để null")
    general: GeneralDocumentSchema | None = Field(default=None, description="Điền khi là tài liệu khác hoặc bổ sung thông tin tổng quát")


SCHEMA_MAP: dict[str, type[BaseModel]] = {
    "auto": AutoExtractionEnvelope,
    "cccd": CCCDSchema,
    "gpkd": GPKDSchema,
    "general": GeneralDocumentSchema,
}


def list_ollama_models(base_url: str = DEFAULT_OLLAMA_BASE_URL, timeout: float = 5.0) -> list[str]:
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models: list[str] = []
        for item in data.get("models", []):
            name = item.get("name") or item.get("model")
            if name and name not in models:
                models.append(name)
        return models
    except Exception:
        return []


def check_ollama_health(base_url: str = DEFAULT_OLLAMA_BASE_URL, timeout: float = 3.0) -> bool:
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def extract_with_llm(
    ocr_text: str,
    lines: list[dict] | None = None,
    schema_type: str = "auto",
    model: str | None = None,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = 180.0,
) -> dict:
    """Trích xuất JSON có cấu trúc từ kết quả OCR có sẵn qua Ollama."""
    t_start = time.perf_counter()
    eff_schema_type = schema_type if schema_type in SCHEMA_MAP else "auto"
    schema_cls = SCHEMA_MAP[eff_schema_type]
    eff_model = (model or DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL

    effective_text = (ocr_text or "").strip()
    if not effective_text and lines:
        effective_text = "\n".join(
            str(item.get("text", "")).strip()
            for item in lines
            if str(item.get("text", "")).strip()
        )

    if not effective_text:
        return {
            "mode": "llm",
            "schema_type": eff_schema_type,
            "model": eff_model,
            "extract_ms": round((time.perf_counter() - t_start) * 1000, 2),
            "data": None,
            "warning": "Văn bản OCR rỗng, bỏ qua trích xuất LLM.",
        }

    system_prompt = (
        "Bạn là chuyên gia trích xuất thông tin có cấu trúc từ kết quả OCR tài liệu tiếng Việt. "
        "Nguyên tắc bắt buộc:\n"
        "1. Chỉ sử dụng thông tin xuất hiện trong văn bản OCR; tuyệt đối không tự bịa hoặc suy đoán thông tin thiếu.\n"
        "2. Nếu trường không có hoặc OCR bị mờ/đứt nét khó đọc, gán null (hoặc danh sách rỗng nếu phù hợp schema).\n"
        "3. Văn bản OCR có thể bị ngắt dòng hoặc lệch dấu nhẹ do nhận diện từng dòng — hãy ghép ngữ cảnh hợp lý và giữ đúng dữ liệu gốc.\n"
        "4. Chỉ xuất JSON hợp lệ tuân thủ chặt chẽ JSON schema được cung cấp."
    )

    user_prompt = (
        f"Chế độ trích xuất: {eff_schema_type}\n"
        "Hãy trích xuất thông tin thành JSON theo schema:\n"
        f"{json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)}\n\n"
        "Văn bản OCR:\n"
        f"\"\"\"\n{effective_text}\n\"\"\""
    )

    payload = {
        "model": eff_model,
        "stream": False,
        "format": schema_cls.model_json_schema(),
        "options": {
            "temperature": 0,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    chat_url = f"{base_url.rstrip('/')}/api/chat"
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Không kết nối được Ollama tại {base_url}: {exc.reason}") from exc

    raw_content = resp_body.get("message", {}).get("content", "")
    parsed_obj = schema_cls.model_validate_json(raw_content)

    return {
        "mode": "llm",
        "schema_type": eff_schema_type,
        "model": eff_model,
        "extract_ms": round((time.perf_counter() - t_start) * 1000, 2),
        "data": parsed_obj.model_dump(),
    }
