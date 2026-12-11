from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Optional

AVAILABLE_SCHEMA_TYPES: list[str] = [
    "cccd",
    "cccd_front",
    "cccd_back",
    "gpkd",
]

DEFAULT_OLLAMA_BASE_URL: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL: str = os.getenv("CCCD_LLM_MODEL", "qwen3:8b")

_DEFAULT_FRONT_SCHEMA: dict[str, Any] = {
    "so_cccd": None,
    "ho_ten": None,
    "ngay_sinh": None,
    "gioi_tinh": None,
    "quoc_tich": None,
    "que_quan": None,
    "noi_thuong_tru": None,
    "co_gia_tri_den": None,
}

_DEFAULT_BACK_SCHEMA: dict[str, Any] = {
    "dac_diem_nhan_dang": None,
    "ngay_cap": None,
    "mrz": [],
}

_DEFAULT_GPKD_SCHEMA: dict[str, Any] = {
    "ma_so_doanh_nghiep": None,
    "ten_cong_ty": None,
    "ten_tieng_anh": None,
    "ten_viet_tat": None,
    "dia_chi_tru_so": None,
    "von_dieu_le": None,
    "nguoi_dai_dien_phap_luat": None,
    "ngay_cap": None,
    "loai_hinh": None,
}


def normalize_schema_type(schema_type: Optional[str]) -> str:
    val = (schema_type or "cccd").strip().lower()
    mapping = {
        "": "cccd",
        "auto": "cccd",
        "cccd": "cccd",
        "two_parts": "cccd",
        "cccd_two_parts": "cccd",
        "front": "cccd_front",
        "truoc": "cccd_front",
        "mat_truoc": "cccd_front",
        "cccd_front": "cccd_front",
        "back": "cccd_back",
        "sau": "cccd_back",
        "mat_sau": "cccd_back",
        "cccd_back": "cccd_back",
        "gpkd": "gpkd",
        "dkkd": "gpkd",
        "business_license": "gpkd",
        "enterprise": "gpkd",
    }
    normalized = mapping.get(val, val)
    if normalized not in AVAILABLE_SCHEMA_TYPES:
        raise ValueError(
            "schema_type không hợp lệ. Hỗ trợ: cccd, cccd_front, cccd_back, gpkd."
        )
    return normalized


def _item_to_text(item: Any) -> str:
    if item is None:
        return ""
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("text", "line", "value", "content", "label", "ocr_text", "raw_text"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""
    return str(item).strip()


def _normalize_lines(items: Optional[Any]) -> list[str]:
    if not items:
        return []
    if isinstance(items, (str, dict)):
        raw_text = _item_to_text(items)
        return [part.strip() for part in re.split(r"[\r\n]+", raw_text) if part and part.strip()]
    result: list[str] = []
    for item in items:
        text = _item_to_text(item)
        if text:
            result.extend(part.strip() for part in re.split(r"[\r\n]+", text) if part and part.strip())
    return result


def check_ollama_health(base_url: Optional[str] = None, timeout: float = 3.0) -> bool:
    url = (base_url or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    try:
        req = urllib.request.Request(f"{url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, ValueError):
        return False


def list_ollama_models(base_url: Optional[str] = None, timeout: float = 5.0) -> list[str]:
    url = (base_url or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    try:
        req = urllib.request.Request(f"{url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", [])
        names: list[str] = []
        for item in models:
            name = item.get("name") or item.get("model")
            if name and name not in names:
                names.append(name)
        return names or [DEFAULT_OLLAMA_MODEL]
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
        return [DEFAULT_OLLAMA_MODEL]


def _extract_json_block(raw: str) -> dict[str, Any]:
    cleaned = (raw or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _normalize_two_parts(parsed: dict[str, Any], schema_type: str) -> dict[str, Any]:
    raw_truoc = parsed.get("truoc")
    raw_sau = parsed.get("sau")

    truoc_out: Optional[dict[str, Any]] = None
    if schema_type in ("cccd", "cccd_front") and isinstance(raw_truoc, dict):
        truoc_out = {k: raw_truoc.get(k, v) for k, v in _DEFAULT_FRONT_SCHEMA.items()}
        if all(val is None for val in truoc_out.values()):
            truoc_out = None

    sau_out: Optional[dict[str, Any]] = None
    if schema_type in ("cccd", "cccd_back") and isinstance(raw_sau, dict):
        sau_out = {
            "dac_diem_nhan_dang": raw_sau.get("dac_diem_nhan_dang"),
            "ngay_cap": raw_sau.get("ngay_cap"),
            "mrz": raw_sau.get("mrz") if isinstance(raw_sau.get("mrz"), list) else [],
        }
        if (
            sau_out["dac_diem_nhan_dang"] is None
            and sau_out["ngay_cap"] is None
            and not sau_out["mrz"]
        ):
            sau_out = None

    return {
        "truoc": truoc_out,
        "sau": sau_out,
    }


def _normalize_gpkd(parsed: dict[str, Any]) -> Optional[dict[str, Any]]:
    raw = parsed.get("gpkd") if isinstance(parsed.get("gpkd"), dict) else parsed
    if not isinstance(raw, dict):
        return None
    out = {k: raw.get(k, v) for k, v in _DEFAULT_GPKD_SCHEMA.items()}
    if all(val is None for val in out.values()):
        return None
    return out


def _build_prompt(
    lines: Optional[list[str]],
    front_lines: Optional[list[str]],
    back_lines: Optional[list[str]],
    schema_type: str,
) -> str:
    parts: list[str] = []
    if front_lines:
        parts.append("DỮ LIỆU OCR MẶT TRƯỚC:\n" + "\n".join(front_lines))
    if back_lines:
        parts.append("DỮ LIỆU OCR MẶT SAU:\n" + "\n".join(back_lines))
    if lines:
        parts.append(f"DỮ LIỆU OCR (schema: {schema_type}):\n" + "\n".join(lines))

    joined_data = "\n\n".join(parts)

    if schema_type == "gpkd":
        return f"""Bạn là bộ bóc tách thông tin Giấy chứng nhận đăng ký doanh nghiệp (GPKD) Việt Nam từ văn bản OCR.
Hãy bóc tách và trả về DUY NHẤT một JSON hợp lệ gồm khóa "gpkd".
Không bịa thông tin; nếu thiếu trường thì để null.

Cấu trúc JSON bắt buộc:
{{
  "gpkd": {{
    "ma_so_doanh_nghiep": string | null,
    "ten_cong_ty": string | null,
    "ten_tieng_anh": string | null,
    "ten_viet_tat": string | null,
    "dia_chi_tru_so": string | null,
    "von_dieu_le": string | null,
    "nguoi_dai_dien_phap_luat": string | null,
    "ngay_cap": "dd/mm/yyyy" | null,
    "loai_hinh": string | null
  }}
}}

{joined_data}
"""

    return f"""Bạn là bộ bóc tách thông tin CCCD/Căn cước Việt Nam từ văn bản OCR.
Hãy phân loại và trả về DUY NHẤT một JSON hợp lệ gồm đúng 2 khóa cấp cao nhất là "truoc" và "sau".
Không bịa thông tin; nếu thiếu trường thì để null (hoặc [] cho "mrz"). Nếu không có dữ liệu cho mặt nào thì để null.

Cấu trúc JSON bắt buộc:
{{
  "truoc": {{
    "so_cccd": string | null,
    "ho_ten": string | null,
    "ngay_sinh": "dd/mm/yyyy" | null,
    "gioi_tinh": "Nam" | "Nữ" | null,
    "quoc_tich": string | null,
    "que_quan": string | null,
    "noi_thuong_tru": string | null,
    "co_gia_tri_den": "dd/mm/yyyy" | null
  }},
  "sau": {{
    "dac_diem_nhan_dang": string | null,
    "ngay_cap": "dd/mm/yyyy" | null,
    "mrz": [string]
  }}
}}

{joined_data}
"""


def extract_with_llm(
    lines: Optional[Any] = None,
    front_lines: Optional[Any] = None,
    back_lines: Optional[Any] = None,
    schema_type: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 60.0,
    ocr_text: Optional[Any] = None,
) -> dict[str, Any]:
    """
    Gọi Ollama và trả về kết quả theo `schema_type`:
    - CCCD (`cccd`, `cccd_front`, `cccd_back`): `{"truoc": ..., "sau": ...}`.
    - GPKD (`gpkd`): `{"gpkd": ...}`.
    """
    normalized_schema = normalize_schema_type(schema_type)

    clean_lines = _normalize_lines(lines)
    clean_lines.extend(_normalize_lines(ocr_text))
    clean_lines_opt = clean_lines or None

    clean_front_opt = _normalize_lines(front_lines) or None
    clean_back_opt = _normalize_lines(back_lines) or None

    if normalized_schema == "gpkd":
        if not clean_lines_opt and not clean_front_opt and not clean_back_opt:
            return {"gpkd": None}
    else:
        if not clean_lines_opt and not clean_front_opt and not clean_back_opt:
            return {"truoc": None, "sau": None}

    target_url = (base_url or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    target_model = model or DEFAULT_OLLAMA_MODEL
    prompt = _build_prompt(clean_lines_opt, clean_front_opt, clean_back_opt, normalized_schema)

    payload = {
        "model": target_model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0},
    }
    req = urllib.request.Request(
        url=f"{target_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    raw_response = body.get("response", "{}")
    parsed = _extract_json_block(raw_response)

    if normalized_schema == "gpkd":
        return {"gpkd": _normalize_gpkd(parsed)}
    return _normalize_two_parts(parsed, normalized_schema)
