from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal, Optional

AVAILABLE_SCHEMA_TYPES: list[str] = [
    "cccd",
    "cccd_front",
    "cccd_back",
    "gpkd",
]

_DATE_RE = re.compile(r"\b\d{2}/\d{2}/\d{4}\b")
_CCCD_RE = re.compile(r"\b(\d{12})\b")
_MST_RE = re.compile(r"\b(\d{10}(?:-\d{3})?)\b")
_VND_RE = re.compile(r"([\d.,]+)\s*(?:đồng|vnd|vnđ)", re.IGNORECASE)


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFD", text or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D").lower().strip()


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


def _detect_side(lines: list[str]) -> Literal["truoc", "sau"]:
    joined = " ".join(lines)
    norm = _norm(joined)

    diem_sau = 0
    diem_truoc = 0

    if "dac diem nhan dang" in norm:
        diem_sau += 3
    if "<<" in joined or re.search(r"\b(idvnm|p<vnm|i<vnm)\b", norm):
        diem_sau += 3
    if "cuc canh sat" in norm or "bo cong an" in norm:
        diem_sau += 2

    if _CCCD_RE.search(joined):
        diem_truoc += 2
    if "ho va ten" in norm or "ngay sinh" in norm:
        diem_truoc += 2
    if "que quan" in norm or "noi thuong tru" in norm:
        diem_truoc += 2

    return "sau" if diem_sau > diem_truoc else "truoc"


def _lay_sau_nhan(lines: list[str], tu_khoa: tuple[str, ...]) -> Optional[str]:
    for i, line in enumerate(lines):
        if any(k in _norm(line) for k in tu_khoa):
            if ":" in line:
                val = line.split(":", 1)[1].strip(" :-")
                if val:
                    return val
            if i + 1 < len(lines) and lines[i + 1].strip():
                return lines[i + 1].strip()
    return None


def _tach_mat_truoc(lines: list[str]) -> dict[str, Any]:
    full = "\n".join(lines)
    id_match = _CCCD_RE.search(full)
    dates = _DATE_RE.findall(full)
    norm_all = _norm(full)

    gioi_tinh: Optional[str] = None
    if re.search(r"\b(nu|female)\b", norm_all):
        gioi_tinh = "Nữ"
    elif re.search(r"\b(nam|male)\b", norm_all):
        gioi_tinh = "Nam"

    return {
        "so_cccd": id_match.group(1) if id_match else None,
        "ho_ten": _lay_sau_nhan(lines, ("ho va ten", "full name")),
        "ngay_sinh": dates[0] if len(dates) >= 1 else None,
        "gioi_tinh": gioi_tinh,
        "quoc_tich": _lay_sau_nhan(lines, ("quoc tich", "nationality")),
        "que_quan": _lay_sau_nhan(lines, ("que quan", "place of origin")),
        "noi_thuong_tru": _lay_sau_nhan(lines, ("noi thuong tru", "place of residence")),
        "co_gia_tri_den": dates[-1] if len(dates) >= 2 else None,
    }


def _tach_mat_sau(lines: list[str]) -> dict[str, Any]:
    full = "\n".join(lines)
    dates = _DATE_RE.findall(full)
    mrz = [
        re.sub(r"\s+", "", line).upper()
        for line in lines
        if "<<" in line or re.match(r"^[A-Z0-9<]{20,}$", re.sub(r"\s+", "", line).upper())
    ]

    return {
        "dac_diem_nhan_dang": _lay_sau_nhan(lines, ("dac diem nhan dang",)),
        "ngay_cap": dates[0] if dates else None,
        "mrz": mrz,
    }


def _tach_gpkd(lines: list[str]) -> dict[str, Any]:
    full = "\n".join(lines)
    norm_all = _norm(full)

    mst_match = _MST_RE.search(full)
    dates = _DATE_RE.findall(full)

    ten_cong_ty = _lay_sau_nhan(
        lines,
        (
            "ten cong ty",
            "ten doanh nghiep",
            "cong ty trach nhiem huu han",
            "cong ty co phan",
            "doanh nghiep tu nhan",
        ),
    )
    if not ten_cong_ty:
        for line in lines:
            n = _norm(line)
            if (
                "cong ty" in n
                and "ma so doanh nghiep" not in n
                and "ten cong ty viet" not in n
            ):
                ten_cong_ty = line.strip()
                break

    von_raw = _lay_sau_nhan(lines, ("von dieu le",))
    if von_raw:
        von_dieu_le: Optional[str] = von_raw
    else:
        m_von = _VND_RE.search(full)
        von_dieu_le = m_von.group(0).strip() if m_von else None

    nguoi_dai_dien = _lay_sau_nhan(
        lines,
        (
            "nguoi dai dien theo phap luat",
            "ho va ten nguoi dai dien",
            "giam doc",
            "tong giam doc",
            "chu tich hoi dong quan tri",
        ),
    )

    ngay_cap: Optional[str] = None
    if dates:
        for idx, line in enumerate(lines):
            if any(k in _norm(line) for k in ("dang ky lan dau", "ngay cap", "dang ky thay doi")):
                window = " ".join(lines[idx : min(idx + 3, len(lines))])
                found = _DATE_RE.findall(window)
                if found:
                    ngay_cap = found[0]
                    break
        if not ngay_cap:
            ngay_cap = dates[0]

    return {
        "ma_so_doanh_nghiep": mst_match.group(1) if mst_match else None,
        "ten_cong_ty": ten_cong_ty,
        "ten_tieng_anh": _lay_sau_nhan(
            lines, ("ten cong ty viet bang tieng nuoc ngoai", "ten tieng anh")
        ),
        "ten_viet_tat": _lay_sau_nhan(lines, ("ten cong ty viet tat", "ten viet tat")),
        "dia_chi_tru_so": _lay_sau_nhan(
            lines,
            ("dia chi tru so chinh", "dia chi tru so", "tru so chinh"),
        ),
        "von_dieu_le": von_dieu_le,
        "nguoi_dai_dien_phap_luat": nguoi_dai_dien,
        "ngay_cap": ngay_cap,
        "loai_hinh": (
            "Công ty cổ phần"
            if "co phan" in norm_all
            else (
                "Công ty TNHH"
                if ("trach nhiem huu han" in norm_all or "tnhh" in norm_all)
                else None
            )
        ),
    }


def extract_without_llm(
    lines: Optional[Any] = None,
    front_lines: Optional[Any] = None,
    back_lines: Optional[Any] = None,
    schema_type: Optional[str] = None,
    ocr_text: Optional[Any] = None,
) -> dict[str, Any]:
    """
    Trích xuất theo rule.
    - Với CCCD (`cccd`, `cccd_front`, `cccd_back`): trả về `{"truoc": ..., "sau": ...}`.
    - Với GPKD (`gpkd`): trả về `{"gpkd": ...}`.
    """
    normalized_schema = normalize_schema_type(schema_type)

    merged_lines: list[str] = []
    merged_lines.extend(_normalize_lines(ocr_text))
    merged_lines.extend(_normalize_lines(lines))

    clean_front = _normalize_lines(front_lines)
    clean_back = _normalize_lines(back_lines)

    if normalized_schema == "gpkd":
        target_lines = merged_lines or clean_front or clean_back
        return {
            "gpkd": _tach_gpkd(target_lines) if target_lines else None,
        }

    truoc_data: Optional[dict[str, Any]] = None
    sau_data: Optional[dict[str, Any]] = None

    if normalized_schema in ("cccd", "cccd_front") and clean_front:
        truoc_data = _tach_mat_truoc(clean_front)

    if normalized_schema in ("cccd", "cccd_back") and clean_back:
        sau_data = _tach_mat_sau(clean_back)

    if merged_lines:
        if normalized_schema == "cccd_front":
            truoc_data = truoc_data or _tach_mat_truoc(merged_lines)
        elif normalized_schema == "cccd_back":
            sau_data = sau_data or _tach_mat_sau(merged_lines)
        else:
            if _detect_side(merged_lines) == "sau":
                sau_data = sau_data or _tach_mat_sau(merged_lines)
            else:
                truoc_data = truoc_data or _tach_mat_truoc(merged_lines)

    return {
        "truoc": truoc_data,
        "sau": sau_data,
    }
