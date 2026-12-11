import re
import time
import unicodedata


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFD", text or "")
    no_marks = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")
    return no_marks.replace("đ", "d").replace("Đ", "D").lower()


def _clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _is_cccd_label_line(text: str) -> bool:
    norm = _strip_accents(text).rstrip(":").strip()
    labels = {
        "ho va ten",
        "full name",
        "ngay sinh",
        "date of birth",
        "gioi tinh",
        "sex",
        "quoc tich",
        "nationality",
        "que quan",
        "place of origin",
        "noi dang ky khai sinh",
        "noi thuong tru",
        "place of residence",
        "noi cu tru",
        "co gia tri den",
        "date of expiry",
    }
    return norm in labels


def _find_next_cccd_value_line(lines: list[dict], start_idx: int, max_lookahead: int = 3) -> str | None:
    for j in range(start_idx + 1, min(len(lines), start_idx + 1 + max_lookahead)):
        val = _clean_space(lines[j].get("text", ""))
        if not val or _is_cccd_label_line(val):
            continue
        return val
    return None


def parse_cccd_from_lines(lines: list[dict]) -> dict:
    texts = [_clean_space(item.get("text", "")) for item in lines if _clean_space(item.get("text", ""))]
    joined = "\n".join(texts)
    norm_joined = _strip_accents(joined)

    so_cccd = None
    m_id = re.search(r"\b(\d{12})\b", re.sub(r"(?<=\d)\s+(?=\d)", "", joined))
    if m_id:
        so_cccd = m_id.group(1)

    dates = re.findall(r"\b(\d{2}[/-]\d{2}[/-]\d{4})\b", joined)
    ngay_sinh = dates[0] if len(dates) >= 1 else None
    ngay_het_han = dates[1] if len(dates) >= 2 else None

    gioi_tinh = None
    if re.search(r"\bnu\b", _strip_accents(joined)):
        gioi_tinh = "Nữ"
    elif re.search(r"\bnam\b", _strip_accents(joined)):
        gioi_tinh = "Nam"

    ho_ten = None
    que_quan = None
    noi_thuong_tru = None
    quoc_tich = "Việt Nam" if "viet nam" in norm_joined else None

    for i, item in enumerate(lines):
        t = _clean_space(item.get("text", ""))
        nt = _strip_accents(t)

        if ho_ten is None and ("ho va ten" in nt or "full name" in nt):
            if ":" in t:
                after = _clean_space(t.split(":", 1)[1])
                if after and not _is_cccd_label_line(after):
                    ho_ten = after
            if ho_ten is None:
                ho_ten = _find_next_cccd_value_line(lines, i)

        elif que_quan is None and ("que quan" in nt or "place of origin" in nt or "noi dang ky khai sinh" in nt):
            if ":" in t:
                after = _clean_space(t.split(":", 1)[1])
                if after and not _is_cccd_label_line(after):
                    que_quan = after
            if que_quan is None:
                que_quan = _find_next_cccd_value_line(lines, i)

        elif noi_thuong_tru is None and ("noi thuong tru" in nt or "place of residence" in nt or "noi cu tru" in nt):
            if ":" in t:
                after = _clean_space(t.split(":", 1)[1])
                if after and not _is_cccd_label_line(after):
                    noi_thuong_tru = after
            if noi_thuong_tru is None:
                part1 = _find_next_cccd_value_line(lines, i, max_lookahead=2)
                part2 = None
                if part1:
                    next_idx = next(
                        (k for k in range(i + 1, len(lines)) if _clean_space(lines[k].get("text", "")) == part1),
                        None,
                    )
                    if next_idx is not None:
                        cand2 = _find_next_cccd_value_line(lines, next_idx, max_lookahead=1)
                        if cand2 and not re.fullmatch(r"\d{2}[/-]\d{2}[/-]\d{4}", cand2):
                            part2 = cand2
                parts = [p for p in [part1, part2] if p]
                if parts:
                    noi_thuong_tru = ", ".join(parts)

    return {
        "so_cccd": so_cccd,
        "ho_ten": ho_ten,
        "ngay_sinh": ngay_sinh,
        "gioi_tinh": gioi_tinh,
        "quoc_tich": quoc_tich,
        "que_quan": que_quan,
        "noi_thuong_tru": noi_thuong_tru,
        "ngay_het_han": ngay_het_han,
    }


def _is_gpkd_stop_or_label(text: str) -> bool:
    norm = _strip_accents(text).rstrip(":").strip()
    stop_prefixes = (
        "ten cong ty viet bang tieng nuoc ngoai",
        "ten cong ty viet tat",
        "2.dia chi",
        "2. dia chi",
        "dien thoai",
        "fax",
        "email",
        "website",
        "3. von dieu le",
        "von dieu le",
        "bang chu",
        "menh gia co phan",
        "tong so co phan",
        "4. nguoi dai dien",
        "gioi tinh",
        "chuc danh",
        "sinh ngay",
        "dan toc",
        "quoc tich",
        "loai giay to",
        "so giay chung thuc",
        "ngay cap",
        "noi cap",
        "noi dang ky ho khau",
        "cho o hien tai",
    )
    if norm in {
        "1 ten cong ty",
        "ten cong ty viet bang tieng viet",
        "ten doanh nghiep",
        "dia chi tru so chinh",
        "nguoi dai dien theo phap luat",
        "ho va ten",
    }:
        return True
    return any(norm.startswith(p) for p in stop_prefixes)


def _is_gpkd_company_name_stop(line: str) -> bool:
    norm = _strip_accents(line).rstrip(":").strip()
    if not norm:
        return True
    stop_prefixes = (
        "1 ten cong ty",
        "ten cong ty viet bang tieng nuoc ngoai",
        "ten cong ty viet tat",
        "2.dia chi",
        "2. dia chi",
        "dia chi tru so",
        "ma so doanh nghiep",
        "ma so thue",
        "dang ky lan dau",
        "dang ky thay doi",
        "3. von dieu le",
        "von dieu le",
        "4. nguoi dai dien",
    )
    if norm in {
        "cong ty co phan",
        "cong ty tnhh",
        "cong ty trach nhiem huu han",
        "doanh nghiep tu nhan",
        "cong ty hop danh",
    }:
        return True
    return any(norm.startswith(p) for p in stop_prefixes)


def _is_gpkd_address_stop(line: str) -> bool:
    norm = _strip_accents(line).rstrip(":").strip()
    if not norm:
        return True
    stop_prefixes = (
        "dien thoai",
        "fax",
        "email",
        "website",
        "3. von dieu le",
        "von dieu le",
        "bang chu",
        "menh gia co phan",
        "tong so co phan",
        "4. nguoi dai dien",
    )
    return any(norm.startswith(p) for p in stop_prefixes)


def _find_next_gpkd_value_line(lines: list[dict], start_idx: int, max_lookahead: int = 2) -> str | None:
    for j in range(start_idx + 1, min(len(lines), start_idx + 1 + max_lookahead)):
        val = _clean_space(lines[j].get("text", ""))
        if not val or _is_gpkd_stop_or_label(val):
            continue
        return val
    return None


def _parse_vn_date_phrase(text: str) -> str | None:
    m_words = re.search(
        r"ngay\s+(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(\d{4})",
        _strip_accents(text),
    )
    if m_words:
        d, m, y = m_words.group(1).zfill(2), m_words.group(2).zfill(2), m_words.group(3)
        return f"{d}/{m}/{y}"

    m_num = re.search(r"\b(\d{2}[/-]\d{2}[/-]\d{4})\b", text)
    if m_num:
        return m_num.group(1)
    return None


def parse_gpkd_from_lines(lines: list[dict]) -> dict:
    texts = [_clean_space(item.get("text", "")) for item in lines if _clean_space(item.get("text", ""))]
    joined = "\n".join(texts)

    ma_so = None
    for line in texts:
        nline = _strip_accents(line)
        if "ma so doanh nghiep" in nline or "ma so thue" in nline:
            m_labeled = re.search(r"(\d{10}(?:-\d{3})?)", re.sub(r"(?<=\d)\s+(?=\d)", "", line))
            if m_labeled:
                ma_so = m_labeled.group(1)
                break
    if ma_so is None:
        m_mst = re.search(r"\b(\d{10}(?:-\d{3})?)\b", re.sub(r"(?<=\d)\s+(?=\d)", "", joined))
        if m_mst:
            ma_so = m_mst.group(1)

    ngay_cap = None
    ngay_lan_dau = None
    for line in texts:
        nline = _strip_accents(line)
        if "dang ky thay doi" in nline:
            dt = _parse_vn_date_phrase(line)
            if dt:
                ngay_cap = dt
                break
        if ngay_lan_dau is None and "dang ky lan dau" in nline:
            ngay_lan_dau = _parse_vn_date_phrase(line)
    if ngay_cap is None:
        ngay_cap = ngay_lan_dau

    ten_doanh_nghiep = None
    dia_chi_tru_so = None
    nguoi_dai_dien = None
    von_dieu_le = None

    for i, item in enumerate(lines):
        t = _clean_space(item.get("text", ""))
        nt = _strip_accents(t)

        if ten_doanh_nghiep is None and "ten cong ty viet bang tieng viet" in nt:
            parts: list[str] = []
            if ":" in t:
                after = _clean_space(t.split(":", 1)[1])
                if after and not _is_gpkd_company_name_stop(after):
                    parts.append(after)
            else:
                m_after = re.search(r"tieng viet\s+(.+)$", t, flags=re.IGNORECASE)
                if m_after:
                    after = _clean_space(m_after.group(1))
                    if after and not _is_gpkd_company_name_stop(after):
                        parts.append(after)

            j = i + 1
            while j < len(lines) and len(parts) < 5:
                next_t = _clean_space(lines[j].get("text", ""))
                if _is_gpkd_company_name_stop(next_t):
                    break
                parts.append(next_t)
                j += 1

            if parts:
                ten_doanh_nghiep = _clean_space(" ".join(parts))

        if dia_chi_tru_so is None and ("dia chi tru so" in nt or "tru so chinh" in nt):
            addr_parts: list[str] = []
            if ":" in t:
                after = _clean_space(t.split(":", 1)[1])
                if after and not _is_gpkd_address_stop(after):
                    addr_parts.append(after)

            j = i + 1
            while j < len(lines) and len(addr_parts) < 4:
                next_t = _clean_space(lines[j].get("text", ""))
                if _is_gpkd_address_stop(next_t):
                    break
                addr_parts.append(next_t)
                j += 1

            if addr_parts:
                dia_chi_tru_so = _clean_space(", ".join(addr_parts))

        if von_dieu_le is None and "von dieu le" in nt and not nt.startswith("3."):
            if ":" in t:
                after = _clean_space(t.split(":", 1)[1])
                if after and not _is_gpkd_stop_or_label(after):
                    von_dieu_le = after
            if von_dieu_le is None:
                cand_val = _find_next_gpkd_value_line(lines, i, max_lookahead=2)
                if cand_val and not _strip_accents(cand_val).startswith("bang chu"):
                    if re.fullmatch(r"[\d.,\s]+", cand_val):
                        von_dieu_le = f"{cand_val.strip()} đồng"
                    else:
                        von_dieu_le = cand_val

        if nguoi_dai_dien is None and ("ho va ten" in nt or "nguoi dai dien" in nt):
            if "ho va ten" in nt:
                if ":" in t:
                    val = _clean_space(t.split(":", 1)[1])
                    if val and not _is_gpkd_stop_or_label(val):
                        nguoi_dai_dien = val
                else:
                    nguoi_dai_dien = _find_next_gpkd_value_line(lines, i, max_lookahead=2)
            elif "nguoi dai dien theo phap luat" in nt:
                for j in range(i + 1, min(len(lines), i + 4)):
                    jt = _clean_space(lines[j].get("text", ""))
                    jnt = _strip_accents(jt)
                    if "ho va ten" in jnt:
                        if ":" in jt:
                            val = _clean_space(jt.split(":", 1)[1])
                            if val:
                                nguoi_dai_dien = val
                        else:
                            nguoi_dai_dien = _find_next_gpkd_value_line(lines, j, max_lookahead=1)
                        break

    return {
        "ten_doanh_nghiep": ten_doanh_nghiep,
        "ma_so_doanh_nghiep": ma_so,
        "ngay_cap": ngay_cap,
        "dia_chi_tru_so": dia_chi_tru_so,
        "nguoi_dai_dien": nguoi_dai_dien,
        "von_dieu_le": von_dieu_le,
    }


def detect_doc_type_from_lines(lines: list[dict]) -> str:
    joined_norm = _strip_accents(" ".join(item.get("text", "") for item in lines))
    if any(k in joined_norm for k in ["can cuoc cong dan", "so / no", "que quan", "noi thuong tru", "co gia tri den"]):
        return "cccd"
    if any(k in joined_norm for k in ["giay chung nhan dang ky", "ma so doanh nghiep", "von dieu le", "chi nhanh", "ho kinh doanh"]):
        return "gpkd"
    return "general"


def extract_without_llm(lines: list[dict], ocr_text: str = "", schema_type: str = "auto") -> dict:
    """Trích xuất JSON gọn gàng không dùng LLM từ lines / ocr_text có sẵn."""
    t_start = time.perf_counter()
    eff_lines = list(lines or [])
    if not eff_lines and ocr_text.strip():
        eff_lines = [
            {"index": i, "text": ln.strip(), "box": []}
            for i, ln in enumerate(ocr_text.splitlines())
            if ln.strip()
        ]

    eff_type = schema_type if schema_type in {"auto", "cccd", "gpkd", "general"} else "auto"
    resolved_type = detect_doc_type_from_lines(eff_lines) if eff_type == "auto" else eff_type

    if resolved_type == "cccd":
        data = parse_cccd_from_lines(eff_lines)
    elif resolved_type == "gpkd":
        data = parse_gpkd_from_lines(eff_lines)
    else:
        data = {
            "lines": [_clean_space(it.get("text", "")) for it in eff_lines if _clean_space(it.get("text", ""))],
        }

    return {
        "mode": "rule",
        "requested_schema": eff_type,
        "resolved_doc_type": resolved_type,
        "extract_ms": round((time.perf_counter() - t_start) * 1000, 2),
        "data": data,
    }
