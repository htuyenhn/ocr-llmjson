import os
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from extract_llm import (
    AVAILABLE_SCHEMA_TYPES,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    check_ollama_health,
    extract_with_llm,
    list_ollama_models,
    normalize_schema_type as normalize_llm_schema_type,
)
from extract_rule import (
    extract_without_llm,
    normalize_schema_type as normalize_rule_schema_type,
)
from pipeline import (
    AVAILABLE_DET_MODELS,
    AVAILABLE_VIET_WEIGHTS,
    VietOCRPipeline,
)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_INDEX = BASE_DIR / "templates" / "index.html"

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | {".pdf"}

DEVICE = os.getenv("OCR_DEVICE", "cpu")
VIET_WEIGHTS = os.getenv("VIETOCR_WEIGHTS", "vgg_transformer")
DET_MODEL_NAME = os.getenv("OCR_DET_MODEL", "PP-OCRv4_mobile_det")
CROP_PAD = int(os.getenv("OCR_CROP_PAD", "4"))
PDF_DPI = int(os.getenv("OCR_PDF_DPI", "200"))
DET_MIN_WIDTH = int(os.getenv("OCR_DET_MIN_WIDTH", "850"))
AUTO_ESCALATE = os.getenv("OCR_AUTO_ESCALATE", "true").lower() in {"1", "true", "yes", "on"}
OCR_CACHE_TTL_SEC = int(os.getenv("OCR_CACHE_TTL_SEC", "3600"))
OCR_CACHE_MAX_ITEMS = int(os.getenv("OCR_CACHE_MAX_ITEMS", "100"))

ocr_pipeline: VietOCRPipeline | None = None

_ocr_store_lock = threading.Lock()
_ocr_store: dict[str, dict] = {}


def _save_ocr_session(payload: dict) -> str:
    now = time.time()
    ocr_id = str(uuid.uuid4())
    with _ocr_store_lock:
        expired_keys = [
            k for k, v in _ocr_store.items() if now - v.get("created_at", now) > OCR_CACHE_TTL_SEC
        ]
        for k in expired_keys:
            _ocr_store.pop(k, None)

        while len(_ocr_store) >= OCR_CACHE_MAX_ITEMS:
            oldest_key = next(iter(_ocr_store))
            _ocr_store.pop(oldest_key, None)

        _ocr_store[ocr_id] = {
            "created_at": now,
            "payload": payload,
        }
    return ocr_id


def _get_ocr_session(ocr_id: str | None) -> dict | None:
    if not ocr_id:
        return None
    now = time.time()
    with _ocr_store_lock:
        entry = _ocr_store.get(ocr_id)
        if not entry:
            return None
        if now - entry.get("created_at", now) > OCR_CACHE_TTL_SEC:
            _ocr_store.pop(ocr_id, None)
            return None
        return entry["payload"]


class ExtractRequest(BaseModel):
    ocr_id: str | None = None
    ocr_text: str | None = None
    lines: list[dict] | None = None
    schema_type: str = "cccd"
    llm_model: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ocr_pipeline
    ocr_pipeline = VietOCRPipeline(
        viet_weights=VIET_WEIGHTS,
        device=DEVICE,
        pad=CROP_PAD,
        det_model_name=DET_MODEL_NAME,
        pdf_dpi=PDF_DPI,
        det_min_width=DET_MIN_WIDTH,
        auto_escalate=AUTO_ESCALATE,
    )
    yield
    ocr_pipeline = None


app = FastAPI(
    title="Vietnamese OCR + Split Extractors API",
    version="3.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def index_page():
    if not TEMPLATE_INDEX.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy file frontend tại {TEMPLATE_INDEX}",
        )
    return FileResponse(TEMPLATE_INDEX, media_type="text/html; charset=utf-8")


@app.get("/health")
def health_check():
    ollama_models = list_ollama_models(DEFAULT_OLLAMA_BASE_URL)
    return {
        "status": "ok",
        "device": DEVICE,
        "det_model": DET_MODEL_NAME,
        "weights": VIET_WEIGHTS,
        "available_det_models": AVAILABLE_DET_MODELS,
        "available_viet_weights": AVAILABLE_VIET_WEIGHTS,
        "available_schema_types": AVAILABLE_SCHEMA_TYPES,
        "ollama_base_url": DEFAULT_OLLAMA_BASE_URL,
        "ollama_online": check_ollama_health(DEFAULT_OLLAMA_BASE_URL),
        "default_llm_model": DEFAULT_OLLAMA_MODEL,
        "available_llm_models": ollama_models,
        "pdf_dpi": PDF_DPI,
        "det_min_width": DET_MIN_WIDTH,
        "crop_pad": CROP_PAD,
        "auto_escalate": AUTO_ESCALATE,
        "ready": ocr_pipeline is not None,
    }


@app.post("/ocr")
async def run_ocr_only(
    file: UploadFile = File(...),
    det_model: str | None = Form(default=None),
    viet_weights: str | None = Form(default=None),
    det_min_width: int | None = Form(default=None),
    pad: int | None = Form(default=None),
    auto_escalate: bool | None = Form(default=None),
):
    """Phần 1: Chỉ chạy OCR và lưu session để tái sử dụng cho nhiều lần trích xuất."""
    if ocr_pipeline is None:
        raise HTTPException(status_code=503, detail="OCR pipeline chưa sẵn sàng.")

    if det_model and det_model not in AVAILABLE_DET_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"det_model không hợp lệ. Hỗ trợ: {', '.join(AVAILABLE_DET_MODELS)}.",
        )
    if viet_weights and viet_weights not in AVAILABLE_VIET_WEIGHTS:
        raise HTTPException(
            status_code=400,
            detail=f"viet_weights không hợp lệ. Hỗ trợ: {', '.join(AVAILABLE_VIET_WEIGHTS)}.",
        )
    if det_min_width is not None and (det_min_width < 0 or det_min_width > 5000):
        raise HTTPException(status_code=400, detail="det_min_width phải nằm trong khoảng 0..5000.")
    if pad is not None and (pad < 0 or pad > 50):
        raise HTTPException(status_code=400, detail="pad phải nằm trong khoảng 0..50.")

    ext = os.path.splitext(file.filename or "")[1].lower()
    is_pdf = ext == ".pdf" or file.content_type == "application/pdf"
    is_image_mime = bool(file.content_type and file.content_type.startswith("image/"))

    if not is_pdf and not is_image_mime and ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Chỉ hỗ trợ file PDF (.pdf) hoặc ảnh (.jpg, .jpeg, .png, .webp, .bmp, .tif, .tiff).",
        )

    safe_suffix = ".pdf" if is_pdf else (ext if ext in ALLOWED_IMAGE_EXTENSIONS else ".png")
    tmp_path = None
    start_time = time.perf_counter()

    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="File tải lên rỗng.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=safe_suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        result = ocr_pipeline.run_file_with_metrics(
            tmp_path,
            is_pdf=is_pdf,
            det_min_width=det_min_width,
            pad=pad,
            det_model_name=det_model,
            viet_weights=viet_weights,
            auto_escalate=auto_escalate,
        )
        lines = result["lines"]
        pages = result["pages"]
        timing = result["timing"]

        if is_pdf:
            full_text = "\n\n".join(
                f"--- Trang {p['page']} ---\n{p['text']}" for p in pages if p.get("text")
            )
        else:
            full_text = "\n".join(item["text"] for item in lines if item["text"])

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        ocr_payload = {
            "filename": file.filename,
            "is_pdf": is_pdf,
            "page_count": result["page_count"],
            "models": result["models"],
            "elapsed_ms": elapsed_ms,
            "timing": timing,
            "line_count": len(lines),
            "full_text": full_text,
            "pages": pages,
            "lines": lines,
        }
        ocr_id = _save_ocr_session(ocr_payload)

        return {
            "ocr_id": ocr_id,
            **ocr_payload,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý OCR: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/extract/llm")
async def extract_endpoint_llm(req: ExtractRequest):
    """Phần 2: Trích xuất JSON dùng LLM (Ollama) từ ocr_id hoặc ocr_text/lines có sẵn."""
    try:
        normalized_schema = normalize_llm_schema_type(req.schema_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    session = _get_ocr_session(req.ocr_id)
    ocr_text = req.ocr_text if req.ocr_text is not None else (session.get("full_text", "") if session else "")
    lines = req.lines if req.lines is not None else (session.get("lines", []) if session else [])

    if not (ocr_text or "").strip() and not lines:
        raise HTTPException(
            status_code=400,
            detail="Không tìm thấy dữ liệu OCR hợp lệ (cần ocr_id còn hiệu lực hoặc ocr_text/lines).",
        )

    try:
        t0 = time.perf_counter()
        raw_result = extract_with_llm(
            ocr_text=ocr_text or "",
            lines=lines,
            schema_type=normalized_schema,
            model=req.llm_model,
            base_url=DEFAULT_OLLAMA_BASE_URL,
        )
        extract_ms = round((time.perf_counter() - t0) * 1000, 2)

        clean_data = {
            k: v for k, v in raw_result.items()
            if k not in ("elapsed_seconds", "ollama_total_seconds")
        }
        return {
            "ocr_id": req.ocr_id,
            "extraction": {
                "mode": "llm",
                "schema_type": normalized_schema,
                "model": req.llm_model or DEFAULT_OLLAMA_MODEL,
                "extract_ms": extract_ms,
                "data": clean_data,
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi trích xuất LLM: {exc}") from exc


@app.post("/extract/rule")
async def extract_endpoint_rule(req: ExtractRequest):
    """Phần 3: Trích xuất JSON không dùng LLM (rule + regex) từ ocr_id hoặc lines/ocr_text có sẵn."""
    try:
        normalized_schema = normalize_rule_schema_type(req.schema_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    session = _get_ocr_session(req.ocr_id)
    lines = req.lines if req.lines is not None else (session.get("lines", []) if session else [])
    ocr_text = req.ocr_text if req.ocr_text is not None else (session.get("full_text", "") if session else "")

    if not lines and not (ocr_text or "").strip():
        raise HTTPException(
            status_code=400,
            detail="Không tìm thấy dữ liệu OCR hợp lệ (cần ocr_id còn hiệu lực hoặc lines/ocr_text).",
        )

    try:
        t0 = time.perf_counter()
        raw_result = extract_without_llm(
            lines=lines,
            ocr_text=ocr_text or "",
            schema_type=normalized_schema,
        )
        extract_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "ocr_id": req.ocr_id,
            "extraction": {
                "mode": "rule",
                "schema_type": normalized_schema,
                "extract_ms": extract_ms,
                "data": raw_result,
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi trích xuất rule: {exc}") from exc
