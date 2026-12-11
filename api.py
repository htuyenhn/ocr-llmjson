import os
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from extract_llm import (
    AVAILABLE_SCHEMA_TYPES,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    check_ollama_health,
    extract_with_llm,
    list_ollama_models,
)
from extract_rule import extract_without_llm
from pipeline import (
    AVAILABLE_DET_MODELS,
    AVAILABLE_VIET_WEIGHTS,
    VietOCRPipeline,
)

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
    schema_type: str = "auto"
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
    version="3.1.0",
    lifespan=lifespan,
)


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Vietnamese OCR + Split Extractors</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-2: #0b1220;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0284c7;
      --border: #334155;
      --ok: #22c55e;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      padding: 16px 24px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      background: var(--panel);
    }
    header h1 {
      margin: 0;
      font-size: 18px;
      font-weight: 600;
    }
    .meta {
      font-size: 12px;
      color: var(--muted);
    }
    .container {
      max-width: 1340px;
      margin: 24px auto;
      padding: 0 24px;
      display: grid;
      grid-template-columns: 1fr 1.2fr;
      gap: 20px;
    }
    @media (max-width: 960px) {
      .container { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 15px;
      color: var(--accent);
    }
    .step-box {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      margin-bottom: 14px;
    }
    .step-title {
      font-size: 13px;
      font-weight: 700;
      color: #e2e8f0;
      margin-bottom: 10px;
    }
    .dropzone {
      border: 2px dashed var(--border);
      border-radius: 10px;
      padding: 16px;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
      background: var(--bg);
    }
    .dropzone.dragover {
      border-color: var(--accent);
      background: rgba(56, 189, 248, 0.08);
    }
    .dropzone p { margin: 4px 0; color: var(--muted); font-size: 13px; }
    .params-row {
      margin-top: 10px;
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      align-items: center;
      font-size: 13px;
      color: var(--muted);
    }
    .params-row label {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .params-row input[type="number"], select {
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 13px;
    }
    .params-row input[type="number"] {
      width: 82px;
    }
    .actions {
      margin-top: 12px;
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
    }
    button {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 9px 15px;
      font-weight: 600;
      cursor: pointer;
      font-size: 13px;
    }
    button:hover:not(:disabled) { background: var(--accent-hover); color: #fff; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    button.secondary {
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
    }
    button.secondary:hover:not(:disabled) { background: rgba(255,255,255,0.05); }
    .canvas-wrap {
      margin-top: 14px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      overflow: auto;
      max-height: 480px;
      text-align: center;
    }
    canvas {
      max-width: 100%;
      height: auto;
      border-radius: 6px;
    }
    .status {
      margin-top: 10px;
      font-size: 13px;
      color: var(--muted);
    }
    .status.ok { color: var(--ok); }
    .status.err { color: var(--err); }
    .ocr-id-badge {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      color: var(--accent);
      margin-top: 6px;
    }
    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 8px;
      margin-bottom: 14px;
    }
    @media (max-width: 720px) {
      .metrics-grid { grid-template-columns: repeat(2, 1fr); }
    }
    .metric-box {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
    }
    .metric-label {
      font-size: 10px;
      color: var(--muted);
      text-transform: uppercase;
    }
    .metric-value {
      font-size: 15px;
      font-weight: 700;
      color: var(--accent);
      margin-top: 2px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .tabs {
      display: flex;
      gap: 8px;
      margin-bottom: 12px;
      flex-wrap: wrap;
    }
    .tab-btn {
      background: var(--panel-2);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 7px 12px;
      font-size: 13px;
    }
    .tab-btn.active {
      background: var(--accent);
      color: #082f49;
      border-color: var(--accent);
    }
    textarea {
      width: 100%;
      min-height: 270px;
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 13px;
      resize: vertical;
    }
    .lines-list {
      max-height: 360px;
      overflow: auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .line-item {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: baseline;
      font-size: 13px;
    }
    .line-left {
      display: flex;
      gap: 10px;
      align-items: baseline;
    }
    .line-idx {
      color: var(--accent);
      font-family: monospace;
      font-weight: 600;
      flex-shrink: 0;
    }
    .line-ms {
      color: var(--muted);
      font-family: monospace;
      font-size: 12px;
      flex-shrink: 0;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
  <header>
    <h1>Vietnamese OCR + Split Extractors (Rule / LLM)</h1>
    <div class="meta" id="serverMeta">Đang kiểm tra trạng thái...</div>
  </header>

  <div class="container">
    <div class="card">
      <h2>1. Điều khiển OCR & Trích xuất</h2>

      <div class="step-box">
        <div class="step-title">Phần 1: Chạy OCR (Lưu kết quả OCR để thử nghiệm trích xuất nhiều lần)</div>
        <div class="dropzone" id="dropzone">
          <input type="file" id="fileInput" accept="image/*,.pdf,application/pdf" hidden />
          <p><strong>Chọn file ảnh hoặc PDF</strong> hoặc kéo thả vào đây</p>
          <p>Hỗ trợ JPG, PNG, WEBP, BMP, TIF, PDF</p>
        </div>

        <div class="params-row">
          <label>
            Det Model:
            <select id="detModelSelect"></select>
          </label>
          <label>
            VietOCR:
            <select id="vietWeightsSelect"></select>
          </label>
        </div>

        <div class="params-row">
          <label>
            Min Width:
            <input type="number" id="minWidthInput" min="0" max="4000" step="50" />
          </label>
          <label>
            Crop Pad:
            <input type="number" id="padInput" min="0" max="30" step="1" />
          </label>
          <label title="Tự nâng sang server_det + min_width>=1200 nếu ảnh nhỏ (<600px) hoặc mobile_det ra <8 box">
            <input type="checkbox" id="autoEscalateCheckbox" checked />
            Auto-escalate
          </label>
        </div>

        <div class="params-row">
          <button type="button" class="secondary" id="presetCccdBtn">Preset CCCD</button>
          <button type="button" class="secondary" id="presetGpkdBtn">Preset GPKD nhỏ</button>
        </div>

        <div class="actions">
          <button id="runOcrBtn" disabled>Chạy OCR</button>
          <select id="pageSelect" class="hidden" title="Chọn trang PDF"></select>
          <button type="button" class="secondary" id="toggleBoxesBtn" disabled>Ẩn/Hiện khung chữ</button>
        </div>
        <div class="ocr-id-badge" id="ocrIdDisplay">OCR Session: chưa có</div>
      </div>

      <div class="step-box">
        <div class="step-title">Phần 2 & 3: Trích xuất JSON (Không cần OCR lại)</div>
        <div class="params-row">
          <label>
            Chế độ:
            <select id="extractModeSelect">
              <option value="rule">Không dùng LLM (Rule / Regex)</option>
              <option value="llm">Dùng LLM (Ollama JSON Schema)</option>
            </select>
          </label>
          <label>
            Schema:
            <select id="schemaTypeSelect"></select>
          </label>
        </div>

        <div class="params-row" id="llmModelRow">
          <label>
            Model LLM (Ollama):
            <select id="llmModelSelect"></select>
          </label>
        </div>

        <div class="actions">
          <button id="runExtractBtn" disabled>Trích xuất JSON (Không OCR lại)</button>
          <button type="button" class="secondary" id="copyResultBtn" disabled>Copy kết quả</button>
        </div>
      </div>

      <div class="status" id="statusText">Chưa chọn file.</div>

      <div class="canvas-wrap">
        <canvas id="previewCanvas"></canvas>
      </div>
    </div>

    <div class="card">
      <h2>2. Kết quả Trích xuất & Văn bản OCR</h2>

      <div class="metrics-grid">
        <div class="metric-box">
          <div class="metric-label">Detection</div>
          <div class="metric-value" id="mDet">-</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Recognition</div>
          <div class="metric-value" id="mRec">-</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Extract</div>
          <div class="metric-value" id="mExtract">-</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Tổng OCR</div>
          <div class="metric-value" id="mOcrTotal">-</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Tốc độ OCR</div>
          <div class="metric-value" id="mSpeed">-</div>
        </div>
      </div>

      <div class="tabs">
        <button type="button" class="tab-btn active" data-tab="extracted">JSON Trích xuất</button>
        <button type="button" class="tab-btn" data-tab="full">Văn bản OCR</button>
        <button type="button" class="tab-btn" data-tab="lines">Từng dòng (<span id="lineCountBadge">0</span>)</button>
        <button type="button" class="tab-btn" data-tab="json">Raw Payload</button>
      </div>

      <div id="tab-extracted">
        <textarea id="extractedJsonArea" placeholder="Bấm Chạy OCR trước, sau đó chọn chế độ (Không dùng LLM / Dùng LLM) và bấm Trích xuất JSON..."></textarea>
      </div>

      <div id="tab-full" class="hidden">
        <textarea id="fullTextArea" placeholder="Văn bản thô sau OCR sẽ hiển thị tại đây..."></textarea>
      </div>

      <div id="tab-lines" class="lines-list hidden"></div>

      <div id="tab-json" class="hidden">
        <textarea id="jsonArea" readonly></textarea>
      </div>
    </div>
  </div>

  <script>
    const fileInput = document.getElementById("fileInput");
    const dropzone = document.getElementById("dropzone");
    const detModelSelect = document.getElementById("detModelSelect");
    const vietWeightsSelect = document.getElementById("vietWeightsSelect");
    const minWidthInput = document.getElementById("minWidthInput");
    const padInput = document.getElementById("padInput");
    const autoEscalateCheckbox = document.getElementById("autoEscalateCheckbox");
    const presetCccdBtn = document.getElementById("presetCccdBtn");
    const presetGpkdBtn = document.getElementById("presetGpkdBtn");
    const runOcrBtn = document.getElementById("runOcrBtn");
    const pageSelect = document.getElementById("pageSelect");
    const toggleBoxesBtn = document.getElementById("toggleBoxesBtn");
    const ocrIdDisplay = document.getElementById("ocrIdDisplay");

    const extractModeSelect = document.getElementById("extractModeSelect");
    const schemaTypeSelect = document.getElementById("schemaTypeSelect");
    const llmModelRow = document.getElementById("llmModelRow");
    const llmModelSelect = document.getElementById("llmModelSelect");
    const runExtractBtn = document.getElementById("runExtractBtn");
    const copyResultBtn = document.getElementById("copyResultBtn");

    const statusText = document.getElementById("statusText");
    const serverMeta = document.getElementById("serverMeta");
    const canvas = document.getElementById("previewCanvas");
    const ctx = canvas.getContext("2d");

    const extractedJsonArea = document.getElementById("extractedJsonArea");
    const fullTextArea = document.getElementById("fullTextArea");
    const jsonArea = document.getElementById("jsonArea");
    const linesContainer = document.getElementById("tab-lines");
    const lineCountBadge = document.getElementById("lineCountBadge");

    const mDet = document.getElementById("mDet");
    const mRec = document.getElementById("mRec");
    const mExtract = document.getElementById("mExtract");
    const mOcrTotal = document.getElementById("mOcrTotal");
    const mSpeed = document.getElementById("mSpeed");

    let currentFile = null;
    let currentImage = null;
    let currentLines = [];
    let currentPages = [];
    let lastResultIsPdf = false;
    let showBoxes = true;
    let activeTab = "extracted";

    let lastOcrId = null;
    let lastOcrText = "";
    let lastOcrLines = [];
    let lastExtractionResult = null;

    function dataIsPdf() {
      return lastResultIsPdf;
    }

    function syncLlmVisibility() {
      llmModelRow.classList.toggle("hidden", extractModeSelect.value !== "llm");
    }

    function populateSelect(selectEl, options, selectedValue) {
      selectEl.innerHTML = "";
      const list = Array.isArray(options) && options.length > 0 ? options : [];
      if (selectedValue && !list.includes(selectedValue)) {
        list.unshift(selectedValue);
      }
      if (list.length === 0 && selectedValue) {
        list.push(selectedValue);
      }
      list.forEach((optVal) => {
        const opt = document.createElement("option");
        opt.value = optVal;
        opt.textContent = optVal;
        if (optVal === selectedValue) opt.selected = true;
        selectEl.appendChild(opt);
      });
    }

    async function loadHealth() {
      try {
        const res = await fetch("/health");
        const data = await res.json();
        const ollamaStatus = data.ollama_online ? "online" : "offline";
        serverMeta.textContent = `Device: ${data.device} | OCR: ${data.det_model}/${data.weights} | Ollama (${ollamaStatus}): ${data.default_llm_model}`;

        populateSelect(detModelSelect, data.available_det_models, data.det_model);
        populateSelect(vietWeightsSelect, data.available_viet_weights, data.weights);
        populateSelect(llmModelSelect, data.available_llm_models, data.default_llm_model);
        populateSelect(schemaTypeSelect, data.available_schema_types, "auto");

        if (!minWidthInput.value) minWidthInput.value = data.det_min_width ?? 850;
        if (!padInput.value) padInput.value = data.crop_pad ?? 4;
        if (typeof data.auto_escalate === "boolean") autoEscalateCheckbox.checked = data.auto_escalate;
      } catch {
        serverMeta.textContent = "Không kết nối được /health";
        populateSelect(detModelSelect, ["PP-OCRv4_mobile_det", "PP-OCRv4_server_det"], "PP-OCRv4_mobile_det");
        populateSelect(vietWeightsSelect, ["vgg_transformer", "vgg_seq2seq"], "vgg_transformer");
        populateSelect(llmModelSelect, ["qwen3:8b"], "qwen3:8b");
        populateSelect(schemaTypeSelect, ["auto", "cccd", "gpkd", "general"], "auto");
      }
      syncLlmVisibility();
    }

    extractModeSelect.addEventListener("change", syncLlmVisibility);

    presetCccdBtn.addEventListener("click", () => {
      detModelSelect.value = "PP-OCRv4_mobile_det";
      minWidthInput.value = 850;
      padInput.value = 4;
      autoEscalateCheckbox.checked = true;
      schemaTypeSelect.value = "cccd";
    });

    presetGpkdBtn.addEventListener("click", () => {
      detModelSelect.value = "PP-OCRv4_server_det";
      minWidthInput.value = 1200;
      padInput.value = 6;
      autoEscalateCheckbox.checked = false;
      schemaTypeSelect.value = "gpkd";
    });

    function drawPreview() {
      const selectedPage = currentPages.length > 0 && dataIsPdf() ? Number(pageSelect.value || 1) : null;
      const boxesToDraw = selectedPage
        ? currentLines.filter((item) => Number(item.page) === selectedPage)
        : currentLines;

      const pageObj = selectedPage
        ? currentPages.find((p) => Number(p.page) === selectedPage)
        : currentPages[0];

      let baseW = pageObj?.width || 800;
      let baseH = pageObj?.height || 1000;

      if (currentImage && currentImage.naturalWidth > 0 && currentImage.naturalHeight > 0) {
        baseW = currentImage.naturalWidth;
        baseH = currentImage.naturalHeight;
      } else if (!pageObj && Array.isArray(boxesToDraw) && boxesToDraw.length > 0) {
        let maxX = 800;
        let maxY = 1000;
        boxesToDraw.forEach((item) => {
          (item.box || []).forEach((pt) => {
            if (Array.isArray(pt) && pt.length >= 2) {
              if (pt[0] + 40 > maxX) maxX = Math.ceil(pt[0] + 40);
              if (pt[1] + 40 > maxY) maxY = Math.ceil(pt[1] + 40);
            }
          });
        });
        baseW = maxX;
        baseH = maxY;
      } else if (!currentImage && (!Array.isArray(boxesToDraw) || boxesToDraw.length === 0)) {
        canvas.width = 0;
        canvas.height = 0;
        return;
      }

      canvas.width = baseW;
      canvas.height = baseH;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (currentImage && currentImage.naturalWidth > 0) {
        ctx.drawImage(currentImage, 0, 0, canvas.width, canvas.height);
      } else {
        ctx.fillStyle = "#0b1220";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
      }

      if (showBoxes && Array.isArray(boxesToDraw)) {
        ctx.lineWidth = Math.max(2, Math.round(canvas.width / 500));
        ctx.font = `${Math.max(12, Math.round(canvas.width / 70))}px sans-serif`;

        boxesToDraw.forEach((item, idx) => {
          const box = item.box;
          if (!Array.isArray(box) || box.length < 4) return;
          ctx.strokeStyle = "#22c55e";
          ctx.beginPath();
          ctx.moveTo(box[0][0], box[0][1]);
          for (let i = 1; i < box.length; i++) {
            ctx.lineTo(box[i][0], box[i][1]);
          }
          ctx.closePath();
          ctx.stroke();

          ctx.fillStyle = "#ef4444";
          ctx.fillText(String(item.index ?? idx), box[0][0], Math.max(14, box[0][1] - 4));
        });
      }
    }

    function handleFileSelected(file) {
      if (!file) return;
      currentFile = file;
      currentLines = [];
      currentPages = [];
      lastResultIsPdf = false;
      lastOcrId = null;
      lastOcrText = "";
      lastOcrLines = [];
      lastExtractionResult = null;

      ocrIdDisplay.textContent = "OCR Session: chưa chạy OCR cho file mới";
      runExtractBtn.disabled = true;
      pageSelect.classList.add("hidden");
      pageSelect.innerHTML = "";
      runOcrBtn.disabled = false;
      toggleBoxesBtn.disabled = true;
      statusText.className = "status";
      statusText.textContent = `Đã chọn: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;

      const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
      if (isPdf) {
        currentImage = null;
        canvas.width = 0;
        canvas.height = 0;
        statusText.textContent += " — Bấm Chạy OCR để render và nhận diện.";
        return;
      }

      const reader = new FileReader();
      reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
          currentImage = img;
          drawPreview();
        };
        img.src = e.target.result;
      };
      reader.readAsDataURL(file);
    }

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => handleFileSelected(e.target.files[0]));

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length > 0) {
        handleFileSelected(e.dataTransfer.files[0]);
      }
    });

    pageSelect.addEventListener("change", () => drawPreview());

    toggleBoxesBtn.addEventListener("click", () => {
      showBoxes = !showBoxes;
      drawPreview();
    });

    copyResultBtn.addEventListener("click", async () => {
      let textToCopy = extractedJsonArea.value;
      if (activeTab === "full") textToCopy = fullTextArea.value;
      else if (activeTab === "json") textToCopy = jsonArea.value;
      await navigator.clipboard.writeText(textToCopy);
      statusText.className = "status ok";
      statusText.textContent = "Đã copy nội dung tab hiện tại vào clipboard.";
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeTab = btn.dataset.tab;
        document.getElementById("tab-extracted").classList.toggle("hidden", activeTab !== "extracted");
        document.getElementById("tab-full").classList.toggle("hidden", activeTab !== "full");
        linesContainer.classList.toggle("hidden", activeTab !== "lines");
        document.getElementById("tab-json").classList.toggle("hidden", activeTab !== "json");
      });
    });

    function refreshRawPayload() {
      jsonArea.value = JSON.stringify({
        ocr_id: lastOcrId,
        is_pdf: lastResultIsPdf,
        page_count: currentPages.length,
        line_count: currentLines.length,
        full_text: lastOcrText,
        extraction: lastExtractionResult,
        pages: currentPages,
        lines: currentLines,
      }, null, 2);
    }

    runOcrBtn.addEventListener("click", async () => {
      if (!currentFile) return;
      runOcrBtn.disabled = true;
      runExtractBtn.disabled = true;
      statusText.className = "status";
      statusText.textContent = "Phần 1: Đang chạy OCR...";

      const formData = new FormData();
      formData.append("file", currentFile);
      if (detModelSelect.value) formData.append("det_model", detModelSelect.value);
      if (vietWeightsSelect.value) formData.append("viet_weights", vietWeightsSelect.value);
      if (minWidthInput.value !== "") formData.append("det_min_width", minWidthInput.value);
      if (padInput.value !== "") formData.append("pad", padInput.value);
      formData.append("auto_escalate", autoEscalateCheckbox.checked ? "true" : "false");

      try {
        const res = await fetch("/ocr", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || `HTTP ${res.status}`);
        }

        lastOcrId = data.ocr_id;
        lastOcrText = data.full_text || "";
        lastOcrLines = data.lines || [];
        lastExtractionResult = null;

        currentLines = lastOcrLines;
        currentPages = data.pages || [];
        lastResultIsPdf = Boolean(data.is_pdf);
        showBoxes = true;

        ocrIdDisplay.textContent = `OCR Session: ${lastOcrId} (đã lưu — có thể trích xuất nhiều lần không cần OCR lại)`;
        runExtractBtn.disabled = false;

        if (currentPages.length > 0 && lastResultIsPdf) {
          pageSelect.innerHTML = "";
          currentPages.forEach((p) => {
            const opt = document.createElement("option");
            opt.value = String(p.page);
            opt.textContent = `Trang ${p.page} (${p.page_ms} ms)`;
            pageSelect.appendChild(opt);
          });
          pageSelect.classList.remove("hidden");
        } else {
          pageSelect.classList.add("hidden");
        }

        drawPreview();

        const timing = data.timing || {};
        mDet.textContent = timing.det_ms !== undefined ? `${timing.det_ms} ms` : "-";
        mRec.textContent = timing.rec_ms !== undefined ? `${timing.rec_ms} ms` : "-";
        mOcrTotal.textContent = timing.total_ms !== undefined ? `${timing.total_ms} ms` : "-";
        mSpeed.textContent = timing.lines_per_sec !== undefined ? `${timing.lines_per_sec} l/s` : "-";
        mExtract.textContent = "-";

        fullTextArea.value = lastOcrText;
        extractedJsonArea.value = "";
        lineCountBadge.textContent = String(currentLines.length);

        linesContainer.innerHTML = "";
        currentLines.forEach((item, idx) => {
          const div = document.createElement("div");
          div.className = "line-item";
          const pagePrefix = item.page ? `[T${item.page}] ` : "";
          const lineMsText = item.rec_ms !== undefined ? `${item.rec_ms} ms` : "";
          div.innerHTML = `
            <div class="line-left">
              <span class="line-idx">#${item.index ?? idx}</span>
              <span>${pagePrefix}${(item.text || "").replace(/</g, "&lt;")}</span>
            </div>
            <span class="line-ms">${lineMsText}</span>
          `;
          linesContainer.appendChild(div);
        });

        refreshRawPayload();
        toggleBoxesBtn.disabled = currentLines.length === 0;
        copyResultBtn.disabled = !lastOcrText;

        statusText.className = "status ok";
        statusText.textContent = `OCR xong (${timing.total_ms ?? "-"} ms, ${currentLines.length} dòng). Chọn chế độ trích xuất và bấm Trích xuất JSON.`;
      } catch (err) {
        statusText.className = "status err";
        statusText.textContent = `Lỗi OCR: ${err.message}`;
      } finally {
        runOcrBtn.disabled = false;
        if (lastOcrId) runExtractBtn.disabled = false;
      }
    });

    runExtractBtn.addEventListener("click", async () => {
      if (!lastOcrId && !lastOcrText) return;
      runExtractBtn.disabled = true;
      const mode = extractModeSelect.value;
      statusText.className = "status";
      statusText.textContent = mode === "llm"
        ? `Phần 2: Đang trích xuất bằng LLM (${llmModelSelect.value}) trên kết quả OCR đã lưu...`
        : "Phần 3: Đang trích xuất không dùng LLM (Rule/Regex) trên kết quả OCR đã lưu...";

      const endpoint = mode === "llm" ? "/extract/llm" : "/extract/rule";
      const bodyPayload = {
        ocr_id: lastOcrId,
        ocr_text: lastOcrText,
        lines: lastOcrLines,
        schema_type: schemaTypeSelect.value || "auto",
        llm_model: mode === "llm" ? (llmModelSelect.value || null) : null,
      };

      try {
        const res = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(bodyPayload),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || `HTTP ${res.status}`);
        }

        lastExtractionResult = data.extraction || data;
        mExtract.textContent = lastExtractionResult.extract_ms !== undefined
          ? `${lastExtractionResult.extract_ms} ms`
          : "-";

        extractedJsonArea.value = JSON.stringify(
          lastExtractionResult.data ?? lastExtractionResult,
          null,
          2
        );
        refreshRawPayload();
        copyResultBtn.disabled = !extractedJsonArea.value;

        statusText.className = "status ok";
        statusText.textContent = `Trích xuất xong (${mode.toUpperCase()}, ${lastExtractionResult.extract_ms ?? "-"} ms) — không cần OCR lại.`;
      } catch (err) {
        statusText.className = "status err";
        statusText.textContent = `Lỗi trích xuất: ${err.message}`;
      } finally {
        runExtractBtn.disabled = false;
      }
    });

    loadHealth();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index_page():
    return HTML_PAGE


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
    if req.schema_type and req.schema_type not in AVAILABLE_SCHEMA_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"schema_type không hợp lệ. Hỗ trợ: {', '.join(AVAILABLE_SCHEMA_TYPES)}.",
        )

    session = _get_ocr_session(req.ocr_id)
    ocr_text = req.ocr_text if req.ocr_text is not None else (session.get("full_text", "") if session else "")
    lines = req.lines if req.lines is not None else (session.get("lines", []) if session else [])

    if not (ocr_text or "").strip() and not lines:
        raise HTTPException(
            status_code=400,
            detail="Không tìm thấy dữ liệu OCR hợp lệ (cần ocr_id còn hiệu lực hoặc ocr_text/lines).",
        )

    try:
        extraction = extract_with_llm(
            ocr_text=ocr_text or "",
            lines=lines,
            schema_type=req.schema_type,
            model=req.llm_model,
            base_url=DEFAULT_OLLAMA_BASE_URL,
        )
        return {
            "ocr_id": req.ocr_id,
            "extraction": extraction,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi trích xuất LLM: {exc}") from exc


@app.post("/extract/rule")
async def extract_endpoint_rule(req: ExtractRequest):
    """Phần 3: Trích xuất JSON không dùng LLM (rule + regex) từ ocr_id hoặc lines/ocr_text có sẵn."""
    if req.schema_type and req.schema_type not in AVAILABLE_SCHEMA_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"schema_type không hợp lệ. Hỗ trợ: {', '.join(AVAILABLE_SCHEMA_TYPES)}.",
        )

    session = _get_ocr_session(req.ocr_id)
    lines = req.lines if req.lines is not None else (session.get("lines", []) if session else [])
    ocr_text = req.ocr_text if req.ocr_text is not None else (session.get("full_text", "") if session else "")

    if not lines and not (ocr_text or "").strip():
        raise HTTPException(
            status_code=400,
            detail="Không tìm thấy dữ liệu OCR hợp lệ (cần ocr_id còn hiệu lực hoặc lines/ocr_text).",
        )

    try:
        extraction = extract_without_llm(
            lines=lines,
            ocr_text=ocr_text or "",
            schema_type=req.schema_type,
        )
        return {
            "ocr_id": req.ocr_id,
            "extraction": extraction,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi trích xuất rule: {exc}") from exc
