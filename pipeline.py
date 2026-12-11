import os
import time
import traceback

# Đặt trước khi import paddle / paddleocr / paddlex
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image

# Tương thích Pillow >= 10 cho VietOCR
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

from paddleocr import TextDetection
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

AVAILABLE_DET_MODELS = [
    "PP-OCRv4_mobile_det",
    "PP-OCRv4_server_det",
]

AVAILABLE_VIET_WEIGHTS = [
    "vgg_transformer",
    "vgg_seq2seq",
]


def order_boxes(boxes: list[np.ndarray], row_tolerance: float | None = None) -> list[np.ndarray]:
    """Sắp xếp khung chữ theo từng hàng tự nhiên (từ trên xuống dưới, trái sang phải)."""
    if not boxes:
        return []

    heights = [
        max(1.0, float(np.max(box[:, 1]) - np.min(box[:, 1])))
        for box in boxes
    ]
    median_h = float(np.median(heights)) if heights else 20.0
    tol = row_tolerance if row_tolerance is not None else max(12.0, median_h * 0.55)

    items: list[tuple[float, float, np.ndarray]] = []
    for box in boxes:
        x_min = float(np.min(box[:, 0]))
        y_min = float(np.min(box[:, 1]))
        y_max = float(np.max(box[:, 1]))
        cy = (y_min + y_max) * 0.5
        items.append((cy, x_min, box))

    items.sort(key=lambda it: (it[0], it[1]))

    rows: list[list[tuple[float, float, np.ndarray]]] = []
    for cy, x_min, box in items:
        placed = False
        for row in rows:
            row_cy = sum(r[0] for r in row) / len(row)
            if abs(cy - row_cy) <= tol:
                row.append((cy, x_min, box))
                placed = True
                break
        if not placed:
            rows.append([(cy, x_min, box)])

    ordered: list[np.ndarray] = []
    for row in rows:
        row.sort(key=lambda it: it[1])
        ordered.extend(it[2] for it in row)

    return ordered


def load_image_bgr_white_bg(image_path: str) -> np.ndarray | None:
    """Đọc ảnh và ghép nền trắng nếu có kênh alpha (trong suốt)."""
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None

    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        white = np.full_like(rgb, 255.0)
        blended_rgb = rgb * alpha + white * (1.0 - alpha)
        return cv2.cvtColor(blended_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)

    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    return img[:, :, :3]


def preprocess_for_detection(img_bgr: np.ndarray, min_width: int = 850) -> np.ndarray:
    """Chỉ phóng to ảnh khi chiều rộng nhỏ hơn min_width để tránh làm nhòe ảnh đã rõ nét."""
    h, w = img_bgr.shape[:2]
    if min_width > 0 and w > 0 and w < min_width:
        scale = float(min_width) / float(w)
        return cv2.resize(
            img_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
    return img_bgr


def crop_polygon(
    img_bgr: np.ndarray,
    poly: np.ndarray,
    pad: int = 4,
) -> Image.Image | None:
    """Cắt vùng chữ theo polygon có thêm padding để hạn chế mất dấu thanh."""
    h, w = img_bgr.shape[:2]
    x_min = max(0, int(np.floor(np.min(poly[:, 0]))) - pad)
    y_min = max(0, int(np.floor(np.min(poly[:, 1]))) - pad)
    x_max = min(w, int(np.ceil(np.max(poly[:, 0]))) + pad)
    y_max = min(h, int(np.ceil(np.max(poly[:, 1]))) + pad)

    if x_max <= x_min or y_max <= y_min:
        return None

    crop_bgr = img_bgr[y_min:y_max, x_min:x_max]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop_rgb).convert("RGB")


def render_pdf_to_images(pdf_path: str, dpi: int = 200) -> list[np.ndarray]:
    """Chuyển từng trang PDF thành ảnh BGR (numpy array) để chạy OCR."""
    doc = fitz.open(pdf_path)
    images_bgr: list[np.ndarray] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    try:
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            img_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            images_bgr.append(img_bgr)
    finally:
        doc.close()

    return images_bgr


class VietOCRPipeline:
    def __init__(
        self,
        viet_weights: str = "vgg_transformer",
        device: str = "cpu",
        pad: int = 4,
        det_model_name: str = "PP-OCRv4_mobile_det",
        pdf_dpi: int = 200,
        det_min_width: int = 850,
        auto_escalate: bool = True,
    ):
        self.default_viet_weights = viet_weights
        self.device = device
        self.pad = pad
        self.default_det_model_name = det_model_name
        self.pdf_dpi = pdf_dpi
        self.det_min_width = det_min_width
        self.default_auto_escalate = auto_escalate

        self._det_cache: dict[str, TextDetection] = {}
        self._rec_cache: dict[str, Predictor] = {}

        self._get_detector(det_model_name)
        self._get_recognizer(viet_weights)

    def _get_detector(self, det_model_name: str) -> TextDetection:
        if det_model_name not in self._det_cache:
            try:
                self._det_cache[det_model_name] = TextDetection(
                    model_name=det_model_name,
                    enable_mkldnn=False,
                )
            except TypeError:
                self._det_cache[det_model_name] = TextDetection(model_name=det_model_name)
        return self._det_cache[det_model_name]

    def _get_recognizer(self, viet_weights: str) -> Predictor:
        if viet_weights not in self._rec_cache:
            cfg = Cfg.load_config_from_name(viet_weights)
            cfg["device"] = self.device
            cfg["predictor"]["beamsearch"] = False
            self._rec_cache[viet_weights] = Predictor(cfg)
        return self._rec_cache[viet_weights]

    def _extract_boxes(self, det_results) -> list[np.ndarray]:
        raw_boxes: list[np.ndarray] = []
        if not det_results:
            return raw_boxes

        for item in det_results:
            polys = getattr(item, "dt_polys", None)
            if polys is None and isinstance(item, dict):
                polys = item.get("dt_polys")
            if polys is None and hasattr(item, "res") and isinstance(item.res, dict):
                polys = item.res.get("dt_polys")
            if polys is None:
                continue

            for poly in polys:
                arr = np.asarray(poly, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[0] >= 4 and arr.shape[1] >= 2:
                    raw_boxes.append(arr[:4, :2])

        return order_boxes(raw_boxes)

    def _detect_boxes(
        self,
        img_bgr: np.ndarray,
        det_model_name: str,
        det_min_width: int,
        eff_pad: int,
        auto_escalate: bool,
    ) -> tuple[list[np.ndarray], np.ndarray, str, int]:
        detector = self._get_detector(det_model_name)
        det_input_bgr = preprocess_for_detection(img_bgr, min_width=det_min_width)
        det_input_rgb = cv2.cvtColor(det_input_bgr, cv2.COLOR_BGR2RGB)
        boxes = self._extract_boxes(list(detector.predict(input=det_input_rgb)))

        _, orig_w = img_bgr.shape[:2]
        should_escalate = (
            auto_escalate
            and det_model_name == "PP-OCRv4_mobile_det"
            and "PP-OCRv4_server_det" in AVAILABLE_DET_MODELS
            and (orig_w < 600 or len(boxes) < 8)
        )

        if should_escalate:
            srv_min_width = max(det_min_width, 1200)
            srv_pad = max(eff_pad, 6)
            srv_detector = self._get_detector("PP-OCRv4_server_det")
            srv_input_bgr = preprocess_for_detection(img_bgr, min_width=srv_min_width)
            srv_input_rgb = cv2.cvtColor(srv_input_bgr, cv2.COLOR_BGR2RGB)
            srv_boxes = self._extract_boxes(list(srv_detector.predict(input=srv_input_rgb)))
            if len(srv_boxes) > len(boxes):
                return srv_boxes, srv_input_bgr, "PP-OCRv4_server_det", srv_pad

        return boxes, det_input_bgr, det_model_name, eff_pad

    def _ocr_single_image(
        self,
        img_bgr: np.ndarray,
        recognizer: Predictor,
        det_model_name: str,
        page_number: int | None = None,
        det_min_width: int | None = None,
        pad: int | None = None,
        auto_escalate: bool = True,
    ) -> dict:
        t_page_start = time.perf_counter()
        eff_min_width = self.det_min_width if det_min_width is None else det_min_width
        eff_pad = self.pad if pad is None else pad

        t_det_start = time.perf_counter()
        ordered_boxes, det_input_bgr, used_det_model, final_pad = self._detect_boxes(
            img_bgr=img_bgr,
            det_model_name=det_model_name,
            det_min_width=eff_min_width,
            eff_pad=eff_pad,
            auto_escalate=auto_escalate,
        )
        det_ms = round((time.perf_counter() - t_det_start) * 1000, 2)

        orig_h, orig_w = img_bgr.shape[:2]
        det_h, det_w = det_input_bgr.shape[:2]
        sx = orig_w / float(det_w) if det_w > 0 else 1.0
        sy = orig_h / float(det_h) if det_h > 0 else 1.0

        t_rec_start = time.perf_counter()
        lines: list[dict] = []
        for idx, poly in enumerate(ordered_boxes):
            scaled_poly = np.column_stack([poly[:, 0] * sx, poly[:, 1] * sy])
            crop_pil = crop_polygon(img_bgr, scaled_poly, pad=final_pad)
            if crop_pil is None:
                continue

            t_line_start = time.perf_counter()
            text = recognizer.predict(crop_pil).strip()
            line_ms = round((time.perf_counter() - t_line_start) * 1000, 2)

            line_item = {
                "index": idx,
                "box": scaled_poly.tolist(),
                "text": text,
                "rec_ms": line_ms,
            }
            if page_number is not None:
                line_item["page"] = page_number
            lines.append(line_item)
        rec_ms = round((time.perf_counter() - t_rec_start) * 1000, 2)

        page_ms = round((time.perf_counter() - t_page_start) * 1000, 2)
        page_text = "\n".join(item["text"] for item in lines if item["text"])

        return {
            "page": page_number if page_number is not None else 1,
            "width": orig_w,
            "height": orig_h,
            "effective_det_model": used_det_model,
            "page_ms": page_ms,
            "det_ms": det_ms,
            "rec_ms": rec_ms,
            "line_count": len(lines),
            "text": page_text,
            "lines": lines,
        }

    def run_file_with_metrics(
        self,
        file_path: str,
        is_pdf: bool = False,
        det_min_width: int | None = None,
        pad: int | None = None,
        det_model_name: str | None = None,
        viet_weights: str | None = None,
        auto_escalate: bool | None = None,
    ) -> dict:
        try:
            t_total_start = time.perf_counter()

            eff_det_model = self.default_det_model_name if not det_model_name else det_model_name
            eff_viet_weights = self.default_viet_weights if not viet_weights else viet_weights
            eff_auto_escalate = self.default_auto_escalate if auto_escalate is None else auto_escalate

            self._get_detector(eff_det_model)
            recognizer = self._get_recognizer(eff_viet_weights)

            if is_pdf:
                pages_bgr = render_pdf_to_images(file_path, dpi=self.pdf_dpi)
                if not pages_bgr:
                    raise ValueError("File PDF không có trang nào để xử lý.")
            else:
                img_bgr = load_image_bgr_white_bg(file_path)
                if img_bgr is None:
                    raise ValueError(f"Không đọc được file ảnh: {file_path}")
                pages_bgr = [img_bgr]

            pages_out: list[dict] = []
            all_lines: list[dict] = []
            total_det_ms = 0.0
            total_rec_ms = 0.0
            effective_models: list[str] = []

            for page_idx, img_bgr in enumerate(pages_bgr, start=1):
                page_res = self._ocr_single_image(
                    img_bgr,
                    recognizer=recognizer,
                    det_model_name=eff_det_model,
                    page_number=page_idx if is_pdf else None,
                    det_min_width=det_min_width,
                    pad=pad,
                    auto_escalate=eff_auto_escalate,
                )
                pages_out.append(page_res)
                all_lines.extend(page_res["lines"])
                total_det_ms += page_res["det_ms"]
                total_rec_ms += page_res["rec_ms"]
                effective_models.append(page_res["effective_det_model"])

            total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
            line_count = len(all_lines)
            avg_ms_per_line = round(total_rec_ms / line_count, 2) if line_count > 0 else 0.0
            lines_per_sec = round((line_count * 1000.0) / total_ms, 2) if total_ms > 0 else 0.0

            unique_eff = list(dict.fromkeys(effective_models))
            effective_det_summary = unique_eff[0] if len(unique_eff) == 1 else ", ".join(unique_eff)

            return {
                "is_pdf": is_pdf,
                "page_count": len(pages_out),
                "models": {
                    "requested_det_model": eff_det_model,
                    "effective_det_model": effective_det_summary,
                    "viet_weights": eff_viet_weights,
                    "auto_escalate": eff_auto_escalate,
                },
                "pages": pages_out,
                "lines": all_lines,
                "timing": {
                    "det_ms": round(total_det_ms, 2),
                    "rec_ms": round(total_rec_ms, 2),
                    "total_ms": total_ms,
                    "avg_ms_per_line": avg_ms_per_line,
                    "lines_per_sec": lines_per_sec,
                },
            }
        except Exception:
            traceback.print_exc()
            raise

    def run_with_metrics(self, image_path: str) -> dict:
        return self.run_file_with_metrics(image_path, is_pdf=False)

    def run(self, image_path: str) -> list[dict]:
        return self.run_file_with_metrics(image_path, is_pdf=False)["lines"]
