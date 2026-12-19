"""Wykrywanie i usuwanie napisów ze zdjęć (detektor tekstu w scenach RapidOCR/DBNet + inpainting OpenCV).

Wszystko w pamięci, nic nie jest zapisywane na dysk.
"""
from __future__ import annotations

import io
import os
import re
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

# ---------------------------------------------------------------- limity ----
MAX_BYTES = int(os.getenv("MAX_BYTES", 10 * 1024 * 1024))          # 10 MB
MAX_SIDE = int(os.getenv("MAX_SIDE", 6000))                         # px
MAX_PIXELS = int(os.getenv("MAX_PIXELS", 25_000_000))               # 25 Mpx
MIN_SCORE = float(os.getenv("MIN_SCORE", 0.6))                      # pewność detektora, od której usuwamy
FLAG_SCORE = float(os.getenv("FLAG_SCORE", 0.25))                   # poniżej: ignorujemy, powyżej: flaga "do kontroli"
DET_MAX_SIDE = int(os.getenv("DET_MAX_SIDE", 960))                  # px, rozdzielczość pracy detektora (pamięć!)
WORK_MAX_SIDE = int(os.getenv("WORK_MAX_SIDE", 2000))                # px, większe zdjęcia zmniejszamy przed obróbką
MAX_MASK_RATIO = float(os.getenv("MAX_MASK_RATIO", 0.20))           # >20% obrazu = nie ruszamy

ALLOWED_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}

# Jedyny tekst, którego NIE usuwamy: wymiary i wagi/pojemności (liczba + jednostka, "10 x 5", "Ø 8").
PROTECTED_PATTERNS = [
    r"\d+(?:[.,]\d+)?\s?(?:mm|cm|dm|m|km|kg|g|mg|ml|cl|dl|l|inch|in|zoll|oz|lb|ft|cal|\")(?![a-z])",
    r"\d+(?:[.,]\d+)?\s?[x×]\s?\d+",
    r"[Ø⌀]\s?\d",
]
_PROTECTED = [re.compile(p, re.I) for p in PROTECTED_PATTERNS]

# ------------------------------------------------------------- detektor ----
_engine = None
_engine_lock = threading.Lock()


INFOGRAPHIC_UNCERTAIN = int(os.getenv("INFOGRAPHIC_UNCERTAIN", 999))   # tyle nieczytelnych linii obok usuwanych = infografika
INFOGRAPHIC_COMPLEX = int(os.getenv("INFOGRAPHIC_COMPLEX", 999))       # tyle napisów na złożonym tle = infografika
DET_MODEL = os.getenv("DET_MODEL", "")   # ścieżka do det ONNX (np. PP-OCRv5 server); puste = domyślny v3 mobile


def _use_custom_detector(engine) -> None:
    """Podmienia detektor na własny model ONNX (PP-OCRv5), jeśli ustawiono DET_MODEL."""
    if not DET_MODEL or not os.path.isfile(DET_MODEL):
        return
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.getenv("DET_THREADS", 1))
    so.inter_op_num_threads = 1
    so.enable_mem_pattern = False
    if os.getenv("DET_LOW_MEM", "0") == "1":     # mniej pamięci kosztem szybkości
        so.enable_cpu_mem_arena = False
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(DET_MODEL, so, providers=["CPUExecutionProvider"])
    inp, outn = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    class _Infer:
        def __call__(self, x):
            return [sess.run([outn], {inp: x})[0]]
    det = engine.text_detector
    det.infer = _Infer()
    op = det.preprocess_op[0]      # ogranicz dłuższy bok (domyślne 'min' powiększałoby małe obrazy)
    op.limit_type = "max"
    op.limit_side_len = DET_MAX_SIDE


def _get_engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            from rapidocr_onnxruntime import RapidOCR  # import leniwy: szybki start serwera
            try:   # oszczędność pamięci i brak rywalizacji wątków na słabym hostingu
                import rapidocr_onnxruntime.utils as _U
                _orig = _U.SessionOptions

                def _opts():
                    o = _orig()
                    o.intra_op_num_threads = 1
                    o.inter_op_num_threads = 1
                    o.enable_mem_pattern = False
                    return o
                _U.SessionOptions = _opts
            except Exception:
                pass
            _engine = RapidOCR()
            _use_custom_detector(_engine)
        return _engine


def warm_up() -> None:
    """Ładuje modele (wywoływane w tle przy starcie)."""
    try:
        detect(np.full((64, 64, 3), 255, np.uint8))
    except Exception:
        pass


class ImageError(Exception):
    """Nieprawidłowy plik wejściowy (zły format, za duży itd.)."""

    def __init__(self, code: str, message: str, http_status: int = 422):
        super().__init__(message)
        self.code, self.message, self.http_status = code, message, http_status


@dataclass
class Region:
    x: int
    y: int
    w: int
    h: int
    text: str = ""
    conf: float = 0.0            # 0-100
    poly: np.ndarray | None = None
    protected: bool = False
    protected_reason: str = ""
    uniform_bg: bool = False
    in_margin: bool = False
    candidate: bool = False
    skip_reason: str = ""
    complex_bg: bool = False

    def box(self):
        return [self.x, self.y, self.w, self.h]

    def to_dict(self):
        return {
            "box": self.box(), "text": self.text, "confidence": round(self.conf, 1),
            "protected": self.protected, "protected_reason": self.protected_reason,
            "uniform_background": self.uniform_bg, "in_margin": self.in_margin,
            "removal_candidate": self.candidate, "skip_reason": self.skip_reason,
        }


@dataclass
class Analysis:
    width: int
    height: int
    fmt: str
    regions: list[Region] = field(default_factory=list)
    ocr_error: str = ""

    @property
    def has_text(self) -> bool:
        return bool(self.regions)

    @property
    def avg_conf(self) -> float:
        return float(np.mean([r.conf for r in self.regions])) if self.regions else 0.0

    def review_reasons(self) -> list[str]:
        reasons = []
        if self.ocr_error:
            reasons.append(f"blad_ocr:{self.ocr_error}")
        if any(r.skip_reason.startswith("niepewny") for r in self.regions):
            reasons.append("tekst_trudny_do_odczytu_lub_niepewny(zostaje_na_zdjeciu)")
        return reasons

    def candidates(self) -> list[Region]:
        return [r for r in self.regions if r.candidate]


# ------------------------------------------------------------- wczytanie ----
def load_image(data: bytes) -> tuple[Image.Image, str]:
    if not data:
        raise ImageError("empty_file", "Pusty plik.", 400)
    if len(data) > MAX_BYTES:
        raise ImageError("file_too_large", f"Plik większy niż {MAX_BYTES // (1024*1024)} MB.", 413)
    try:
        img = Image.open(io.BytesIO(data))
        fmt = (img.format or "").upper()
        if fmt not in ALLOWED_FORMATS:
            raise ImageError("unsupported_format", f"Format {fmt or '?'} nieobsługiwany (JPG, PNG, WEBP).", 415)
        w, h = img.size
        if max(w, h) > MAX_SIDE or w * h > MAX_PIXELS:
            raise ImageError("resolution_too_large", f"Rozdzielczość {w}x{h} przekracza limit.", 413)
        img.load()
    except ImageError:
        raise
    except Exception:
        raise ImageError("invalid_image", "Plik nie jest poprawnym obrazem.", 415)
    return img, fmt


def _to_bgr(img: Image.Image) -> tuple[np.ndarray, np.ndarray | None]:
    img = ImageOps.exif_transpose(img)
    alpha = None
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        alpha = np.array(rgba.getchannel("A"))
        rgb = np.array(rgba.convert("RGB"))
    else:
        rgb = np.array(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), alpha


# --------------------------------------------------------------- detekcja ----
def _is_protected(text: str) -> str:
    for p in _PROTECTED:
        m = p.search(text)
        if m:
            # linia z wymiarem + normalnym zdaniem (np. "3 In 1 Montessori Toys for Kids") nie jest wymiarem
            rest = text
            for q in _PROTECTED:
                rest = q.sub(" ", rest)
            if len(re.findall(r"[^\W\d_]{3,}", rest)) >= 3:
                continue
            return m.group(0)
    return ""


def _alnum(text: str) -> int:
    return sum(c.isalnum() for c in text)


def _ring_stats(bgr: np.ndarray, x, y, w, h, pad=6):
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    roi = bgr[y0:y1, x0:x1]
    inner = np.zeros(roi.shape[:2], bool)
    inner[max(0, y - y0):y - y0 + h, max(0, x - x0):x - x0 + w] = True
    ring = roi[~inner]
    if len(ring) < 10:
        return np.array([255, 255, 255]), 999.0
    return np.median(ring, axis=0), float(np.mean(np.std(ring, axis=0)))


def detect(bgr: np.ndarray) -> list[tuple[np.ndarray, str, float]]:
    """Zwraca listę (wielokąt Nx2, tekst, pewność 0-1) dla linii tekstu."""
    h, w = bgr.shape[:2]
    scale = min(1.0, DET_MAX_SIDE / max(h, w))
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    res, _ = _get_engine()(small, use_cls=False)
    out = []
    for item in res or []:
        poly = np.array(item[0], dtype=np.float32) / scale
        out.append((poly, str(item[1]), float(item[2])))
    return out


def run_ocr(bgr: np.ndarray) -> list[Region]:
    H, W = bgr.shape[:2]
    regions: list[Region] = []
    for poly, text, score in detect(bgr):
        x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
        x, y = max(0, x), max(0, y)
        w, h = min(W - x, w), min(H - y, h)
        if w < 4 or h < 4 or score < FLAG_SCORE:
            continue
        has_text = _alnum(text) > 0                      # same gwiazdki/ikony = nie tekst
        r = Region(x, y, w, h, text, score * 100, poly)
        reason = _is_protected(text)
        r.protected, r.protected_reason = bool(reason), reason
        _, std = _ring_stats(bgr, x, y, w, h)
        r.uniform_bg = std < 14
        r.complex_bg = not r.uniform_bg
        cy = (y + h / 2) / H; cx = (x + w / 2) / W
        r.in_margin = cy < 0.16 or cy > 0.84 or cx < 0.08 or cx > 0.92
        if not has_text:
            r.skip_reason = "symbol_nie_tekst"
        elif r.protected:
            r.skip_reason = f"wymiar:{reason}"
        elif score < MIN_SCORE:
            r.skip_reason = "niepewny:niska_pewnosc_detekcji"
        elif not any(c.isalpha() for c in text):
            r.skip_reason = "niepewny:same_cyfry(moga_byc_na_produkcie)"
        elif w < 0.8 * h:
            r.skip_reason = "niepewny:pionowy_ksztalt(moze_byc_produkt)"
        else:
            r.candidate = True
        regions.append(r)
    return regions


def analyze(data: bytes) -> Analysis:
    img, fmt = load_image(data)
    bgr, _ = _to_bgr(img)
    a = Analysis(width=bgr.shape[1], height=bgr.shape[0], fmt=fmt)
    try:
        a.regions = run_ocr(bgr)
    except Exception:
        a.ocr_error = "detektor"
    return a


# ---------------------------------------------------------------- inpaint ----
def _poly_mask(shape, poly: np.ndarray, grow: int) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [poly.astype(np.int32)], 255)
    if grow > 0:
        k = grow * 2 + 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m


def _build_mask(bgr: np.ndarray, items: list[tuple[np.ndarray, tuple[int, int, int, int]]], full: bool = False) -> np.ndarray:
    """Maska liter (a nie całego prostokąta), żeby nie niszczyć tła. full=True: cały wielokąt (tryb awaryjny)."""
    H, W = bgr.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for poly, (x, y, w, h) in items:
        grow = max(3, int(h * 0.18))
        area = _poly_mask(bgr.shape, poly, grow)
        if full:
            m = _poly_mask(bgr.shape, poly, max(4, int(h * 0.25)))
            mask = np.maximum(mask, m)
            continue
        pad = grow + 4
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        roi = bgr[y0:y1, x0:x1]
        bg, std = _ring_stats(bgr, x0, y0, x1 - x0, y1 - y0)
        if std < 14:   # jednolite tło: piksele różniące się od koloru tła
            diff = np.abs(roi.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
        else:          # złożone tło: lokalny kontrast względem rozmytego tła (litery + obwódka)
            g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            k = max(5, int(h * 0.6) | 1)
            diff = cv2.absdiff(g, cv2.medianBlur(g, min(k, 99) | 1))
        inside = area[y0:y1, x0:x1] > 0
        vals = diff[inside]
        thr = max(6, int(0.18 * np.percentile(vals, 99))) if vals.size else 6
        m = ((diff > thr) & inside).astype(np.uint8) * 255
        if (m[inside] > 0).mean() < 0.04:                 # za mało pikseli liter: bierzemy cały wielokąt
            m = inside.astype(np.uint8) * 255
        k = max(5, int(round(h * 0.2)) | 1)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        m = cv2.bitwise_and(m, area[y0:y1, x0:x1])
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], m)
    return mask


@dataclass
class Result:
    modified: bool
    data: bytes
    content_type: str
    status: str
    reason: str = ""
    removed: int = 0
    needs_review: bool = False


def _encode(bgr: np.ndarray, alpha, fmt: str) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if alpha is not None and fmt in ("PNG", "WEBP"):
        pil = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
    else:
        pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    if fmt == "JPEG":
        pil.save(buf, "JPEG", quality=95, subsampling=0, optimize=True)
    elif fmt == "PNG":
        pil.save(buf, "PNG", optimize=True)
    else:
        pil.save(buf, "WEBP", quality=95)
    return buf.getvalue()


def _inpaint(bgr: np.ndarray, mask: np.ndarray, biggest_h: int) -> np.ndarray:
    radius = 3 if biggest_h < 50 else 6
    return cv2.inpaint(bgr, mask, radius, cv2.INPAINT_TELEA)


def _residual(out: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[int]:
    """Indeksy obszarów, w których po obróbce detektor nadal widzi tekst."""
    bad = set()
    for poly, text, score in detect(out):
        if score < 0.6 or _alnum(text) < 3:
            continue
        bx, by, bw, bh = cv2.boundingRect(poly.astype(np.int32))
        for i, (x, y, w, h) in enumerate(boxes):
            iw = max(0, min(bx + bw, x + w) - max(bx, x)); ih = max(0, min(by + bh, y + h) - max(by, y))
            if iw * ih > 0.3 * min(bw * bh, w * h):
                bad.add(i)
    return sorted(bad)


def _promote_banner_neighbors(found: list) -> None:
    """Niepewny tekst (niska pewność detekcji) w tym samym pasku co pewny napis = część tej samej nakładki."""
    cands = [r for r in found if r.candidate]
    for r in found:
        if r.candidate or r.skip_reason != "niepewny:niska_pewnosc_detekcji":
            continue
        if sum(c.isalpha() for c in r.text) < 3:
            continue
        for c in cands:
            gap = max(c.y - (r.y + r.h), r.y - (c.y + c.h), 0)
            ov = min(r.x + r.w, c.x + c.w) - max(r.x, c.x)
            if gap <= 2.5 * max(r.h, c.h) and ov > 0:
                r.candidate, r.skip_reason = True, ""
                break


def _new_text(out: np.ndarray, boxes: list) -> list:
    """Tekst widoczny dopiero po pierwszym czyszczeniu (np. drugi wiersz nakładki), poza dotychczasowymi obszarami."""
    extra = []
    for poly, text, score in detect(out):
        if score < MIN_SCORE or _alnum(text) < 3 or sum(c.isalpha() for c in text) < 3 or _is_protected(text):
            continue
        bx, by, bw, bh = cv2.boundingRect(poly.astype(np.int32))
        if bw < 0.8 * bh:
            continue
        if any(max(0, min(bx + bw, x + w) - max(bx, x)) * max(0, min(by + bh, y + h) - max(by, y)) > 0.3 * bw * bh
               for x, y, w, h in boxes):
            continue
        extra.append((poly, (bx, by, bw, bh)))
    return extra


def _edge(profile: np.ndarray, lo: int, hi: int, step: int):
    """Najsilniejszy skok jasności w profilu między lo i hi (indeks, różnica)."""
    best, bi = 0.0, None
    for i in range(max(2, lo), min(len(profile) - 2, hi)):
        d = float(profile[i + step] - profile[i - step])
        if abs(d) > abs(best):
            best, bi = d, i
    return bi, best


def _unblend_band(img: np.ndarray, boxes: list) -> tuple[np.ndarray, int]:
    """Zdejmuje półprzezroczysty pasek (belkę) pod usuniętym napisem: piksel = k*tło + b -> tło = (piksel-b)/k."""
    out = img.copy()
    H, W = out.shape[:2]
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
    done = 0
    for x, y, w, h in boxes:
        cx0, cx1 = max(0, x), min(W, x + w)
        if cx1 - cx0 < 20:
            continue
        rows = np.median(gray[:, cx0:cx1], axis=1)
        t, dt = _edge(rows, y - 4 * h, y, 2)
        b, db = _edge(rows, y + h, y + h + 4 * h, 2)
        def steady(i, d, horiz=True):
            # krawędź nakładki = prosty, równy skok jasności wzdłuż całej szerokości napisu
            if i is None or abs(d) <= 8:
                return False
            a = gray[i - 2, cx0:cx1] if horiz else None
            bnd = gray[i + 2, cx0:cx1]
            diff = bnd - a
            return float(((np.sign(diff) == np.sign(d)) & (np.abs(diff) > 5)).mean()) > 0.8
        top = t if steady(t, dt) else 0
        bot = b if steady(b, db) else H - 1
        if top == 0 or bot == H - 1:   # pasek musi mieć obie krawędzie (górną i dolną) w obrazie
            if not (top == 0 and steady(b, db) and b < H * 0.3) and not (bot == H - 1 and steady(t, dt) and t > H * 0.7):
                continue
        r0, r1 = top + 3, bot - 3
        if r1 - r0 < h:
            continue
        cols = np.median(gray[r0:r1, :], axis=0)
        l, dl = _edge(cols, 0, x, 2)
        r, dr = _edge(cols, x + w, W, 2)
        left = l if l is not None and abs(dl) > 8 else 0
        right = r if r is not None and abs(dr) > 8 else W - 1
        # pary piksel w pasku / piksel tuż obok poza paskiem
        ins, outs = [], []
        if top > 3:
            ins.append(out[top + 3, left + 3:right - 3]); outs.append(out[top - 3, left + 3:right - 3])
        if bot < H - 4:
            ins.append(out[bot - 3, left + 3:right - 3]); outs.append(out[bot + 3, left + 3:right - 3])
        if left > 3:
            ins.append(out[top + 3:bot - 3, left + 3]); outs.append(out[top + 3:bot - 3, left - 3])
        if right < W - 4:
            ins.append(out[top + 3:bot - 3, right - 3]); outs.append(out[top + 3:bot - 3, right + 3])
        if not ins:
            continue
        a_in = np.concatenate(ins).astype(np.float32).reshape(-1, 3)
        a_out = np.concatenate(outs).astype(np.float32).reshape(-1, 3)
        if len(a_in) < 40:
            continue
        # wspólne k (przezroczystość) dla 3 kanałów, osobne b (kolor belki)
        n = len(a_out)
        A = np.zeros((3 * n, 4), np.float32)
        A[:, 0] = a_out.T.reshape(-1)
        for c in range(3):
            A[c * n:(c + 1) * n, 1 + c] = 1
        y_ = a_in.T.reshape(-1)
        if np.std(a_out) < 10:
            continue
        sol, *_ = np.linalg.lstsq(A, y_, rcond=None)
        k = float(sol[0]); bb = sol[1:].astype(np.float32)
        err = float(np.sqrt(np.mean((A @ sol - y_) ** 2)))
        if not (0.2 < k < 0.9) or err > 18:
            continue
        reg = out[top:bot + 1, left:right + 1].astype(np.float32)
        out[top:bot + 1, left:right + 1] = np.clip((reg - bb) / k, 0, 255).astype(np.uint8)
        seam = np.zeros((H, W), np.uint8)
        cv2.rectangle(seam, (left, top), (right, bot), 255, 3)
        out = cv2.inpaint(out, seam, 3, cv2.INPAINT_TELEA)
        done += 1
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return out, done


def process(data: bytes, mode: str = "safe", regions: list[list[int]] | None = None) -> Result:
    """mode: safe (domyślnie: nic nie zmienia) | regions (tylko wskazane obszary) | auto (usuwa wszystkie napisy poza wymiarami)."""
    img, fmt = load_image(data)
    ctype = ALLOWED_FORMATS[fmt]

    def original(status, reason="", review=False):
        return Result(False, data, ctype, status, reason, 0, review)

    if mode == "safe":
        return original("unchanged_safe_mode", "Tryb bezpieczny: obraz zwrócony bez zmian.")

    scale = 1.0
    if WORK_MAX_SIDE and max(img.size) > WORK_MAX_SIDE:
        img = ImageOps.exif_transpose(img)
        scale = WORK_MAX_SIDE / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    bgr, alpha = _to_bgr(img)
    del img
    H, W = bgr.shape[:2]
    leftovers = False
    complex_removed = False

    if mode == "regions":
        items = []
        for b in regions or []:
            if len(b) != 4:
                raise ImageError("bad_regions", "Każdy region to [x, y, szerokość, wysokość].", 400)
            x, y, w, h = [int(round(v * scale)) for v in b]
            x, y = max(0, x), max(0, y)
            w, h = min(W - x, w), min(H - y, h)
            if w < 2 or h < 2:
                raise ImageError("bad_regions", "Region poza obrazem lub zbyt mały.", 400)
            poly = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)
            items.append((poly, (x, y, w, h)))
        if not items:
            return original("unchanged_no_regions", "Nie podano regionów.")
    elif mode == "auto":
        try:
            found = run_ocr(bgr)
        except Exception as e:
            return original("unchanged_ocr_error", f"Błąd detektora: {type(e).__name__}", True)
        if not found:
            return original("unchanged_no_text", "Nie wykryto tekstu.")
        _promote_banner_neighbors(found)
        cands = [r for r in found if r.candidate]
        leftovers = any(r.skip_reason.startswith("niepewny") for r in found)
        if not cands:
            if leftovers:
                return original("unchanged_needs_review", "; ".join(sorted({r.skip_reason for r in found if r.skip_reason.startswith('niepewny')})), True)
            return original("unchanged_only_dimensions", "Wykryto tylko wymiary (lub symbole) - zostawione.")
        uncertain = [r for r in found if r.skip_reason.startswith("niepewny")]
        cx_cands = [r for r in cands if r.complex_bg]
        # infografika / stylizowane napisy: część tekstu nieczytelna albo dużo napisów na grafice -
        # czyszczenie zostawiłoby plamy i resztki, więc oddajemy oryginał do ręcznej kontroli
        if (len(uncertain) >= INFOGRAPHIC_UNCERTAIN and cands) or len(cx_cands) >= INFOGRAPHIC_COMPLEX:
            return original("unchanged_infographic", "Wygląda na infografikę/stylizowane napisy - zwrócono oryginał do sprawdzenia.", True)
        items = [(r.poly, tuple(r.box())) for r in cands]
        complex_removed = any(r.complex_bg for r in cands)
    else:
        raise ImageError("bad_mode", "mode: safe | regions | auto", 400)

    boxes = [b for _, b in items]
    biggest = max(b[3] for b in boxes)
    retried = False
    out = None
    for attempt in (0, 1):
        mask = _build_mask(bgr, items, full=bool(attempt))
        ratio = float((mask > 0).mean())
        if ratio > MAX_MASK_RATIO:
            return original("unchanged_mask_too_large", f"Maska obejmuje {ratio:.0%} obrazu.", True)
        out = _inpaint(bgr, mask, biggest)
        try:
            bad = _residual(out, boxes)
        except Exception:
            return original("unchanged_verify_error", "Nie udało się zweryfikować wyniku - zwrócono oryginał.", True)
        if not bad:
            break
        retried = True
        if attempt == 1:
            return original("unchanged_residual_text", "Po obróbce nadal widać tekst - zwrócono oryginał.", True)

    if mode == "auto":
        extra = _new_text(out, boxes)       # drugi przebieg po całym obrazie
        if extra:
            items = items + extra
            boxes = [b for _, b in items]
            mask = _build_mask(bgr, items)
            if float((mask > 0).mean()) <= MAX_MASK_RATIO:
                out2 = _inpaint(bgr, mask, max(b[3] for b in boxes))
                if not _residual(out2, boxes):
                    out, retried = out2, True
        if os.getenv("UNBLEND_BANDS", "true") == "true":
            out, nb = _unblend_band(out, boxes)
            if nb:
                complex_removed = True

    # do kontroli: zostały niepewne teksty, usuwano na złożonym tle (możliwe ślady) albo użyto trybu awaryjnego
    return Result(True, _encode(out, alpha, fmt), ctype, "modified", "", len(boxes), leftovers or complex_removed or retried)
