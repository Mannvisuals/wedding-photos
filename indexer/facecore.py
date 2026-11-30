"""Shared face detection / embedding helpers (used by the indexer and the web app)."""
import io
import os

import numpy as np
from PIL import Image, ImageOps

try:  # iPhone HEIC support
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

MIN_FACE_PX = 36      # ignore tiny background faces
MIN_DET_SCORE = 0.55  # detector confidence
DETECT_MAX_SIDE = 1600
MODEL_ROOT = os.environ.get("INSIGHTFACE_ROOT", os.path.expanduser("~/.insightface"))

_app = None


def get_model():
    global _app
    if _app is None:
        import onnxruntime as ort
        from insightface.app import FaceAnalysis
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        # Only detection + recognition (skip age/gender/landmark models -> faster)
        _app = FaceAnalysis(name="buffalo_l", root=MODEL_ROOT,
                            allowed_modules=["detection", "recognition"], providers=providers)
        _app.prepare(ctx_id=0 if "CUDAExecutionProvider" in providers else -1, det_size=(640, 640))
    return _app


def load_image(src, max_side: int = DETECT_MAX_SIDE) -> Image.Image:
    """Open from path or bytes, fix EXIF rotation, downscale, return RGB."""
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    img = Image.open(src)
    img.draft("RGB", (max_side, max_side))  # fast reduced-size JPEG decode
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = max_side / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return img


def detect_faces(img: Image.Image):
    """Return list of (embedding[512] float32 L2-normalized, det_score, area, bbox)."""
    bgr = np.asarray(img)[:, :, ::-1].copy()
    out = []
    for f in get_model().get(bgr):
        x1, y1, x2, y2 = f.bbox
        if f.det_score < MIN_DET_SCORE or min(x2 - x1, y2 - y1) < MIN_FACE_PX:
            continue
        out.append((f.normed_embedding.astype(np.float32), float(f.det_score),
                    float((x2 - x1) * (y2 - y1)), [float(v) for v in f.bbox]))
    return out
