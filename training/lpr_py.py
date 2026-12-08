"""lprcore 공유 라이브러리를 Python에서 호출하는 래퍼 (검증·학습 데이터 추출용)

C# PC 모듈과 같은 C API를 그대로 사용한다.
"""
from __future__ import annotations

import ctypes as C
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHAR = 32
MAX_CHARS = 10


class Rect(C.Structure):
    _fields_ = [("x", C.c_int), ("y", C.c_int), ("w", C.c_int), ("h", C.c_int)]


class Image(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_uint8)), ("width", C.c_int), ("height", C.c_int),
                ("stride", C.c_int), ("format", C.c_int)]


CLASSIFY_FN = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(C.c_uint8), C.c_int, C.POINTER(C.c_float), C.c_int)
NOW_FN = C.CFUNCTYPE(C.c_int64)


class Config(C.Structure):
    _fields_ = [("max_width", C.c_int), ("max_height", C.c_int), ("max_candidates", C.c_int),
                ("min_confidence", C.c_float), ("classify", CLASSIFY_FN), ("classify_user", C.c_void_p),
                ("now_us", NOW_FN)]


class Result(C.Structure):
    _fields_ = [("found", C.c_int), ("text", C.c_char * 48), ("confidence", C.c_float), ("is_ev", C.c_int),
                ("plate", Rect), ("num_chars", C.c_int), ("chars", Rect * MAX_CHARS), ("num_candidates", C.c_int),
                ("t_preprocess_us", C.c_int64), ("t_detect_us", C.c_int64), ("t_segment_us", C.c_int64),
                ("t_classify_us", C.c_int64), ("t_total_us", C.c_int64)]


def _lib_path() -> Path:
    name = {"win32": "lprcore.dll", "darwin": "liblprcore.dylib"}.get(sys.platform, "liblprcore.so")
    for p in [ROOT / "core" / "build" / name, ROOT / "core" / "build" / "Release" / name]:
        if p.exists():
            return p
    raise FileNotFoundError("lprcore 라이브러리를 먼저 빌드하세요 (core/README.md)")


class Lpr:
    """classifier(chars: np.ndarray[n,32,32] uint8) -> probs np.ndarray[n, num_classes]"""

    def __init__(self, classifier):
        self.lib = C.CDLL(str(_lib_path()))
        L = self.lib
        L.lpr_default_config.argtypes = [C.POINTER(Config)]
        L.lpr_create.argtypes = [C.POINTER(Config)]
        L.lpr_create.restype = C.c_void_p
        L.lpr_destroy.argtypes = [C.c_void_p]
        L.lpr_recognize.argtypes = [C.c_void_p, C.POINTER(Image), C.POINTER(Result)]
        L.lpr_last_chars.argtypes = [C.c_void_p, C.POINTER(C.POINTER(C.c_uint8))]
        L.lpr_num_classes.restype = C.c_int
        self.num_classes = L.lpr_num_classes()
        self.classifier = classifier

        def _cls(user, chars, n, probs, nc):
            try:
                arr = np.ctypeslib.as_array(chars, shape=(n * CHAR * CHAR,)).reshape(n, CHAR, CHAR).copy()
                p = np.asarray(self.classifier(arr), dtype=np.float32).reshape(n, nc)
                C.memmove(probs, p.ctypes.data, p.nbytes)
                return 0
            except Exception as e:  # noqa: BLE001
                print("classify error:", e, file=sys.stderr)
                return -1

        def _now():
            return int(time.perf_counter_ns() // 1000)

        self._cls = CLASSIFY_FN(_cls)
        self._now = NOW_FN(_now)
        cfg = Config()
        L.lpr_default_config(C.byref(cfg))
        cfg.classify = self._cls
        cfg.now_us = self._now
        self.ctx = L.lpr_create(C.byref(cfg))
        if not self.ctx:
            raise RuntimeError("lpr_create 실패")

    def recognize(self, bgr: np.ndarray) -> dict:
        bgr = np.ascontiguousarray(bgr)
        img = Image(bgr.ctypes.data_as(C.POINTER(C.c_uint8)), bgr.shape[1], bgr.shape[0], bgr.strides[0], 1)
        r = Result()
        rc = self.lib.lpr_recognize(self.ctx, C.byref(img), C.byref(r))
        if rc != 0:
            raise RuntimeError(f"lpr_recognize 오류 {rc}")
        return {
            "found": bool(r.found), "text": r.text.decode("utf-8", "replace"), "confidence": r.confidence,
            "is_ev": bool(r.is_ev), "plate": (r.plate.x, r.plate.y, r.plate.w, r.plate.h),
            "num_chars": r.num_chars, "num_candidates": r.num_candidates,
            "t_preprocess_ms": r.t_preprocess_us / 1000, "t_detect_ms": r.t_detect_us / 1000,
            "t_segment_ms": r.t_segment_us / 1000, "t_classify_ms": r.t_classify_us / 1000,
            "t_total_ms": r.t_total_us / 1000,
        }

    def last_chars(self) -> np.ndarray:
        p = C.POINTER(C.c_uint8)()
        n = self.lib.lpr_last_chars(self.ctx, C.byref(p))
        if n <= 0:
            return np.zeros((0, CHAR, CHAR), np.uint8)
        return np.ctypeslib.as_array(p, shape=(n * CHAR * CHAR,)).reshape(n, CHAR, CHAR).copy()

    def __del__(self):
        if getattr(self, "ctx", None):
            self.lib.lpr_destroy(self.ctx)
            self.ctx = None


class OnnxClassifier:
    def __init__(self, path: str | os.PathLike):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, chars: np.ndarray) -> np.ndarray:
        x = (chars.astype(np.float32) / 255.0)[..., None]
        return self.sess.run(None, {self.inp: x})[0]
