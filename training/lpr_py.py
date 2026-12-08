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
SEQ_FN = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(C.c_uint8), C.POINTER(C.c_float), C.c_int, C.c_int)
SEQ_W, SEQ_H = 128, 32
METHOD_SEGMENT, METHOD_SEQUENCE = 0, 1


class Config(C.Structure):
    _fields_ = [("max_width", C.c_int), ("max_height", C.c_int), ("max_candidates", C.c_int),
                ("min_confidence", C.c_float), ("classify", CLASSIFY_FN), ("classify_user", C.c_void_p),
                ("now_us", NOW_FN), ("method", C.c_int), ("seq", SEQ_FN), ("seq_user", C.c_void_p)]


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
    """방식 A: classifier(chars: uint8[n,32,32]) -> probs[n, num_classes]
    방식 B: seq(plate: uint8[32,128]) -> probs[T, num_classes+1] (마지막 열 = blank)"""

    def __init__(self, classifier=None, seq=None):
        self.lib = C.CDLL(str(_lib_path()))
        L = self.lib
        L.lpr_default_config.argtypes = [C.POINTER(Config)]
        L.lpr_create.argtypes = [C.POINTER(Config)]
        L.lpr_create.restype = C.c_void_p
        L.lpr_destroy.argtypes = [C.c_void_p]
        L.lpr_recognize.argtypes = [C.c_void_p, C.POINTER(Image), C.POINTER(Result)]
        L.lpr_last_chars.argtypes = [C.c_void_p, C.POINTER(C.POINTER(C.c_uint8))]
        L.lpr_last_plate.argtypes = [C.c_void_p, C.POINTER(C.POINTER(C.c_uint8))]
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

        def _seq(user, plate, probs, max_t, nc1):
            try:
                img = np.ctypeslib.as_array(plate, shape=(SEQ_H * SEQ_W,)).reshape(SEQ_H, SEQ_W).copy()
                p = np.asarray(self.seq(img), dtype=np.float32)
                T = min(p.shape[0], max_t)
                p = np.ascontiguousarray(p[:T, :nc1])
                C.memmove(probs, p.ctypes.data, p.nbytes)
                return T
            except Exception as e:  # noqa: BLE001
                print("seq error:", e, file=sys.stderr)
                return -1

        def _now():
            return int(time.perf_counter_ns() // 1000)

        self.seq = seq
        self._cls = CLASSIFY_FN(_cls)
        self._seq = SEQ_FN(_seq)
        self._now = NOW_FN(_now)
        cfg = Config()
        L.lpr_default_config(C.byref(cfg))
        cfg.classify = self._cls
        cfg.now_us = self._now
        if seq is not None:
            cfg.method = METHOD_SEQUENCE
            cfg.seq = self._seq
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

    def last_plate(self):
        p = C.POINTER(C.c_uint8)()
        if not self.lib.lpr_last_plate(self.ctx, C.byref(p)):
            return None
        return np.ctypeslib.as_array(p, shape=(SEQ_H * SEQ_W,)).reshape(SEQ_H, SEQ_W).copy()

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


class HogClassifier:
    """방식 C: HOG + 선형 SVM (lpr-core C 구현 그대로 호출)"""

    def __init__(self, path):
        self.lib = C.CDLL(str(_lib_path()))
        self.lib.lpr_hog_load_file.restype = C.c_void_p
        self.lib.lpr_hog_load_file.argtypes = [C.c_char_p]
        self.lib.lpr_hog_classify.argtypes = [C.c_void_p, C.POINTER(C.c_uint8), C.c_int, C.POINTER(C.c_float), C.c_int]
        self.lib.lpr_hog_num_classes.argtypes = [C.c_void_p]
        self.lib.lpr_hog_free.argtypes = [C.c_void_p]
        self.m = self.lib.lpr_hog_load_file(str(path).encode())
        if not self.m:
            raise RuntimeError(f"HOG 모델을 읽을 수 없습니다: {path}")
        self.nc = self.lib.lpr_hog_num_classes(self.m)

    def __call__(self, chars: np.ndarray) -> np.ndarray:
        chars = np.ascontiguousarray(chars, np.uint8)
        out = np.zeros((len(chars), self.nc), np.float32)
        rc = self.lib.lpr_hog_classify(self.m, chars.ctypes.data_as(C.POINTER(C.c_uint8)), len(chars),
                                       out.ctypes.data_as(C.POINTER(C.c_float)), self.nc)
        if rc != 0:
            raise RuntimeError("lpr_hog_classify 실패")
        return out

    def __del__(self):
        if getattr(self, "m", None):
            self.lib.lpr_hog_free(self.m)
            self.m = None


class OnnxSeq:
    """LPRNet ONNX: 입력 [1,32,128,1] (0~1), 출력 [1,T,C+1] 확률"""

    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, plate: np.ndarray) -> np.ndarray:
        x = (plate.astype(np.float32) / 255.0)[None, ..., None]
        return self.sess.run(None, {self.inp: x})[0][0]
