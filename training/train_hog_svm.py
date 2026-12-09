"""방식 C (딥러닝 없음): HOG 특징 + 선형 SVM 글자 분류기 학습

특징은 lpr-core의 C 함수(lpr_hog_features)로 계산해 학습/추론이 완전히 같다.
학습은 scikit-learn LinearSVC (BSD) 로 수십 초. 결과 models/char_hog_svm.bin (약 78KB)

사용법: python train_hog_svm.py --data ../dataset/chars.npz
"""
from __future__ import annotations

import argparse
import ctypes as C
import struct
import time
from pathlib import Path

import numpy as np

from classes import CLASSES
from lpr_py import _lib_path

ROOT = Path(__file__).resolve().parents[1]


def load_lib():
    lib = C.CDLL(str(_lib_path()))
    lib.lpr_hog_feature_dim.restype = C.c_int
    lib.lpr_hog_features.argtypes = [C.POINTER(C.c_uint8), C.POINTER(C.c_float)]
    return lib


def features(lib, x: np.ndarray) -> np.ndarray:
    dim = lib.lpr_hog_feature_dim()
    out = np.zeros((len(x), dim), np.float32)
    x = np.ascontiguousarray(x, np.uint8)
    for i in range(len(x)):
        lib.lpr_hog_features(x[i].ctypes.data_as(C.POINTER(C.c_uint8)),
                             out[i].ctypes.data_as(C.POINTER(C.c_float)))
    return out


def save(path: Path, w: np.ndarray, b: np.ndarray, scale: float):
    nc, dim = w.shape
    with open(path, "wb") as fp:
        fp.write(b"HOG1" + struct.pack("<iif", dim, nc, scale))
        fp.write(w.astype("<f4").tobytes())
        fp.write(b.astype("<f4").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "char_hog_svm.bin")
    ap.add_argument("--C", type=float, default=0.5)
    ap.add_argument("--scale", type=float, default=4.0, help="softmax 온도 (SVM 점수 * scale)")
    a = ap.parse_args()
    from sklearn.svm import LinearSVC

    d = np.load(a.data)
    x, y = d["x"], d["y"].astype(np.int64)
    lib = load_lib()
    t = time.time()
    f = features(lib, x)
    print(f"features {f.shape} {time.time() - t:.1f}s")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(f))
    nv = len(f) // 10
    va, tr = idx[:nv], idx[nv:]
    t = time.time()
    clf = LinearSVC(C=a.C, dual=False, max_iter=3000).fit(f[tr], y[tr])
    print(f"train {time.time() - t:.1f}s  val acc {clf.score(f[va], y[va]):.4f}")
    w = np.zeros((len(CLASSES), f.shape[1]), np.float32)
    b = np.full(len(CLASSES), -10.0, np.float32)  # 학습 데이터에 없는 클래스는 거의 안 나오게
    for k, c in enumerate(clf.classes_):
        w[c] = clf.coef_[k]
        b[c] = clf.intercept_[k]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, w, b, a.scale)
    print("saved", a.out, a.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
