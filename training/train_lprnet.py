"""LPRNet 계열 번호판 문자열 인식 모델 학습 (방식 B, CNN + CTC)

논문(LPRNet, Zherzdev & Gruzdev 2018) 구조를 바탕으로 직접 구현하고,
TFLite Micro / ESP-DL에서 지원하는 연산(Conv2D, BN, ReLU, MaxPool, Reshape, Softmax)만 쓰도록 조정했다.

입력  [N, 32, 128, 1]  0~1 (lpr-core 방식 B 입력과 같음: 글자=어두움)
출력  [N, 32, 51]      시간축 32칸 x (클래스 50 + CTC blank)

내보내기:
  models/lprnet.onnx           PC (ONNX Runtime), ESP32-S3 (ESP-PPQ -> ESP-DL)
  models/lprnet_int8.tflite    ESP32-CAM / ESP32-S3 (TensorFlow Lite Micro)

사용법: python train_lprnet.py --data ../dataset/seq.npz --epochs 30 [--width 1.0]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from classes import CLASSES

ROOT = Path(__file__).resolve().parents[1]
NC = len(CLASSES)
BLANK = NC
T = 32


def conv_bn(x, c, k, **kw):
    x = tf.keras.layers.Conv2D(c, k, padding=kw.pop("padding", "same"), use_bias=False, **kw)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    return tf.keras.layers.ReLU()(x)


def small_block(x, c):
    y = tf.keras.layers.Conv2D(c // 4, 1, activation="relu")(x)
    y = tf.keras.layers.Conv2D(c // 4, (3, 1), padding="same", activation="relu")(y)
    y = tf.keras.layers.Conv2D(c // 4, (1, 3), padding="same", activation="relu")(y)
    return conv_bn(y, c, 1)


def build(width: float = 1.0):
    w = lambda c: max(8, int(c * width))  # noqa: E731
    inp = tf.keras.Input((32, 128, 1), name="input")
    x = conv_bn(inp, w(32), 3)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)          # 16x64
    x = small_block(x, w(64))
    x = tf.keras.layers.MaxPool2D((2, 2))(x)          # 8x32
    x = small_block(x, w(128))
    x = small_block(x, w(128))
    x = tf.keras.layers.MaxPool2D((2, 1))(x)          # 4x32
    x = tf.keras.layers.Dropout(0.2)(x)
    x = conv_bn(x, w(128), (4, 1), padding="valid")  # 1x32
    x = conv_bn(x, w(128), (1, 9))                    # 가로 문맥
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Conv2D(NC + 1, 1)(x)          # 1x32x51
    logits = tf.keras.layers.Reshape((T, NC + 1), name="logits")(x)
    probs = tf.keras.layers.Softmax(name="probs")(logits)
    return tf.keras.Model(inp, logits), tf.keras.Model(inp, probs)


def augment(x):
    n = tf.shape(x)[0]
    x = x * tf.random.uniform((n, 1, 1, 1), 0.6, 1.2) + tf.random.uniform((n, 1, 1, 1), -0.15, 0.15)
    x = x + tf.random.normal(tf.shape(x), stddev=tf.random.uniform((), 0.0, 0.06))
    # 약간의 이동 (가장자리 채움)
    pad = tf.pad(x, [[0, 0], [2, 2], [4, 4], [0, 0]], mode="SYMMETRIC")
    x = tf.image.random_crop(pad, tf.shape(x))
    return tf.clip_by_value(x, 0.0, 1.0)


def greedy(probs: np.ndarray) -> list[list[int]]:
    out = []
    for seq in probs.argmax(-1):
        r, prev = [], -1
        for k in seq:
            if k != BLANK and k != prev:
                r.append(int(k))
            prev = k
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "dataset" / "seq.npz")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--width", type=float, default=1.0, help="채널 폭 배율 (ESP32-CAM용 경량판은 0.5)")
    ap.add_argument("--name", default="lprnet")
    ap.add_argument("--out", type=Path, default=ROOT / "models")
    a = ap.parse_args()

    d = np.load(a.data)
    x = d["x"].astype(np.float32)[..., None] / 255.0
    y = d["y"].astype(np.int32)
    l = d["l"].astype(np.int32)
    idx = np.random.default_rng(0).permutation(len(x))
    x, y, l = x[idx], y[idx], l[idx]
    nval = max(500, len(x) // 10)
    xv, yv, lv = x[:nval], y[:nval], l[:nval]
    xt, yt, lt = x[nval:], y[nval:], l[nval:]
    print("train", len(xt), "val", len(xv))

    train_model, infer_model = build(a.width)
    train_model.summary()
    sched = tf.keras.optimizers.schedules.CosineDecay(2e-3, a.epochs * (len(xt) // 128 + 1))
    opt = tf.keras.optimizers.Adam(sched)

    @tf.function
    def step(xb, yb, lb):
        with tf.GradientTape() as tape:
            logits = train_model(augment(xb), training=True)
            loss = tf.nn.ctc_loss(labels=tf.where(yb < 0, 0, yb), logits=logits, label_length=lb,
                                  logit_length=tf.fill([tf.shape(xb)[0]], T), logits_time_major=False,
                                  blank_index=BLANK)
            loss = tf.reduce_mean(loss)
        g = tape.gradient(loss, train_model.trainable_variables)
        opt.apply_gradients(zip(g, train_model.trainable_variables))
        return loss

    ds = tf.data.Dataset.from_tensor_slices((xt, yt, lt)).shuffle(20000).batch(128).prefetch(2)
    a.out.mkdir(parents=True, exist_ok=True)
    ckpt = a.out / f"{a.name}_best.weights.h5"
    best = -1.0
    for ep in range(a.epochs):
        losses = [float(step(xb, yb, lb)) for xb, yb, lb in ds]
        pv = infer_model.predict(xv, batch_size=256, verbose=0)
        pred = greedy(pv)
        acc = np.mean([p == list(yy[:ll]) for p, yy, ll in zip(pred, yv, lv)])
        print(f"epoch {ep + 1}/{a.epochs} loss {np.mean(losses):.3f} val exact {acc:.4f}", flush=True)
        if acc >= best:
            best = acc
            infer_model.save_weights(str(ckpt))
    infer_model.load_weights(str(ckpt))
    print(f"best val exact {best:.4f}")

    a.out.mkdir(parents=True, exist_ok=True)
    import tf2onnx
    spec = (tf.TensorSpec((None, 32, 128, 1), tf.float32, name="input"),)
    tf2onnx.convert.from_keras(infer_model, input_signature=spec, opset=13, output_path=str(a.out / f"{a.name}.onnx"))
    conv = tf.lite.TFLiteConverter.from_keras_model(infer_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([xt[i:i + 1]] for i in range(min(len(xt), 1000)))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()
    (a.out / f"{a.name}_int8.tflite").write_bytes(tfl)
    print("saved", a.out / f"{a.name}.onnx", f"tflite {len(tfl)} bytes, params {infer_model.count_params()}")


if __name__ == "__main__":
    main()
