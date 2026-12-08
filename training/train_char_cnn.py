"""글자 분류 CNN 학습 및 내보내기 (방식 A)

입력 32x32x1 (0~1, 글자=1), 출력 클래스 확률(core/classes.txt 순서)
내보내기:
  models/char_cnn.onnx          PC (ONNX Runtime), ESP32-S3 (ESP-PPQ -> ESP-DL)
  models/char_cnn_int8.tflite   ESP32-CAM / ESP32-S3 (TensorFlow Lite Micro)

사용법: python train_char_cnn.py --data ../dataset/chars.npz --epochs 15
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from classes import CLASSES

ROOT = Path(__file__).resolve().parents[1]


def build_model(num_classes: int) -> tf.keras.Model:
    # TFLite Micro / ESP-DL 모두 지원하는 연산만 사용 (Conv2D, MaxPool, Dense, ReLU, Softmax)
    inp = tf.keras.Input((32, 32, 1), name="input")
    x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return tf.keras.Model(inp, out)


def augment(x):
    x = tf.image.random_brightness(x, 0.1)
    x = tf.clip_by_value(x + tf.random.normal(tf.shape(x), stddev=0.04), 0.0, 1.0)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "dataset" / "chars.npz")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", type=Path, default=ROOT / "models")
    a = ap.parse_args()

    d = np.load(a.data)
    x = d["x"].astype(np.float32)[..., None] / 255.0
    y = d["y"].astype(np.int64)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(x))
    x, y = x[idx], y[idx]
    nval = max(500, len(x) // 10)
    xv, yv, xt, yt = x[:nval], y[:nval], x[nval:], y[nval:]
    print("train", len(xt), "val", len(xv), "classes", len(CLASSES))

    model = build_model(len(CLASSES))
    model.summary()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    ds = (tf.data.Dataset.from_tensor_slices((xt, yt)).shuffle(20000).batch(128)
          .map(lambda a_, b_: (augment(a_), b_)).prefetch(2))
    model.fit(ds, validation_data=(xv, yv), epochs=a.epochs, verbose=2,
              callbacks=[tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5)])
    loss, acc = model.evaluate(xv, yv, verbose=0)
    print(f"val acc {acc:.4f}")

    a.out.mkdir(parents=True, exist_ok=True)
    # ONNX
    import tf2onnx
    spec = (tf.TensorSpec((None, 32, 32, 1), tf.float32, name="input"),)
    tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=str(a.out / "char_cnn.onnx"))
    # TFLite int8 (TFLite Micro용)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]

    def rep():
        for i in range(0, min(len(xt), 2000), 1):
            yield [xt[i:i + 1]]

    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()
    (a.out / "char_cnn_int8.tflite").write_bytes(tfl)
    (a.out / "char_cnn_classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    print("saved models to", a.out, f"(tflite {len(tfl)} bytes)")


if __name__ == "__main__":
    main()
