# ESP32-S3 모듈 (3단계에서 구현)

- 대상: ESP32-S3-CAM (PSRAM 8MB)
- 프레임워크: ESP-IDF v5.3 이상, ESP-DL (MIT) 기본 + 비교용 TensorFlow Lite Micro
- 인식: `core/` 의 lpr-core를 그대로 빌드 + 글자 분류 모델
  - ESP-DL: `models/char_cnn.onnx` 를 ESP-PPQ로 int8 양자화한 .espdl
  - TFLite Micro: `models/char_cnn_int8.tflite`
- 입력/출력: ESP32-CAM 모듈과 동일 (카메라 + Wi-Fi JPEG, 결과 JSON)
