# ESP32-CAM 모듈 (3단계에서 구현)

- 대상: ESP32-CAM (ESP32-D0WD, OV2640, PSRAM 4MB)
- 프레임워크: ESP-IDF v5.3 이상, TensorFlow Lite Micro + ESP-NN (Apache 2.0)
- 인식: `core/` 의 lpr-core를 그대로 빌드 + `models/char_cnn_int8.tflite` 글자 분류
- 입력: 보드 카메라 640x480 / 앱에서 Wi-Fi(HTTP POST)로 보낸 JPEG (디코딩 시간 별도 측정)
- 출력: 결과 JSON(번호, 전기차 여부, 신뢰도, 단계별 처리시간, 남은 메모리)을 Wi-Fi로 앱에 전송
