set(MODEL_DIR ${CMAKE_CURRENT_LIST_DIR}/../../../models)
idf_component_register(
    SRCS main.c wifi.c camera.c http_api.c tflm_runner.cc
    INCLUDE_DIRS .
    REQUIRES lpr_core esp_http_server esp_wifi nvs_flash esp_timer esp_psram esp_netif
    PRIV_REQUIRES esp32-camera esp-tflite-micro esp_jpeg
    EMBED_FILES ${MODEL_DIR}/lprnet_int8.tflite ${MODEL_DIR}/char_cnn_int8.tflite ${MODEL_DIR}/char_hog_svm.bin)
