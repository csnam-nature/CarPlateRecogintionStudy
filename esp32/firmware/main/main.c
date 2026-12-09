/* 차량번호판 인식 ESP32 펌웨어
 *  - lpr-core (PC와 같은 C 코드) + 방식 A/B: TFLite Micro(ESP-NN), 방식 C: HOG+SVM(딥러닝 없음)
 *  - 입력: 보드 카메라 640x480 JPEG 또는 PC 앱이 HTTP로 보낸 JPEG
 *  - 결과·단계별 처리시간(JPEG 디코딩 포함)·메모리를 JSON으로 응답 (http_api.c)
 */
#include <string.h>
#include "app.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "jpeg_decoder.h"
#include "nvs_flash.h"
#include "sdkconfig.h"

static const char *TAG = "lpr";

extern const uint8_t lprnet_tflite_start[] asm("_binary_lprnet_int8_tflite_start");
extern const uint8_t charcnn_tflite_start[] asm("_binary_char_cnn_int8_tflite_start");
extern const uint8_t hog_bin_start[] asm("_binary_char_hog_svm_bin_start");
extern const uint8_t hog_bin_end[] asm("_binary_char_hog_svm_bin_end");

static SemaphoreHandle_t s_lock;
static uint8_t *s_rgb;          /* 640x480 RGB888 디코딩 버퍼 (PSRAM) */
static tflm_model *s_cnn, *s_lprnet;
static lpr_hog_model *s_hog;
static lpr_ctx *s_ctx;
static char s_ctx_method;

static void *psram_malloc(size_t n) { return heap_caps_malloc(n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT); }
static int64_t now_us(void) { return esp_timer_get_time(); }

const char *module_name(void)
{
#if CONFIG_IDF_TARGET_ESP32S3
    return "ESP32-S3";
#else
    return "ESP32-CAM";
#endif
}

char default_method(void)
{
#if CONFIG_LPR_METHOD_A
    return 'A';
#elif CONFIG_LPR_METHOD_C
    return 'C';
#else
    return 'B';
#endif
}

/* 방식이 바뀌면 lpr 컨텍스트를 다시 만든다 (컨텍스트 하나가 약 0.8MB라 하나만 유지) */
static lpr_ctx *ctx_for(char method)
{
    if (s_ctx && s_ctx_method == method) return s_ctx;
    if (s_ctx) lpr_destroy(s_ctx);
    s_ctx = NULL;
    lpr_config cfg;
    lpr_default_config(&cfg);
    cfg.max_width = LPR_IMG_W;
    cfg.max_height = LPR_IMG_H;
    cfg.now_us = now_us;
    if (method == 'B') {
        if (!s_lprnet) return NULL;
        cfg.method = LPR_METHOD_SEQUENCE;
        cfg.seq = tflm_seq;
        cfg.seq_user = s_lprnet;
    } else if (method == 'C') {
        if (!s_hog) return NULL;
        cfg.method = LPR_METHOD_SEGMENT;
        cfg.classify = lpr_hog_classify;
        cfg.classify_user = s_hog;
    } else {
        if (!s_cnn) return NULL;
        cfg.method = LPR_METHOD_SEGMENT;
        cfg.classify = tflm_classify;
        cfg.classify_user = s_cnn;
    }
    s_ctx = lpr_create(&cfg);
    s_ctx_method = s_ctx ? method : 0;
    return s_ctx;
}

int recognize_jpeg(const uint8_t *jpg, size_t len, char method, recog_out *out)
{
    if (!method) method = default_method();
    memset(out, 0, sizeof(*out));
    out->method = method;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    int rc = -1;
    int64_t t0 = esp_timer_get_time();
    esp_jpeg_image_cfg_t jc = {
        .indata = (uint8_t *)jpg,
        .indata_size = len,
        .outbuf = s_rgb,
        .outbuf_size = LPR_IMG_W * LPR_IMG_H * 3,
        .out_format = JPEG_IMAGE_FORMAT_RGB888,
        .out_scale = JPEG_IMAGE_SCALE_0,
    };
    esp_jpeg_image_output_t info;
    /* 640x480 보다 크면 1/2, 1/4, 1/8 로 줄여서 디코딩 */
    if (esp_jpeg_get_image_info(&jc, &info) != ESP_OK) goto done;
    while ((info.width > LPR_IMG_W || info.height > LPR_IMG_H) && jc.out_scale < JPEG_IMAGE_SCALE_1_8) {
        jc.out_scale++;
        info.width /= 2;
        info.height /= 2;
    }
    if (info.width > LPR_IMG_W || info.height > LPR_IMG_H) goto done;
    if (esp_jpeg_decode(&jc, &info) != ESP_OK) goto done;
    out->t_decode_us = esp_timer_get_time() - t0;
    out->width = info.width;
    out->height = info.height;

    lpr_ctx *ctx = ctx_for(method);
    if (!ctx) { rc = -3; goto done; }
    lpr_image img = { s_rgb, info.width, info.height, info.width * 3, LPR_FMT_RGB24 };
    rc = lpr_recognize(ctx, &img, &out->r);
done:
    xSemaphoreGive(s_lock);
    return rc;
}

void app_main(void)
{
    esp_err_t e = nvs_flash_init();
    if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        nvs_flash_init();
    }
    s_lock = xSemaphoreCreateMutex();
    lpr_set_allocator(psram_malloc, heap_caps_free);
    s_rgb = psram_malloc(LPR_IMG_W * LPR_IMG_H * 3);

    size_t arena = (size_t)CONFIG_LPR_TFLM_ARENA_KB * 1024;
    s_lprnet = tflm_create(lprnet_tflite_start, arena);
    s_cnn = tflm_create(charcnn_tflite_start, 64 * 1024);
    s_hog = lpr_hog_load_mem(hog_bin_start, hog_bin_end - hog_bin_start);
    ESP_LOGI(TAG, "lpr-core %s, 모델 A:%s B:%s C:%s", lpr_version(), s_cnn ? "OK" : "X", s_lprnet ? "OK" : "X",
             s_hog ? "OK" : "X");
    ctx_for(default_method());

    camera_init();
    wifi_start();
    http_start();
    ESP_LOGI(TAG, "%s 준비 완료: http://%s  (내부 RAM 여유 %u, PSRAM 여유 %u)", module_name(), wifi_ip(),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}
