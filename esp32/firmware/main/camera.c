/* 보드 카메라 (OV2640 등): 640x480 JPEG 프레임 */
#include "app.h"
#include "esp_log.h"
#include "sdkconfig.h"

static const char *TAG = "camera";

#if CONFIG_LPR_BOARD_NONE
bool camera_init(void) { return false; }
bool camera_ok(void) { return false; }
const uint8_t *camera_grab(size_t *len) { *len = 0; return NULL; }
void camera_release(void) {}
#else
#include "esp_camera.h"

static bool s_ok;
static camera_fb_t *s_fb;

bool camera_init(void)
{
    camera_config_t c = {
#if CONFIG_LPR_BOARD_AI_THINKER
        .pin_pwdn = 32, .pin_reset = -1, .pin_xclk = 0, .pin_sccb_sda = 26, .pin_sccb_scl = 27,
        .pin_d7 = 35, .pin_d6 = 34, .pin_d5 = 39, .pin_d4 = 36, .pin_d3 = 21, .pin_d2 = 19, .pin_d1 = 18, .pin_d0 = 5,
        .pin_vsync = 25, .pin_href = 23, .pin_pclk = 22,
#else /* ESP32-S3-EYE / Freenove ESP32-S3 WROOM CAM */
        .pin_pwdn = -1, .pin_reset = -1, .pin_xclk = 15, .pin_sccb_sda = 4, .pin_sccb_scl = 5,
        .pin_d7 = 16, .pin_d6 = 17, .pin_d5 = 18, .pin_d4 = 12, .pin_d3 = 10, .pin_d2 = 8, .pin_d1 = 9, .pin_d0 = 11,
        .pin_vsync = 6, .pin_href = 7, .pin_pclk = 13,
#endif
        .xclk_freq_hz = 20000000,
        .ledc_timer = LEDC_TIMER_0,
        .ledc_channel = LEDC_CHANNEL_0,
        .pixel_format = PIXFORMAT_JPEG,
        .frame_size = FRAMESIZE_VGA, /* 640x480 */
        .jpeg_quality = 10,
        .fb_count = 2,
        .fb_location = CAMERA_FB_IN_PSRAM,
        .grab_mode = CAMERA_GRAB_LATEST,
    };
    esp_err_t e = esp_camera_init(&c);
    if (e != ESP_OK) {
        ESP_LOGE(TAG, "카메라 초기화 실패 0x%x (JPEG 업로드 인식은 계속 가능)", e);
        return false;
    }
    s_ok = true;
    ESP_LOGI(TAG, "카메라 640x480 JPEG 준비");
    return true;
}

bool camera_ok(void) { return s_ok; }

const uint8_t *camera_grab(size_t *len)
{
    if (!s_ok) { *len = 0; return NULL; }
    s_fb = esp_camera_fb_get();
    if (!s_fb) { *len = 0; return NULL; }
    *len = s_fb->len;
    return s_fb->buf;
}

void camera_release(void)
{
    if (s_fb) esp_camera_fb_return(s_fb);
    s_fb = NULL;
}
#endif
