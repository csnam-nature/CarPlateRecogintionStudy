/* HTTP API (PC 앱 연동)
 *   GET  /info                 모듈 이름, lpr-core 버전, 기본 방식, 카메라 유무, 메모리
 *   POST /recognize?method=B   본문 = JPEG (640x480 이하 권장) → 인식 결과 JSON
 *   GET  /recognize_cam?method=B  보드 카메라로 1장 찍어 인식 → JSON (사진은 /last.jpg)
 *   GET  /last.jpg             마지막으로 인식한 카메라 사진
 *   GET  /capture              카메라 사진만 (인식 없음)
 */
#include <stdio.h>
#include <string.h>
#include "app.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_timer.h"

static const char *TAG = "http";
#define MAX_JPEG (400 * 1024)

static uint8_t *s_jpg;      /* 업로드 / 카메라 사진 보관 (PSRAM) */
static size_t s_jpg_len;
static bool s_jpg_is_cam;

static char method_arg(httpd_req_t *req)
{
    char q[32], v[4];
    if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK &&
        httpd_query_key_value(q, "method", v, sizeof(v)) == ESP_OK) {
        char m = v[0] & ~0x20; /* 대문자 */
        if (m == 'A' || m == 'B' || m == 'C') return m;
    }
    return default_method();
}

static void json_escape(char *dst, size_t n, const char *s)
{
    size_t j = 0;
    for (; *s && j + 2 < n; s++) {
        if (*s == '"' || *s == '\\') dst[j++] = '\\';
        dst[j++] = *s;
    }
    dst[j] = 0;
}

static esp_err_t send_result(httpd_req_t *req, int rc, const recog_out *o, int64_t t_recv_us)
{
    char text[96], buf[768];
    const lpr_result *r = &o->r;
    json_escape(text, sizeof(text), r->found ? r->text : "");
    int n = snprintf(buf, sizeof(buf),
        "{\"ok\":%s,\"error\":%d,\"module\":\"%s\",\"core\":\"%s\",\"method\":\"%c\","
        "\"found\":%s,\"text\":\"%s\",\"confidence\":%.3f,\"is_ev\":%s,"
        "\"plate\":[%d,%d,%d,%d],\"num_candidates\":%d,\"width\":%d,\"height\":%d,"
        "\"t_recv_ms\":%.2f,\"t_decode_ms\":%.2f,\"t_preprocess_ms\":%.2f,\"t_detect_ms\":%.2f,"
        "\"t_segment_ms\":%.2f,\"t_classify_ms\":%.2f,\"t_total_ms\":%.2f,"
        "\"free_internal\":%u,\"free_psram\":%u}",
        rc == 0 ? "true" : "false", rc, module_name(), lpr_version(), o->method,
        r->found ? "true" : "false", text, r->confidence, r->is_ev ? "true" : "false",
        r->plate.x, r->plate.y, r->plate.w, r->plate.h, r->num_candidates, o->width, o->height,
        t_recv_us / 1000.0, o->t_decode_us / 1000.0, r->t_preprocess_us / 1000.0, r->t_detect_us / 1000.0,
        r->t_segment_us / 1000.0, r->t_classify_us / 1000.0, r->t_total_us / 1000.0,
        (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    return httpd_resp_send(req, buf, n);
}

static esp_err_t h_info(httpd_req_t *req)
{
    char buf[256];
    int n = snprintf(buf, sizeof(buf),
        "{\"module\":\"%s\",\"core\":\"%s\",\"default_method\":\"%c\",\"camera\":%s,"
        "\"free_internal\":%u,\"free_psram\":%u}",
        module_name(), lpr_version(), default_method(), camera_ok() ? "true" : "false",
        (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_send(req, buf, n);
}

static esp_err_t h_recognize(httpd_req_t *req)
{
    if (req->content_len == 0 || req->content_len > MAX_JPEG) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "JPEG body (<= 400KB) required");
        return ESP_FAIL;
    }
    int64_t t0 = esp_timer_get_time();
    size_t got = 0;
    int timeouts = 0;
    while (got < req->content_len) {
        int r = httpd_req_recv(req, (char *)s_jpg + got, req->content_len - got);
        if (r == HTTPD_SOCK_ERR_TIMEOUT) {
            if (++timeouts >= 3) { /* 본문이 멈춘 업로드가 서버를 붙잡지 않도록 (약 30초 한도) */
                httpd_resp_send_err(req, HTTPD_408_REQ_TIMEOUT, "upload timeout");
                return ESP_FAIL;
            }
            continue;
        }
        if (r <= 0) return ESP_FAIL;
        timeouts = 0;
        got += r;
    }
    s_jpg_len = got;
    s_jpg_is_cam = false;
    int64_t t_recv = esp_timer_get_time() - t0;
    recog_out o;
    int rc = recognize_jpeg(s_jpg, got, method_arg(req), &o);
    ESP_LOGI(TAG, "업로드 %u B → %s (%.1f ms, 디코딩 %.1f ms)", (unsigned)got, o.r.found ? o.r.text : "-",
             o.r.t_total_us / 1000.0, o.t_decode_us / 1000.0);
    return send_result(req, rc, &o, t_recv);
}

static esp_err_t h_recognize_cam(httpd_req_t *req)
{
    size_t len;
    int64_t t0 = esp_timer_get_time();
    const uint8_t *p = camera_grab(&len);
    if (!p || len > MAX_JPEG) {
        camera_release();
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "camera not available");
        return ESP_FAIL;
    }
    memcpy(s_jpg, p, len);
    s_jpg_len = len;
    s_jpg_is_cam = true;
    camera_release();
    int64_t t_grab = esp_timer_get_time() - t0;
    recog_out o;
    int rc = recognize_jpeg(s_jpg, len, method_arg(req), &o);
    return send_result(req, rc, &o, t_grab);
}

static esp_err_t send_jpeg(httpd_req_t *req, const uint8_t *p, size_t len)
{
    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    return httpd_resp_send(req, (const char *)p, len);
}

static esp_err_t h_last(httpd_req_t *req)
{
    if (!s_jpg_len) return httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "no image yet");
    return send_jpeg(req, s_jpg, s_jpg_len);
}

static esp_err_t h_capture(httpd_req_t *req)
{
    size_t len;
    const uint8_t *p = camera_grab(&len);
    if (!p) {
        camera_release();
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "camera not available");
    }
    esp_err_t e = send_jpeg(req, p, len);
    camera_release();
    return e;
}

void http_start(void)
{
    s_jpg = heap_caps_malloc(MAX_JPEG, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.stack_size = 16384; /* lpr-core + TFLM 호출 */
    cfg.recv_wait_timeout = 10;
    cfg.send_wait_timeout = 10;
    httpd_handle_t h;
    if (httpd_start(&h, &cfg) != ESP_OK) {
        ESP_LOGE(TAG, "HTTP 서버 시작 실패");
        return;
    }
    const httpd_uri_t uris[] = {
        { .uri = "/info", .method = HTTP_GET, .handler = h_info },
        { .uri = "/recognize", .method = HTTP_POST, .handler = h_recognize },
        { .uri = "/recognize_cam", .method = HTTP_GET, .handler = h_recognize_cam },
        { .uri = "/last.jpg", .method = HTTP_GET, .handler = h_last },
        { .uri = "/capture", .method = HTTP_GET, .handler = h_capture },
    };
    for (size_t i = 0; i < sizeof(uris) / sizeof(uris[0]); i++) httpd_register_uri_handler(h, &uris[i]);
    (void)s_jpg_is_cam;
}
