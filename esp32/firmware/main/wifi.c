/* Wi-Fi: 설정된 공유기(STA)에 접속, 실패하거나 SSID가 비어 있으면 AP(LPR-ESP32) 모드 */
#include <stdbool.h>
#include <string.h>
#include "app.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "sdkconfig.h"

static const char *TAG = "wifi";
static EventGroupHandle_t s_ev;
static char s_ip[20] = "192.168.4.1";
static int s_retry;
static bool s_online_once; /* 한 번이라도 접속했으면 이후 끊김은 계속 재접속 */
#define GOT_IP BIT0
#define FAILED BIT1

static void on_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        if (s_online_once) {
            /* 운용 중 끊김: 공유기가 돌아올 때까지 계속 재시도 (드라이버가 시도마다 수 초 대기) */
            ESP_LOGW(TAG, "공유기 연결 끊김 → 재접속 시도");
            esp_wifi_connect();
        } else if (s_retry++ < 5) {
            esp_wifi_connect();
        } else {
            xEventGroupSetBits(s_ev, FAILED);
        }
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = (ip_event_got_ip_t *)data;
        snprintf(s_ip, sizeof(s_ip), IPSTR, IP2STR(&e->ip_info.ip));
        s_retry = 0;
        s_online_once = true;
        xEventGroupSetBits(s_ev, GOT_IP);
    }
}

static void start_ap(void)
{
    wifi_config_t ap = {0};
    strcpy((char *)ap.ap.ssid, "LPR-ESP32");
    ap.ap.ssid_len = strlen("LPR-ESP32");
    strncpy((char *)ap.ap.password, CONFIG_LPR_AP_PASSWORD, sizeof(ap.ap.password) - 1);
    ap.ap.max_connection = 2;
    ap.ap.channel = 6;
    ap.ap.authmode = strlen(CONFIG_LPR_AP_PASSWORD) >= 8 ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    esp_wifi_stop();
    esp_netif_create_default_wifi_ap();
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    ESP_ERROR_CHECK(esp_wifi_start());
    strcpy(s_ip, "192.168.4.1");
    ESP_LOGI(TAG, "AP 모드: SSID LPR-ESP32, 주소 http://%s", s_ip);
}

void wifi_start(void)
{
    s_ev = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE)); /* 응답 지연 줄이기 */

    if (strlen(CONFIG_LPR_WIFI_SSID) == 0) {
        start_ap();
        return;
    }
    esp_netif_create_default_wifi_sta();
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_event, NULL));
    wifi_config_t sta = {0};
    strncpy((char *)sta.sta.ssid, CONFIG_LPR_WIFI_SSID, sizeof(sta.sta.ssid) - 1);
    strncpy((char *)sta.sta.password, CONFIG_LPR_WIFI_PASSWORD, sizeof(sta.sta.password) - 1);
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta));
    ESP_ERROR_CHECK(esp_wifi_start());
    EventBits_t b = xEventGroupWaitBits(s_ev, GOT_IP | FAILED, pdFALSE, pdFALSE, pdMS_TO_TICKS(20000));
    if (b & GOT_IP) {
        ESP_LOGI(TAG, "공유기 접속: 주소 http://%s", s_ip);
    } else {
        ESP_LOGW(TAG, "공유기 접속 실패 → AP 모드로 전환");
        esp_event_handler_unregister(WIFI_EVENT, ESP_EVENT_ANY_ID, on_event);
        start_ap();
    }
}

const char *wifi_ip(void) { return s_ip; }
