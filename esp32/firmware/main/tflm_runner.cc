// TensorFlow Lite Micro + ESP-NN 실행기 (int8 모델)
//  방식 A: char_cnn_int8.tflite  입력 [1,32,32,1]  출력 [1,50]
//  방식 B: lprnet_int8.tflite    입력 [1,32,128,1] 출력 [1,T,51]
#include <math.h>
#include <string.h>

#include "app.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_memory_utils.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

static const char *TAG = "tflm";

struct tflm_model {
    const tflite::Model *model;
    tflite::MicroInterpreter *interp;
    uint8_t *arena;
    size_t arena_bytes;
    TfLiteTensor *in, *out;
};

static tflite::MicroMutableOpResolver<12> *resolver()
{
    static tflite::MicroMutableOpResolver<12> r;
    static bool init;
    if (!init) {
        r.AddConv2D();
        r.AddMaxPool2D();
        r.AddFullyConnected();
        r.AddReshape();
        r.AddSoftmax();
        r.AddShape();
        r.AddStridedSlice();
        r.AddPack();
        r.AddQuantize();
        r.AddDequantize();
        r.AddMean();
        r.AddAdd();
        init = true;
    }
    return &r;
}

extern "C" tflm_model *tflm_create(const uint8_t *data, size_t arena_bytes)
{
    tflm_model *m = new tflm_model();
    m->model = tflite::GetModel(data);
    if (m->model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "모델 스키마 버전 불일치");
        delete m;
        return nullptr;
    }
    // 내부 RAM이 빠르므로 먼저 시도하고, 모자라면 PSRAM
    m->arena = (uint8_t *)heap_caps_malloc(arena_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!m->arena) m->arena = (uint8_t *)heap_caps_malloc(arena_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!m->arena) {
        ESP_LOGE(TAG, "arena %u 바이트 할당 실패", (unsigned)arena_bytes);
        delete m;
        return nullptr;
    }
    m->arena_bytes = arena_bytes;
    m->interp = new tflite::MicroInterpreter(m->model, *resolver(), m->arena, arena_bytes);
    if (m->interp->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors 실패 (LPR_TFLM_ARENA_KB 를 늘리세요, LPRNet은 약 180KB 필요)");
        return nullptr;
    }
    m->in = m->interp->input(0);
    m->out = m->interp->output(0);
    ESP_LOGI(TAG, "모델 준비: 입력 %dx%d, arena 사용 %u/%u 바이트 (%s)", m->in->dims->data[1], m->in->dims->data[2],
             (unsigned)m->interp->arena_used_bytes(), (unsigned)arena_bytes,
             esp_ptr_internal(m->arena) ? "내부 RAM" : "PSRAM");
    return m;
}

extern "C" size_t tflm_arena_used(const tflm_model *m) { return m ? m->interp->arena_used_bytes() : 0; }

// 0~255 흑백 → int8 입력 (scale=1/255, zero_point=-128 이면 p-128 과 같음)
static void fill_input(TfLiteTensor *in, const uint8_t *px, int n)
{
    const float s = in->params.scale;
    const int zp = in->params.zero_point;
    int8_t *d = in->data.int8;
    if (fabsf(s - 1.0f / 255.0f) < 1e-6f && zp == -128) {
        for (int i = 0; i < n; i++) d[i] = (int8_t)((int)px[i] - 128);
        return;
    }
    for (int i = 0; i < n; i++) {
        int q = (int)lroundf(px[i] / 255.0f / s) + zp;
        d[i] = (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
    }
}

static inline float deq(const TfLiteTensor *t, int8_t q) { return (q - t->params.zero_point) * t->params.scale; }

extern "C" int tflm_classify(void *user, const uint8_t *chars, int n, float *probs, int num_classes)
{
    tflm_model *m = (tflm_model *)user;
    const int px = LPR_CHAR_SIZE * LPR_CHAR_SIZE;
    if (!m || m->out->dims->data[m->out->dims->size - 1] != num_classes) return -1;
    for (int i = 0; i < n; i++) {
        fill_input(m->in, chars + (size_t)i * px, px);
        if (m->interp->Invoke() != kTfLiteOk) return -1;
        for (int k = 0; k < num_classes; k++) probs[i * num_classes + k] = deq(m->out, m->out->data.int8[k]);
    }
    return 0;
}

extern "C" int tflm_seq(void *user, const uint8_t *plate, float *probs, int max_t, int nc1)
{
    tflm_model *m = (tflm_model *)user;
    if (!m) return -1;
    fill_input(m->in, plate, LPR_SEQ_W * LPR_SEQ_H);
    if (m->interp->Invoke() != kTfLiteOk) return -1;
    int t = m->out->dims->data[1], c = m->out->dims->data[2];
    if (t > max_t) t = max_t;
    for (int i = 0; i < t; i++)
        for (int k = 0; k < nc1; k++) probs[i * nc1 + k] = k < c ? deq(m->out, m->out->data.int8[i * c + k]) : 0.0f;
    return t;
}
