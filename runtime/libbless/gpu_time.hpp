// [내부 시험 · 내부 시험] libbless 선택 기능(기본 꺼짐) — 실제 GPU 시간 청구 · 실제 GPU 상태 기준 WC · 용량 시간 청구 · 적립 상한
//
//   env (기본값 = 정본과 같은 동작)
//     BLESS_CHARGE     wall(기본) | gpu | gpu_event
//                      gpu       : 커널이 GPU 에서 실제로 돈 시간만 뺀다 — CUPTI 활동 기록(커널마다 GPU 시작 · 끝)으로 잰다
//                      gpu_event : (1-3 에서 버린 방법, 비교용) 스트림별 바쁜 구간을 CUDA 이벤트로 잰다
//     BLESS_CUPTI_LIB  gpu 모드에서 dlopen 할 libcupti 경로(기본 libcupti.so.12)
//     BLESS_CUPTI_HES  1 이면 커널 타임스탬프를 하드웨어 이벤트(HES, Blackwell 전용)로 받는다(cuptiActivityEnableHWTrace)
//     BLESS_WC_SIGNAL  feedlog(기본) | event — event: 같은 GPU 다른 작업의 "끝나지 않은 일" 여부(공유 칸)로 WC 판정
//     BLESS_WC_DIR     공유 칸 폴더(event 신호용). 칸 = <폴더>/<BLESS_TENANT>.slot
//     BLESS_GT_TICK_US 상태 갱신 · 완료 조회 주기(기본 10000 = feeder 충전 주기 TICK_S, controller/feeder/feeder.py:21)
//     BLESS_GT_TRACE   (시험용) 발사마다 "seq ride cpu_us" 를 적을 파일
//
//   GPU 시간 재는 법 (스트림별 바쁜 구간)
//     · 발사 때 그 스트림에 열린 구간이 없으면 발사 앞에 시작 이벤트를 기록하고 구간을 연다
//     · 열린 구간이 있고 스트림이 비어 있으면(cuStreamQuery 완료) 그 구간을 닫고(끝 = 마지막 끝 이벤트) 새로 연다
//     · 발사 뒤에는 그 스트림의 "마지막 끝" 이벤트를 다시 기록한다(같은 이벤트를 덮어 기록 — 발사마다 새 이벤트를 만들지 않음)
//     · 계약분(크레딧 통과)과 초과 사용(WC 통과)이 한 구간에 섞이지 않게, 모드가 바뀌는 발사에서 구간을 끊는다
//     · 복사(memcpy)는 앞 구간을 끊고 따로 잰다(청구하지 않음)
//     · 닫힌 구간은 끝 이벤트가 완료되면 시작→끝 시간을 청구한다. 여러 스트림이 겹친 시간은 기준 이벤트 대비 위치로 한 번만 센다
//     · 닫는 때: 다음 발사 때 스트림이 비어 있을 때 · 동기화 함수가 돌아왔을 때 · 주기 조회에서 마지막 끝 이벤트가 완료됐을 때
//   이벤트 함수(cuEventRecord · cuEventQuery · cuEventElapsedTime · cuStreamQuery)는 libbless 가 후킹하지 않는 드라이버 함수다.
//   이벤트 풀 크기는 필요할 때 만들어 재사용한다(구현 크기, 동작 영향 없음).
#pragma once
#include <cupti.h>
#include <cupti_driver_cbid.h>
#include <cupti_runtime_cbid.h>
#include <deque>
#include <mutex>
#include <vector>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>

static thread_local bool tl_gt_ride = false;   // 이번 발사가 WC 통과인가(time_credit_gate 가 세움)

namespace gt {
  enum { SRC_WALL = 0, SRC_EVENT = 1, SRC_CUPTI = 2 };
  static int src = SRC_WALL;
  static bool charge_gpu = false;      // BLESS_CHARGE=gpu | gpu_event
  static bool sig_event  = false;      // BLESS_WC_SIGNAL=event
  static bool stats_on   = false;      // BLESS_CHARGE 또는 BLESS_WC_SIGNAL 를 명시했으면 변형 통계를 낸다
  static int64_t tick_us = 10000;
  static std::string wc_dir;

  // 누적 통계(µs) — 구간 값은 두 시점 차분(T-9)
  static std::atomic<int64_t> charged_us{0};    // 계약분 GPU 시간(크레딧 차감분)
  static std::atomic<int64_t> extra_us{0};      // 초과 사용(WC 통과분) GPU 시간
  static std::atomic<int64_t> gpu_us{0};        // 실제 GPU 시간 합(= charged + extra, 미무장 구간 제외)
  static std::atomic<int64_t> wall_cmp_us{0};   // 비교용 정본 방식(첫 발사→동기화 벽시계) — 차감하지 않음
  static std::atomic<int64_t> copy_us{0};       // 복사 시간(청구 안 함)
  static std::atomic<int64_t> overlap_us{0};    // 여러 스트림 겹침으로 빼낸 시간
  static std::atomic<int64_t> gate_wait_us{0};  // 게이트에서 기다린 시간
  static std::atomic<int64_t> gate_blocks{0};
  static std::atomic<int64_t> wc_rides{0};      // WC 로 통과한 발사 수
  static std::atomic<int64_t> intervals{0};     // 청구한 구간 수
  static std::atomic<int64_t> events_made{0};   // 만든 이벤트 수
  static std::atomic<int64_t> errors{0};
  static std::atomic<int> streams_seen{0};
  static int cupti_fallback = 0;                 // CUPTI 를 못 켜 벽시계로 되돌렸으면 1
  static int hes_rc = -2;                        // BLESS_CUPTI_HES 결과(-2 = 요청 안 함, 0 = 켜짐, 그 밖 = CUPTI rc)
  // CUPTI 경로
  static std::atomic<int64_t> cupti_kernels{0}, cupti_buffers{0}, cupti_dropped{0}, ext_hit{0}, ext_miss{0};
  // WC 인데 커널 기록에 외부 상관 ID 가 하나도 붙지 않으면(내부 시험 P1 K4: 앱 CUDA 런타임 12.8 ↔ CUPTI 12.9 에서 ext_hit=0)
  //   초과 사용을 가를 수 없다 → 경고 · 통계(ext_broken=1)를 남기고 WC 통과를 끈다(K3 와 같은 동작 — 계약 몫 보호 쪽)
  //   판정(새 상수 없음): 첫 외부 ID 를 건 시각(first_push_ns, CUPTI 시계) 뒤에 시작한 커널이 끝난 지 갱신 주기 × 3(끊긴 칸과 같은 규칙,
  //   그 사이 주기 flush 가 두 번 돈다)이 지났는데 짝이 하나도 안 맞았으면 실패로 본다
  static std::atomic<int> ext_broken{0};
  static std::atomic<uint64_t> first_push_ns{0};
  static uint64_t first_after_end_ns = 0;            // 첫 외부 ID 뒤에 시작한 첫 커널의 끝(ns)
  // 짝 맞추기는 도착 순서와 무관하게 한다(내부 시험 P1 K4: PyTorch 에서는 커널 기록이 외부 상관 기록보다 먼저 와 ext_hit=0 이었다)
  //   커널이 먼저 오면 계약분으로 청구해 두고 칸에 남긴다 → 외부 기록이 WC(초과)로 오면 그만큼 계약분에서 초과 사용으로 옮긴다(크레딧 환급)
  static std::atomic<int64_t> ext_records{0}, ext_late{0}, ext_moved_us{0};
  static std::mutex buf_mu;                           // buf_done 은 CUPTI 스레드 · flush 스레드에서 겹쳐 불릴 수 있다
  static std::atomic<int64_t> lag_sum_us{0}, lag_n{0}, lag_max_us{0};   // 커널 끝 → 청구까지 걸린 시간
  static uint64_t covered_ns = 0;                                       // 여러 스트림 겹침: 이미 센 끝(ns)
  struct ExtSlot { uint32_t cid; uint8_t mode; uint8_t has_ext; uint8_t has_k; int64_t us_k; };
  static ExtSlot ext_ring[1 << 20];                                     // correlationId → 모드(계약 0 / WC 1)

  struct Slot {                                  // 공유 칸(작업마다 하나, 64 B)
    std::atomic<int64_t> updated_us;             // 마지막 갱신(steady_clock = CLOCK_MONOTONIC, 같은 커널이라 프로세스 사이 비교 가능)
    std::atomic<int32_t> busy;                   // 1 = GPU 에 끝나지 않은 일이 있다
    int32_t pid;
    std::atomic<int64_t> gpu_us;                 // 누적 GPU 시간
    std::atomic<int64_t> seq;                    // 갱신 횟수
    char name[24];
  };
  static_assert(sizeof(Slot) <= 64, "slot");

  struct Interval { CUevent s, e; int mode; CUstream st; };
  struct StreamState { CUevent start = nullptr, last = nullptr; int mode = 0; bool open = false; };

  static std::mutex mu;                          // 구간 · 이벤트 상태
  static std::unordered_map<CUstream, StreamState> streams;
  static std::deque<Interval> pending;           // 닫혔고 완료를 기다리는 구간
  static std::deque<Interval> copies;            // 복사 구간
  static std::vector<CUevent> pool;
  static CUcontext ctx = nullptr;
  static CUevent ref = nullptr;                  // 겹침 계산 기준
  static double covered_ms = -1e30;              // 기준 대비 이미 센 끝 위치
  static std::thread bg;
  static std::atomic<bool> bg_started{false};
  static FILE* trace = nullptr;
  static std::atomic<int64_t> trace_seq{0};

  static Slot* me = nullptr;
  struct Peer { std::string name; int fd; Slot* p; };
  static std::mutex peers_mu;
  static std::vector<Peer> peers;
  static std::mutex age_mu;
  static std::vector<int64_t> ages;              // 판정 때 읽은 상대 칸 나이(µs) — time_stats 때 중앙값 · 최대를 내고 비운다

  static void warn(const char* what, int rc) {
    if (errors.fetch_add(1) < 5) fprintf(stderr, "[libbless][gt][경고] %s rc=%d\n", what, rc);
  }

  // ── CUPTI (BLESS_CHARGE=gpu) ─────────────────────────────────────────────
  typedef CUptiResult (*f_reg_t)(CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc);
  typedef CUptiResult (*f_kind_t)(CUpti_ActivityKind);
  typedef CUptiResult (*f_flush_t)(uint32_t);
  typedef CUptiResult (*f_next_t)(uint8_t*, size_t, CUpti_Activity**);
  typedef CUptiResult (*f_push_t)(CUpti_ExternalCorrelationKind, uint64_t);
  typedef CUptiResult (*f_pop_t)(CUpti_ExternalCorrelationKind, uint64_t*);
  typedef CUptiResult (*f_ts_t)(uint64_t*);
  typedef CUptiResult (*f_drop_t)(CUcontext, uint32_t, size_t*);
  static f_flush_t c_flush = nullptr; static f_next_t c_next = nullptr; static f_push_t c_push = nullptr;
  static f_pop_t c_pop = nullptr; static f_ts_t c_ts = nullptr; static f_drop_t c_drop = nullptr;
  static thread_local int tl_ext = -1;           // 이 스레드에 지금 걸어 둔 외부 상관 ID(모드+1)
  static const size_t CUPTI_BUF = 64 * 1024;     // 구현 크기(동작 영향 없음 — 주기 flush 가 덜 찬 버퍼도 돌려준다)

  // [내부 시험] 용량 시간 청구(BLESS_CHARGE=gpu_cap): 청구 = 실제 GPU 시간 × 이 프로세스의 SM 비율(CUDA_MPS_ACTIVE_THREAD_PERCENTAGE/100).
  //   공간 상한(SM pct)과 시간 몫이 곱으로 걸려 작은 몫이 최소선 아래로 가던 것(내부 시험 P2 · P4)을 푼다. pct 100 이면 실제 GPU 시간과 같다.
  //   gpu_us 는 실제 GPU 시간 그대로, charged · extra(계약분 · 초과 사용)는 용량 시간. 구분 방식은 2445a2a 그대로.
  //   기본(env 없음): cap_scale = 1.0 이고 아래 cap_of() 는 값을 그대로 돌려준다 → 2445a2a 와 같은 동작.
  static double cap_scale = 1.0;
  static int cap_pct = 100;
  static inline int64_t cap_of(int64_t us) { return cap_scale == 1.0 ? us : (int64_t)((double)us * cap_scale + 0.5); }
  // [내부 시험] 적립 상한(BLESS_CREDIT_CAP_US): 크레딧이 늘어난 뒤(time_add · WC 환급) 상한을 넘으면 상한으로 자른다.
  //   쉬는 동안 크레딧이 끝없이 쌓여 무거운 국면에서 몫의 1.42배를 쓰던 것(내부 시험 P3)을 막는다. 0 = 상한 없음(기본).
  static int64_t credit_cap_us = 0;
  static std::atomic<int64_t> cap_clipped_us{0}, cap_clips{0};
  static inline void cap_credit() {
    if (credit_cap_us <= 0) return;
    int64_t cur = bless::time_credit_us.load(std::memory_order_acquire);
    while (cur > credit_cap_us) {
      if (bless::time_credit_us.compare_exchange_weak(cur, credit_cap_us, std::memory_order_acq_rel)) {
        cap_clipped_us.fetch_add(cur - credit_cap_us, std::memory_order_relaxed);
        cap_clips.fetch_add(1, std::memory_order_relaxed);
        break;
      }
    }
  }
  static void charge_us(int64_t us, int mode) {
    gpu_us.fetch_add(us, std::memory_order_relaxed);
    const int64_t c = cap_of(us);
    if (mode == 1) {
      extra_us.fetch_add(c, std::memory_order_relaxed);
      bless::wc_extra_us.fetch_add(c, std::memory_order_relaxed);
    } else {
      charged_us.fetch_add(c, std::memory_order_relaxed);
      bless::total_time_us.fetch_add(c, std::memory_order_relaxed);
      if (!bless::time_unlimited.load(std::memory_order_relaxed))
        bless::time_credit_us.fetch_sub(c, std::memory_order_acq_rel);
    }
  }
  static void CUPTIAPI buf_req(uint8_t** b, size_t* sz, size_t* maxr) {
    *b = (uint8_t*)aligned_alloc(8, CUPTI_BUF); *sz = CUPTI_BUF; *maxr = 0;
  }
  static void CUPTIAPI buf_done(CUcontext c, uint32_t sid, uint8_t* b, size_t sz, size_t valid) {
    (void)c; (void)sid; (void)sz;
    cupti_buffers.fetch_add(1, std::memory_order_relaxed);
    uint64_t now_ns = 0; if (c_ts) c_ts(&now_ns);
    CUpti_Activity* r = nullptr;
    std::lock_guard<std::mutex> bg_(buf_mu);
    const uint64_t fp = first_push_ns.load(std::memory_order_relaxed);
    while (c_next && c_next(b, valid, &r) == CUPTI_SUCCESS) {
      if (r->kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
        auto* x = (CUpti_ActivityExternalCorrelation*)r;
        ext_records.fetch_add(1, std::memory_order_relaxed);
        ExtSlot& e = ext_ring[x->correlationId & ((1 << 20) - 1)];
        uint8_t md = (uint8_t)(x->externalId >= 2 ? 1 : 0);
        if (e.cid == x->correlationId && e.has_k && !e.has_ext) {        // 커널이 먼저 왔다 — 이제 모드를 안다
          ext_late.fetch_add(1, std::memory_order_relaxed);
          if (md == 1 && e.us_k > 0) {                                   // 계약분으로 청구해 둔 것을 초과 사용으로 옮긴다
            charged_us.fetch_sub(e.us_k, std::memory_order_relaxed);
            bless::total_time_us.fetch_sub(e.us_k, std::memory_order_relaxed);
            if (!bless::time_unlimited.load(std::memory_order_relaxed)) {
              bless::time_credit_us.fetch_add(e.us_k, std::memory_order_acq_rel);
              cap_credit();                                              // [내부 시험] 환급도 적립 상한 안에서
            }
            extra_us.fetch_add(e.us_k, std::memory_order_relaxed);
            bless::wc_extra_us.fetch_add(e.us_k, std::memory_order_relaxed);
            ext_moved_us.fetch_add(e.us_k, std::memory_order_relaxed);
          }
          e.mode = md; e.has_ext = 1; e.us_k = 0;
        } else {
          e.cid = x->correlationId; e.mode = md; e.has_ext = 1; e.has_k = 0; e.us_k = 0;
        }
      } else if (r->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || r->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
        auto* k = (CUpti_ActivityKernel9*)r;
        if (!k->start || k->end <= k->start) continue;
        cupti_kernels.fetch_add(1, std::memory_order_relaxed);
        ExtSlot& e = ext_ring[k->correlationId & ((1 << 20) - 1)];
        int mode = 0;
        bool hit = (e.cid == k->correlationId && e.has_ext);
        if (hit) { mode = e.mode; ext_hit.fetch_add(1, std::memory_order_relaxed); }
        else ext_miss.fetch_add(1, std::memory_order_relaxed);         // 도착 때 모름 — 계약분으로 청구, 칸에 남김(아래)
        if (fp && k->start > fp && !first_after_end_ns) first_after_end_ns = k->end;
        uint64_t from = k->start > covered_ns ? k->start : covered_ns;   // 여러 스트림 겹친 시간은 한 번만
        uint64_t ns = k->end > from ? k->end - from : 0;
        if (ns < k->end - k->start) overlap_us.fetch_add((int64_t)((k->end - k->start - ns) / 1000), std::memory_order_relaxed);
        if (k->end > covered_ns) covered_ns = k->end;
        intervals.fetch_add(1, std::memory_order_relaxed);
        const int64_t kus = (int64_t)((ns + 500) / 1000);
        charge_us(kus, mode);
        if (!hit) {                                                       // 외부 기록이 뒤에 오면 위에서 옮긴다(그래프처럼 한 ID 에 커널 여럿이면 합산)
          if (e.cid == k->correlationId && e.has_k) e.us_k += cap_of(kus);   // [내부 시험] 청구한 값(용량 시간)으로 남긴다
          else { e.cid = k->correlationId; e.has_ext = 0; e.has_k = 1; e.mode = 0; e.us_k = cap_of(kus); }
        }
        if (now_ns > k->end) {
          int64_t lag = (int64_t)((now_ns - k->end) / 1000);
          lag_sum_us.fetch_add(lag, std::memory_order_relaxed); lag_n.fetch_add(1, std::memory_order_relaxed);
          int64_t mx = lag_max_us.load(); while (lag > mx && !lag_max_us.compare_exchange_weak(mx, lag)) {}
        }
      } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
        auto* m = (CUpti_ActivityMemcpy6*)r;
        if (m->start && m->end > m->start) copy_us.fetch_add((int64_t)((m->end - m->start) / 1000), std::memory_order_relaxed);
      } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
        auto* m = (CUpti_ActivityMemset4*)r;
        if (m->start && m->end > m->start) copy_us.fetch_add((int64_t)((m->end - m->start) / 1000), std::memory_order_relaxed);
      }
    }
    size_t dropped = 0;
    if (c_drop && c_drop(c, sid, &dropped) == CUPTI_SUCCESS && dropped) cupti_dropped.fetch_add((int64_t)dropped);
    if (first_after_end_ns && now_ns > first_after_end_ns + (uint64_t)(3 * tick_us) * 1000 &&
        bless::wc_on.load(std::memory_order_relaxed) && c_push &&
        ext_hit.load(std::memory_order_relaxed) + ext_late.load(std::memory_order_relaxed) == 0 && !ext_broken.exchange(1))
      fprintf(stderr, "[libbless][gt][경고] WC 모드 구분 실패 — 첫 외부 상관 ID 뒤 커널이 끝난 지 갱신 주기 × 3 이 지나도 짝이 하나도 없다"
                      "(외부 상관 기록 %lld 개 · 커널 %lld 개). 초과 사용을 가를 수 없어 WC 통과를 끈다(K3 동작)\n",
              (long long)ext_records.load(), (long long)cupti_kernels.load());
    free(b);
  }
  static bool cupti_init() {
    const char* path = getenv("BLESS_CUPTI_LIB");
    void* h = dlopen(path && path[0] ? path : "libcupti.so.12", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { fprintf(stderr, "[libbless][gt][경고] libcupti dlopen 실패: %s\n", dlerror()); return false; }
    auto reg = (f_reg_t)dlsym(h, "cuptiActivityRegisterCallbacks");
    auto en = (f_kind_t)dlsym(h, "cuptiActivityEnable");
    c_flush = (f_flush_t)dlsym(h, "cuptiActivityFlushAll");
    c_next = (f_next_t)dlsym(h, "cuptiActivityGetNextRecord");
    c_push = (f_push_t)dlsym(h, "cuptiActivityPushExternalCorrelationId");
    c_pop = (f_pop_t)dlsym(h, "cuptiActivityPopExternalCorrelationId");
    c_ts = (f_ts_t)dlsym(h, "cuptiGetTimestamp");
    c_drop = (f_drop_t)dlsym(h, "cuptiActivityGetNumDroppedRecords");
    if (!reg || !en || !c_flush || !c_next || !c_push || !c_pop) { fprintf(stderr, "[libbless][gt][경고] libcupti 심볼 없음\n"); return false; }
    CUptiResult r = reg(buf_req, buf_done);
    if (r != CUPTI_SUCCESS) { fprintf(stderr, "[libbless][gt][경고] cuptiActivityRegisterCallbacks rc=%d (다른 CUPTI 구독자?)\n", (int)r); return false; }
    // BLESS_CUPTI_HES=1: 커널 타임스탬프를 하드웨어 이벤트(HES, Blackwell 전용)로 — 소프트웨어 계측보다 싼지 1-5 에서 잰다.
    //   못 켜면(CUPTI_ERROR_NOT_SUPPORTED 등) rc 를 통계에 남기고 소프트웨어 방식으로 간다(청구는 그대로 된다).
    if (const char* he = getenv("BLESS_CUPTI_HES")) if (he[0] == '1') {
      typedef CUptiResult (*f_hes_t)(uint8_t);
      auto hes = (f_hes_t)dlsym(h, "cuptiActivityEnableHWTrace");
      hes_rc = hes ? (int)hes(1) : -1;
      fprintf(stderr, "[libbless][gt] CUPTI HES(하드웨어 커널 타임스탬프) 요청 rc=%d (%s)\n", hes_rc, hes_rc == 0 ? "켜짐" : "못 켬 — 소프트웨어 방식");
    }
    en(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL); en(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
    en(CUPTI_ACTIVITY_KIND_MEMCPY); en(CUPTI_ACTIVITY_KIND_MEMSET);
    // WC 를 켠 프로세스만: 외부 상관 기록은 "API 활동 기록"이 생길 때만 그 앞에 붙는다(cupti_activity.h:7885-7888).
    //   그래서 커널 발사 API 의 기록만 골라 켠다(cuptiActivityEnableDriverApi/RuntimeApi — 다른 API 는 기록하지 않는다).
    //   커널 기록의 correlationId = 그 발사 API 기록의 correlationId → 앞에 붙은 외부 ID(모드+1)로 계약분/초과 사용을 가른다.
    if (bless::wc_on.load()) {
      typedef CUptiResult (*f_api_t)(CUpti_CallbackId, uint8_t);
      auto drv = (f_api_t)dlsym(h, "cuptiActivityEnableDriverApi");
      auto rt = (f_api_t)dlsym(h, "cuptiActivityEnableRuntimeApi");
      const CUpti_CallbackId dcb[] = {CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchGrid, CUPTI_DRIVER_TRACE_CBID_cuLaunchGridAsync};
      const CUpti_CallbackId rcb[] = {CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000,
        CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060,
        CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000,
        CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernelMultiDevice_v9000,
        CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000};
      int ok = 0, bad = 0, off = 0;
      // 발사 API 만 고르는 방법(cuptiActivityEnableDriverApi/RuntimeApi(cbid, 1)만 부름)은 PyTorch 프로세스에서 기록이 하나도 나오지 않았다
      //   (내부 시험 out/stage3_extdiag.txt: ext_records=0, 합성 시험에서는 됐다). 그래서 문서의 다른 경로(cupti_activity.h:8069-8073)를 쓴다:
      //   RUNTIME · DRIVER 를 통째로 켠 뒤 발사 API 가 아닌 것을 끈다. BLESS_GT_API=all(진단)이면 끄지 않는다.
      ok += en(CUPTI_ACTIVITY_KIND_RUNTIME) == CUPTI_SUCCESS; ok += en(CUPTI_ACTIVITY_KIND_DRIVER) == CUPTI_SUCCESS; bad = 2 - ok;
      const char* apim = getenv("BLESS_GT_API");
      const bool all = apim && !strcmp(apim, "all");
      if (!all) {
        auto in = [](const CUpti_CallbackId* v, size_t n, CUpti_CallbackId c) { for (size_t i = 0; i < n; ++i) if (v[i] == c) return true; return false; };
        for (CUpti_CallbackId c = 1; c < CUPTI_DRIVER_TRACE_CBID_SIZE; ++c)
          if (!in(dcb, sizeof(dcb) / sizeof(dcb[0]), c) && drv && drv(c, 0) == CUPTI_SUCCESS) ++off;
        for (CUpti_CallbackId c = 1; c < CUPTI_RUNTIME_TRACE_CBID_SIZE; ++c)
          if (!in(rcb, sizeof(rcb) / sizeof(rcb[0]), c) && rt && rt(c, 0) == CUPTI_SUCCESS) ++off;
      }
      fprintf(stderr, "[libbless][gt] WC 모드 구분: API 기록(RUNTIME · DRIVER) %d개 켬(실패 %d) · 발사 API 가 아닌 %d개 끔%s\n",
              ok, bad, off, all ? " — 진단 BLESS_GT_API=all(끄지 않음)" : "");
      if (bad) errors.fetch_add(bad);
    }
    return true;
  }
  static inline void ext_set(int mode) {          // 이 스레드의 이후 CUDA 호출(후킹 밖 커널 포함)에 모드를 붙인다
    if (!c_push) return;
    int want = mode + 1;
    if (tl_ext == want) return;
    uint64_t old = 0;
    if (tl_ext > 0) c_pop(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &old);
    c_push(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, (uint64_t)want);
    tl_ext = want;
    if (!first_push_ns.load(std::memory_order_relaxed) && c_ts) { uint64_t t = 0; c_ts(&t); uint64_t z = 0; first_push_ns.compare_exchange_strong(z, t); }
  }

  static CUevent ev_get() {
    if (!pool.empty()) { CUevent e = pool.back(); pool.pop_back(); return e; }
    CUevent e = nullptr;
    CUresult r = cuEventCreate(&e, CU_EVENT_DEFAULT);
    if (r != CUDA_SUCCESS) { warn("cuEventCreate", r); return nullptr; }
    events_made.fetch_add(1, std::memory_order_relaxed);
    return e;
  }
  static void ev_put(CUevent e) { if (e) pool.push_back(e); }

  static bool any_open() {
    for (auto& kv : streams) if (kv.second.open) return true;
    return false;
  }
  static void slot_update() {
    if (!me) return;
    me->busy.store(any_open() ? 1 : 0, std::memory_order_release);
    me->gpu_us.store(gpu_us.load(std::memory_order_relaxed), std::memory_order_relaxed);
    me->seq.fetch_add(1, std::memory_order_relaxed);
    me->updated_us.store(now_us(), std::memory_order_release);
  }

  // 닫힌 구간 처리(mu 잡은 채). 앞에서부터 끝 이벤트가 완료된 것만.
  static void drain_locked() {
    while (!pending.empty()) {
      Interval& iv = pending.front();
      CUresult q = cuEventQuery(iv.e);
      if (q == CUDA_ERROR_NOT_READY) break;
      if (q != CUDA_SUCCESS) { warn("cuEventQuery", q); }
      float ms = 0.f, s_ms = 0.f, e_ms = 0.f;
      CUresult r = cuEventElapsedTime(&ms, iv.s, iv.e);
      if (r != CUDA_SUCCESS) { warn("cuEventElapsedTime", r); ms = 0.f; }
      double dur = ms;
      if (streams_seen.load() > 1 && ref &&
          cuEventElapsedTime(&s_ms, ref, iv.s) == CUDA_SUCCESS &&
          cuEventElapsedTime(&e_ms, ref, iv.e) == CUDA_SUCCESS) {   // 여러 스트림: 겹친 시간은 한 번만
        double s = s_ms, e = e_ms;
        double from = s > covered_ms ? s : covered_ms;
        double clipped = e > from ? e - from : 0.0;
        if (clipped < dur) overlap_us.fetch_add((int64_t)((dur - clipped) * 1000.0), std::memory_order_relaxed);
        dur = clipped;
        if (e > covered_ms) covered_ms = e;
      }
      int64_t us = (int64_t)(dur * 1000.0 + 0.5);
      if (us < 0) us = 0;
      intervals.fetch_add(1, std::memory_order_relaxed);
      gpu_us.fetch_add(us, std::memory_order_relaxed);
      if (iv.mode == 1) {
        extra_us.fetch_add(us, std::memory_order_relaxed);
        bless::wc_extra_us.fetch_add(us, std::memory_order_relaxed);   // 정본 원형과 같은 이름으로도 센다
      } else {
        charged_us.fetch_add(us, std::memory_order_relaxed);
        bless::total_time_us.fetch_add(us, std::memory_order_relaxed);  // feeder 의 total= 은 계약분 청구
        if (!bless::time_unlimited.load(std::memory_order_relaxed))
          bless::time_credit_us.fetch_sub(us, std::memory_order_acq_rel);
      }
      ev_put(iv.s); ev_put(iv.e);
      pending.pop_front();
    }
    while (!copies.empty()) {
      Interval& iv = copies.front();
      CUresult q = cuEventQuery(iv.e);
      if (q == CUDA_ERROR_NOT_READY) break;
      float ms = 0.f;
      if (cuEventElapsedTime(&ms, iv.s, iv.e) == CUDA_SUCCESS)
        copy_us.fetch_add((int64_t)(ms * 1000.0 + 0.5), std::memory_order_relaxed);
      ev_put(iv.s); ev_put(iv.e);
      copies.pop_front();
    }
  }

  // 열린 구간을 닫는다(끝 = 마지막 끝 이벤트). 새 마지막 끝 이벤트를 붙인다.
  static void close_locked(CUstream st, StreamState& ss) {
    if (!ss.open) return;
    pending.push_back({ss.start, ss.last, ss.mode, st});
    ss.start = nullptr;
    ss.last = ev_get();
    ss.open = false;
  }

  static void scan_peers() {
    if (wc_dir.empty()) return;
    std::lock_guard<std::mutex> g(peers_mu);
    for (size_t i = 0; i < peers.size();) {        // 지워진 칸(세션 서버가 비움) 정리
      struct stat sb{};
      if (fstat(peers[i].fd, &sb) != 0 || sb.st_nlink == 0) {
        munmap(peers[i].p, sizeof(Slot)); close(peers[i].fd);
        peers.erase(peers.begin() + i);
      } else ++i;
    }
    DIR* d = opendir(wc_dir.c_str());
    if (!d) return;
    while (dirent* de = readdir(d)) {
      std::string n = de->d_name;
      if (n.size() < 6 || n.compare(n.size() - 5, 5, ".slot")) continue;
      if (me && n == std::string(me->name) + ".slot") continue;
      bool have = false;
      for (auto& p : peers) if (p.name == n) { have = true; break; }
      if (have) continue;
      std::string path = wc_dir + "/" + n;
      int fd = open(path.c_str(), O_RDONLY);
      if (fd < 0) continue;
      struct stat sb{};
      if (fstat(fd, &sb) != 0 || sb.st_size < (off_t)sizeof(Slot)) { close(fd); continue; }
      void* p = mmap(nullptr, sizeof(Slot), PROT_READ, MAP_SHARED, fd, 0);
      if (p == MAP_FAILED) { close(fd); continue; }
      peers.push_back({n, fd, (Slot*)p});
    }
    closedir(d);
  }

  // event 신호: 다른 작업이 모두 "끝나지 않은 일 없음"인가. 갱신이 끊긴 칸(주기 × 3)은 비어 있는 것으로 본다.
  static std::atomic<int64_t> peer_stale_seen{0};   // 판정 때 끊긴 칸(갱신 주기 × 3 넘음)으로 본 횟수
  static bool peers_all_idle() {
    if (ext_broken.load(std::memory_order_relaxed)) return false;   // 모드 구분이 안 되면 WC 통과 없음(위 경고)
    int64_t now = now_us(), maxage = -1;
    bool idle = true;
    {
      std::lock_guard<std::mutex> g(peers_mu);
      for (auto& p : peers) {
        int64_t age = now - p.p->updated_us.load(std::memory_order_acquire);
        if (age > 3 * tick_us) { peer_stale_seen.fetch_add(1, std::memory_order_relaxed); continue; }   // 끊긴 칸 = 비어 있음
        if (age > maxage) maxage = age;           // 나이는 판정에 쓴(끊기지 않은) 칸만으로 잰다
        if (p.p->busy.load(std::memory_order_acquire)) { idle = false; }
      }
    }
    if (maxage >= 0) {
      std::lock_guard<std::mutex> g(age_mu);
      if (ages.size() < 200000) ages.push_back(maxage);
    }
    return idle;
  }

  static void bg_loop() {
    if (ctx) cuCtxSetCurrent(ctx);
    while (true) {
      if (src == SRC_CUPTI && c_flush) c_flush(0);  // 끝난 기록만(덜 찬 버퍼 포함) — 청구는 buf_done 에서
      {
        std::lock_guard<std::mutex> g(mu);
        for (auto& kv : streams) {
          StreamState& ss = kv.second;
          if (src == SRC_CUPTI) {                   // 바쁨 = 스트림에 끝나지 않은 일(후킹 밖 커널 포함)
            if (ss.open && cuStreamQuery(kv.first) == CUDA_SUCCESS) ss.open = false;
          } else if (ss.open && ss.last && cuEventQuery(ss.last) == CUDA_SUCCESS) close_locked(kv.first, ss);   // 주기 조회
        }
        if (src == SRC_EVENT) drain_locked();
        slot_update();
      }
      scan_peers();
      std::this_thread::sleep_for(std::chrono::microseconds(tick_us));
    }
  }

  static void init_env() {
    if (const char* c = getenv("BLESS_CHARGE")) {
      stats_on = true;
      if (!strcmp(c, "gpu")) { charge_gpu = true; src = SRC_CUPTI; }
      else if (!strcmp(c, "gpu_cap")) {                                // [내부 시험] 용량 시간 청구
        charge_gpu = true; src = SRC_CUPTI;
        const char* mp = getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");
        int v = mp ? atoi(mp) : 0;
        if (v >= 1 && v <= 100) { cap_pct = v; cap_scale = v / 100.0; }
        else fprintf(stderr, "[libbless][gt][경고] BLESS_CHARGE=gpu_cap 인데 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=%s — SM 비율 1.0 으로 청구(gpu 와 같음)\n", mp ? mp : "(없음)");
      }
      else if (!strcmp(c, "gpu_event")) { charge_gpu = true; src = SRC_EVENT; }
      else if (strcmp(c, "wall")) fprintf(stderr, "[libbless][gt][경고] BLESS_CHARGE=%s 모름 → wall\n", c);
    }
    if (const char* s = getenv("BLESS_WC_SIGNAL")) {
      stats_on = true;
      if (!strcmp(s, "event")) sig_event = true;
      else if (strcmp(s, "feedlog")) fprintf(stderr, "[libbless][gt][경고] BLESS_WC_SIGNAL=%s 모름 → feedlog\n", s);
    }
    if (const char* t = getenv("BLESS_GT_TICK_US")) { int64_t v = atoll(t); if (v > 0) tick_us = v; }
    if (const char* cc = getenv("BLESS_CREDIT_CAP_US")) { int64_t v = atoll(cc); if (v > 0) { credit_cap_us = v; stats_on = true; } }
    if (const char* d = getenv("BLESS_WC_DIR")) wc_dir = d;
    if (const char* tr = getenv("BLESS_GT_TRACE")) if (tr[0]) trace = fopen(tr, "w");
    if (sig_event && !wc_dir.empty()) {
      const char* tn = getenv("BLESS_TENANT");
      std::string name = (tn && tn[0]) ? tn : std::to_string(getpid());
      std::string path = wc_dir + "/" + name + ".slot";
      int fd = open(path.c_str(), O_RDWR | O_CREAT, 0666);
      if (fd >= 0 && ftruncate(fd, 64) == 0) {
        void* p = mmap(nullptr, 64, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p != MAP_FAILED) {
          me = (Slot*)p;
          me->pid = getpid();
          snprintf(me->name, sizeof(me->name), "%s", name.c_str());
          me->busy.store(0); me->updated_us.store(now_us());
        }
      }
      if (!me) fprintf(stderr, "[libbless][gt][경고] 공유 칸을 못 만들었다: %s\n", path.c_str());
    }
    if (src == SRC_CUPTI && !cupti_init()) {
      // CUPTI 를 못 켜면(다른 CUPTI 구독자 — 프로파일러 등, 또는 libcupti 없음) 청구가 0 이 되어 게이트가 열린다.
      // 그래서 정본 벽시계 청구로 되돌린다. 조용히 하지 않는다(T-5): 경고 한 줄 + 통계 줄의 charge=wall · cupti_fallback=1.
      fprintf(stderr, "[libbless][gt][경고] CUPTI 를 못 켰다 — 벽시계 청구(정본 방식)로 되돌린다\n");
      errors.fetch_add(1);
      cupti_fallback = 1;
      src = SRC_WALL;
      charge_gpu = false;
    }
    if (stats_on)
      fprintf(stderr, "[libbless][gt] 변형(내부 시험 판, 정본 아님): charge=%s cap_pct=%d credit_cap_us=%lld wc_signal=%s tick_us=%lld wc_dir=%s slot=%s\n",
              src == SRC_CUPTI ? (cap_scale != 1.0 ? "gpu_cap(cupti)" : "gpu(cupti)") : src == SRC_EVENT ? "gpu_event" : "wall", cap_pct,
              (long long)credit_cap_us, sig_event ? "event" : "feedlog", (long long)tick_us,
              wc_dir.empty() ? "-" : wc_dir.c_str(), me ? me->name : "-");
  }

  static StreamState& st_locked(CUstream st) {
    auto it = streams.find(st);
    if (it == streams.end()) {
      it = streams.emplace(st, StreamState{}).first;
      streams_seen.store((int)streams.size());
      if (src == SRC_EVENT) it->second.last = ev_get();
    }
    return it->second;
  }

  // 발사 앞: mu 를 잡고(발사 · 끝 기록까지 한 덩어리) 구간을 연다/끊는다
  static void pre_launch(CUstream st, int mode) {
    if (src == SRC_CUPTI) {                       // 청구는 CUPTI 가 한다. 여기서는 모드 표시와 바쁨 표시만
      ext_set(mode);
      if (!bg_started.exchange(true)) { cuCtxGetCurrent(&ctx); bg = std::thread(bg_loop); bg.detach(); }
      std::lock_guard<std::mutex> g(mu);
      bool was_busy = any_open();
      StreamState& ss = st_locked(st);
      ss.open = true;
      if (!was_busy) slot_update();
      if (mode == 1) wc_rides.fetch_add(1, std::memory_order_relaxed);
      if (trace) fprintf(trace, "%lld %d %lld\n", (long long)trace_seq.fetch_add(1) + 1, mode, (long long)now_us());
      return;
    }
    mu.lock();
    if (!ctx) cuCtxGetCurrent(&ctx);
    if (!ref) { ref = ev_get(); if (ref) cuEventRecord(ref, st); }
    if (!bg_started.exchange(true)) { bg = std::thread(bg_loop); bg.detach(); }
    StreamState& ss = st_locked(st);
    if (!ss.last) ss.last = ev_get();
    bool was_busy = any_open();
    if (ss.open) {
      bool idle = (cuStreamQuery(st) == CUDA_SUCCESS);
      if (idle || ss.mode != mode) close_locked(st, ss);
    }
    if (!ss.open) {
      ss.start = ev_get();
      if (ss.start) cuEventRecord(ss.start, st);
      ss.mode = mode;
      ss.open = true;
      if (!was_busy) slot_update();
    }
    if (mode == 1) wc_rides.fetch_add(1, std::memory_order_relaxed);
    if (trace) fprintf(trace, "%lld %d\n", (long long)trace_seq.fetch_add(1) + 1, mode);
  }
  static void post_launch(CUstream st) {
    if (src == SRC_CUPTI) return;
    StreamState& ss = st_locked(st);
    if (ss.last) cuEventRecord(ss.last, st);
    mu.unlock();
  }

  // 동기화 앞: 아직 바쁜 열린 구간은 끝 이벤트를 지금 다시 기록해 후킹 안 된 꼬리 커널까지 덮는다
  static void before_sync(CUstream st, bool all) {
    if (src == SRC_CUPTI) return;
    std::lock_guard<std::mutex> g(mu);
    for (auto& kv : streams) {
      if (!all && kv.first != st) continue;
      StreamState& ss = kv.second;
      if (ss.open && ss.last && cuStreamQuery(kv.first) != CUDA_SUCCESS) cuEventRecord(ss.last, kv.first);
    }
  }
  static void after_sync(CUstream st, bool all) {
    std::lock_guard<std::mutex> g(mu);
    for (auto& kv : streams) {
      if (!all && kv.first != st) continue;
      StreamState& ss = kv.second;
      if (src == SRC_CUPTI) { if (ss.open && cuStreamQuery(kv.first) == CUDA_SUCCESS) ss.open = false; continue; }
      if (ss.open && ss.last && cuEventQuery(ss.last) == CUDA_SUCCESS) close_locked(kv.first, ss);
    }
    drain_locked();
    slot_update();
  }

  // 복사: 앞 구간을 끊고 복사만 따로 잰다(청구 안 함)
  static void pre_copy(CUstream st, CUevent* cs, CUevent* ce) {
    mu.lock();
    StreamState& ss = st_locked(st);
    close_locked(st, ss);
    *cs = ev_get(); *ce = ev_get();
    if (*cs) cuEventRecord(*cs, st);
  }
  static void post_copy(CUstream st, CUevent cs, CUevent ce) {
    if (ce) cuEventRecord(ce, st);
    if (cs && ce) copies.push_back({cs, ce, 2, st});
    mu.unlock();
  }

  static void stats_line(FILE* f) {
    int64_t med = -1, mx = -1; size_t n = 0;
    {
      std::lock_guard<std::mutex> g(age_mu);
      n = ages.size();
      if (n) {
        std::vector<int64_t> v(ages);
        std::nth_element(v.begin(), v.begin() + n / 2, v.end());
        med = v[n / 2];
        mx = *std::max_element(ages.begin(), ages.end());
      }
    }
    size_t np = 0;
    { std::lock_guard<std::mutex> g(peers_mu); np = peers.size(); }
    // ★feeder read_time_stats 정규식("total=… kernels=…")과 겹치지 않게 다른 이름을 쓴다
    fprintf(f, "gt charge=%s wc_signal=%s charged_us=%lld extra_us=%lld gpu_us=%lld wall_cmp_us=%lld copy_us=%lld "
               "overlap_us=%lld credit_us=%lld gate_wait_us=%lld gate_blocks=%lld wc_rides=%lld gt_kernels=%lld "
               "intervals=%lld events=%lld streams=%d pending=%zu peers=%zu peer_age_med_us=%lld peer_age_max_us=%lld "
               "peer_age_n=%zu errors=%lld cupti_kernels=%lld cupti_buffers=%lld cupti_dropped=%lld ext_hit=%lld ext_miss=%lld "
               "lag_mean_us=%lld lag_max_us=%lld cupti_fallback=%d peer_stale_seen=%lld hes_rc=%d ext_broken=%d ext_records=%lld ext_late=%lld ext_moved_us=%lld cap_pct=%d credit_cap_us=%lld cap_clipped_us=%lld cap_clips=%lld\n",
            src == SRC_CUPTI ? "gpu" : src == SRC_EVENT ? "gpu_event" : "wall", sig_event ? "event" : "feedlog",
            (long long)charged_us.load(), (long long)extra_us.load(), (long long)gpu_us.load(),
            (long long)wall_cmp_us.load(), (long long)copy_us.load(), (long long)overlap_us.load(),
            (long long)bless::time_credit_us.load(), (long long)gate_wait_us.load(), (long long)gate_blocks.load(),
            (long long)wc_rides.load(), (long long)bless::kernel_seq.load(), (long long)intervals.load(),
            (long long)events_made.load(), streams_seen.load(), pending.size(), np, (long long)med, (long long)mx, n,
            (long long)errors.load(), (long long)cupti_kernels.load(), (long long)cupti_buffers.load(),
            (long long)cupti_dropped.load(), (long long)ext_hit.load(), (long long)ext_miss.load(),
            (long long)(lag_n.load() ? lag_sum_us.load() / lag_n.load() : -1), (long long)lag_max_us.load(), cupti_fallback, (long long)peer_stale_seen.load(), hes_rc, ext_broken.load(),
            (long long)ext_records.load(), (long long)ext_late.load(), (long long)ext_moved_us.load(),
            cap_pct, (long long)credit_cap_us, (long long)cap_clipped_us.load(), (long long)cap_clips.load());
    fflush(f);
    if (trace) fflush(trace);
  }
  static void stats_reset_ages() { std::lock_guard<std::mutex> g(age_mu); ages.clear(); }
}
