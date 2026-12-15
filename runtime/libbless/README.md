# libbless — CUDA 인터셉션 런타임

`LD_PRELOAD`로 워크로드 프로세스에 적재되어 CUDA 커널 발사 · 메모리 · 동기화 API를 가로채고,
테넌트별 **시간 크레딧 게이트 · 메모리 쿼터 · SM 공간 분할**을 적용한다. 워크로드 코드는 고치지 않는다.
몫(크레딧)은 `Resource-manager`의 크레딧 피더가 주기마다 제어 소켓으로 넣는다.

## 빌드

```bash
make                                    # CUDA_HOME 기본 /usr/local/cuda
make CUDA_HOME=/usr/local/cuda-12.9     # CUDA 12.x — CUPTI 헤더는 extras/CUPTI/include 에서 찾는다
```

요구 사항: CUDA 12.0 이상(CUPTI 헤더 포함 툴킷), g++ (C++17). 산출물은 빌드 환경(드라이버 · glibc)에 종속적이므로
배포 대상 노드에서 빌드한다. CUPTI 라이브러리는 선택 기능을 켤 때만 실행 중에 불러온다.

## 사용

```bash
LD_PRELOAD=/path/to/libbless.so BLESS_TENANT=A python3 workload.py
```

프로세스마다 제어 소켓 `/tmp/bless-<pid>.sock`(UDS DGRAM)이 열린다.

## 환경 변수

| 변수 | 설명 |
|---|---|
| `BLESS_TENANT` | 테넌트 이름 |
| `BLESS_MASTER` | 스케줄러 소켓 경로 — 지정하면 기동 시 HELLO 를 보낸다 |
| `BLESS_MEM_QUOTA_MB` | 메모리 쿼터(MB) |
| `BLESS_SPACE_MODE` | SM 공간 분할 방식. `mps_env` = MPS `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 위임 |
| `BLESS_LIMIT_PCT` | SM 비율(%) |
| `KRAKEN_PRIORITY` | `high` / `normal` / `low` — 시간 게이트 우선순위 (`high`는 한도 안에서 크레딧 대출) |
| `BLESS_TIME_WC` | `1`이면 시간축 work-conserving — 상대가 쉬면 크레딧 없이 통과(편승), 편승분은 계약 회계에서 분리 |
| `BLESS_STATS_LOG` | 통계 줄을 덧붙일 파일 (피더가 점유를 읽는다) |
| `BLESS_GATE_METRICS` | `1`이면 게이트 전환 계측 |

선택 기능(기본 꺼짐) — 실제 GPU 시간 청구 · GPU 상태 기준 work-conserving · 적립 상한 · 편승 비중 상한 · 게이트 이벤트 로그:

| 변수 | 설명 |
|---|---|
| `BLESS_CHARGE` | `wall`(기본) · `gpu`(CUPTI 커널 활동 기록으로 청구) · `gpu_cap`(GPU 시간 × SM 비율) |
| `BLESS_CUPTI_LIB` | 불러올 libcupti 경로 (기본 `libcupti.so.12`). 못 불러오면 경고 후 벽시계 청구로 되돌린다 |
| `BLESS_WC_SIGNAL`, `BLESS_WC_DIR` | `event` — 같은 GPU 다른 작업의 미완료 작업 여부(공유 칸)로 편승을 판정 |
| `BLESS_CREDIT_CAP_US` | 크레딧 적립 상한(μs) |
| `BLESS_TIME_WC_CAP_PCT` | 편승 비중 상한(%) |
| `BLESS_GATE_EVLOG` | 게이트 차단 · 해제 이벤트 로그 파일 |

## 제어 소켓 명령 (주요)

| 명령 | 의미 |
|---|---|
| `time_mode <0\|1>` | 시간 게이트 해제 / 무장 |
| `time_credit <us>` | 크레딧 잔고 설정 |
| `time_add <us>` | 크레딧 주입 (피더가 주기마다) |
| `time_unlimited` | 게이트 무제한 |
| `time_stats` | 누적 점유 시간 · 커널 수 출력 |
| `mem_quota <bytes>` | 메모리 쿼터 변경 |
| `set_limit_pct <pct>` | SM 비율 변경 |
| `priority_set <n>`, `urgent_limit <us>` | 우선순위 · 대출 한도 |
| `wc_stats`, `gate_stats`, `mem_stats`, `ctx_stats`, `queue_stats`, `sm_stats` | 통계 |
