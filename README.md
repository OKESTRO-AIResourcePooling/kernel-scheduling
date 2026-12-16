# kernel-scheduling

**커널 · 요청 수준 시공간 자원 공유 런타임**

AI 반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발 (No.RS-2025-02220502)

> 2026년(2차년도) 릴리스 기준

## 개요

- 가속기 한 장을 여러 테넌트가 함께 사용하도록 실행 경로에서 시간과 공간을 배분하는 런타임 계층
- GPU: CUDA 호출을 가로채 커널 단위로 제어
- NPU: 벤더 런타임에 개입할 수 없으므로 요청 유입 경계에서 제어
- 배분 비율은 `Resource-manager`의 크레딧 피더가 주기적으로 전달하고, 이 런타임이 실행 경로에서 적용

---

## 구성

| 경로 | 역할 |
|---|---|
| `runtime/libbless/` | CUDA 인터셉션 라이브러리 (LD_PRELOAD) — 커널 발사 · 메모리 · 동기화 API 후킹, 시간 크레딧 게이트, 메모리 쿼터, SM 공간 분할 |
| `runtime/libbless/gpu_time.hpp` | 실제 GPU 시간 청구 · GPU 상태 기준 work-conserving 모듈 (선택 기능, 기본 꺼짐) |
| `runtime/gating/` | Killer-Op 게이팅 — 무거운 커널의 제출 전 대기 + 스트림 동기화 |
| `runtime/timeslice/` | 라운드 관리, 타임슬라이스 배분 |
| `runtime/resource/` | 가상 SM · 가상 메모리 회계 |
| `runtime/hooks/` | CUDA 훅 |
| `runtime/npu_proxy/` | NPU 요청 게이트 — PE 소유 대행 프로세스(`npu_proxy.py`), 게이트 코어(`gate_core.py`), 클라이언트 |
| `runtime/shm/`, `runtime/include/` | 공유 메모리 클라이언트 · 헤더 (컨트롤러와 상태 공유) |

---

## 주요 기능

### GPU 시간 축 (`runtime/libbless/`)

- LD_PRELOAD 인터셉션 — 워크로드 코드 수정 없음, 메모리 쿼터 적용
- 토큰 버킷 시간 크레딧 게이트
  - 몫 계약 지표 = 점유 시간 비
  - 계약 3:1 에서 측정 3.00 (n=6, 2.99~3.02)
- 선점 응답 하한 약 10 ms — 크레딧 충전 주기(10 ms tick)가 결정
- 우선순위 연계 — 급함(URGENT) 등급은 정해진 한도 안에서 크레딧을 대출하고 다음 충전에서 상환
- 시간축 work-conserving (`BLESS_TIME_WC`)
  - 다른 테넌트가 유휴이면 크레딧 없이 통과(편승)
  - 편승분은 계약 회계(점유 시간)에서 제외
- Killer-Op 게이팅 — 커널 제출 전 대기로 간섭 완화

### GPU 공간 축

- MPS `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 위임(`BLESS_SPACE_MODE=mps_env`)으로 SM 비율 제어
  - 69:29 두 테넌트 동시 실행에서 처리량 비 2.29 (목표 2.38, 오차 4%, 분모 = 같은 쌍의 저비율 테넌트)
- 시간과 공간을 모두 비례로 배분하면 처리량은 몫의 제곱에 가깝게 벌어짐 — 몫 3:1 에서 처리량 8.46:1

### NPU 요청 게이트 (`runtime/npu_proxy/`)

- PE 를 소유한 대행 프로세스가 테넌트 요청을 대신 실행하고 실행 비율을 게이트로 배분
- GPU 시간 게이트와 같은 피더 · 제어 명령 체계 사용 (제어 단위만 커널 → 요청)
- 테넌트별 큐 + 계약비(점유/몫) 최소 선택, 계약 회계와 편승 회계 분리
- work-conserving 옵션

### 선택 기능 (환경 변수로 활성화, 기본 꺼짐)

| 환경 변수 | 내용 |
|---|---|
| `BLESS_CHARGE=gpu` | 벽시계 대신 CUPTI 커널 활동 기록(GPU 시작 · 끝)으로 청구. 후킹되지 않은 커널 포함, 스트림 중첩 시간은 1회만 계산. libcupti 는 실행 시 로드(`BLESS_CUPTI_LIB`)하며 실패 시 경고 후 벽시계 청구로 전환 |
| `BLESS_CHARGE=gpu_cap` | 청구 = 실제 GPU 시간 × SM 비율(`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`/100) — 용량 시간 |
| `BLESS_WC_SIGNAL=event`, `BLESS_WC_DIR` | 같은 GPU 의 다른 작업에 미완료 작업이 없을 때만 편승 (공유 칸 신호) |
| `BLESS_CREDIT_CAP_US` | 크레딧 적립 상한 — 유휴 구간 적립분으로 바쁜 구간에서 몫을 초과 사용하는 것을 방지 |
| `BLESS_TIME_WC_CAP_PCT` | 편승 비중 상한 — 편승 누적이 계약 소비의 지정 비율을 넘으면 편승 중단 |
| `BLESS_GATE_EVLOG` | 게이트 차단 · 해제 이벤트 로그 (진단용) |

- 실제 GPU 시간 청구 + GPU 상태 기준 편승으로, 경합이 없을 때 GPU 를 유휴로 두지 않는 동작 확인 (원격 GPU 한 장을 여러 워크로드가 공유하는 구성)

---

## 알려진 한계

| 항목 | 내용 |
|---|---|
| 제어 단위 | GPU 는 커널 1건(μs 단위), NPU 는 요청 1건(수백 ms 단위) — NPU 비율 해상도가 낮음 |
| 선점 | NPU 는 실행 중인 요청을 중단할 수 없음 |
| NPU 크레딧 상한 | 0.7 계약에서 측정 지분 0.613 ± 0.017 — 상한에서 잘려 버려지는 크레딧이 몫에 따라 다름 |
| 요청 길이 분산 | 길이가 섞이면 달성률 · 꼬리 지연이 악화되며, 상한 조정으로는 해결되지 않음 |
| GPU 시간 청구 비용 | CUPTI 커널 기록 비용으로 짧은 커널이 많은 워크로드의 처리량이 낮아질 수 있음 |
| 용량 시간 계약 | 처리량이 SM 비율에 비례하지 않는 모델에서는 용량 시간 몫과 처리량 몫이 다름 |
| 편승 비중 상한 | 몫 재배치는 줄이지만 대칭 구성의 편승 이득도 줄어듦 — 창 기반 비율로 재설계 예정 |

---

## 향후 계획

- [ ] GPU 시간축 work-conserving 정식화 — 정밀 유휴 신호(공유 칸 신호 기반), 청구 비용 축소, 기본값 전환 검토
- [ ] 크레딧 적립 상한 정식화 — 몫 계약 재검증 포함
- [ ] NPU 크레딧 상한 절삭 분리 — 유휴 테넌트의 독식 방지와의 충돌 여부 검증
- [ ] 요청 길이 분포를 반영한 몫 배분
- [ ] GPU 공간축 재조정 — MPS 는 실행 중 비율 변경이 불가하므로 수단 교체 필요
- [ ] Command Buffer 파싱 (설계 잔여 항목)

---

## 빌드

```bash
cd runtime/libbless && make                                  # CUDA 인터셉션 라이브러리 (CUDA_HOME 기본 /usr/local/cuda)
cd runtime/libbless && make CUDA_HOME=/usr/local/cuda-12.9   # CUDA 12.x — CUPTI 헤더는 extras/CUPTI/include 사용
cd runtime && make                                           # gating_lib.so (아래 참고)
```

- 요구 사항: CUDA 12.0 이상(CUPTI 헤더 포함 툴킷), Compute Capability 7.0 이상 NVIDIA GPU, Python 3.8 이상
- `.so` 산출물은 빌드 환경(드라이버 · glibc)에 종속되므로 배포 대상 노드에서 빌드
- `gating_lib.so` 는 공유 메모리 헤더 `shm/kraken_shm.h`(`Resource-manager` 저장소)를 사용함
  - `Resource-manager` 의 `shm/` 폴더를 이 저장소 최상위(`runtime/` 옆)에 두고 빌드
  - `libbless` 는 단독 빌드 가능

---

## 관련 저장소

| 저장소 | 역할 |
|---|---|
| `Resource-manager` | 배분 정책 · 크레딧 피더 · 폐루프 간섭 제어 |
| `workload-profiler` | 워크로드 분류 · 페어링 판정 · 종료 감지 |
| `pooling-device-plugin` | Kubernetes 자원 광고 · 배정 · 자동 배선 |
| `pooling-resource-deallocator` | 자원 반납 지연 측정 · 단축 |
| `pooling-resource-allocator` | 원격 자원 광고 · 점유 관리 · 회수 |

---

## 라이선스

- [Apache License 2.0](LICENSE)
- 저작권: 한국전자기술연구원(KETI) — [NOTICE](NOTICE) 참고
