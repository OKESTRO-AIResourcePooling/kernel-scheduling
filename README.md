# kernel-scheduling

**커널 · 요청 수준 시공간 자원 공유 런타임**

AI 반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발 (No.RS-2025-02220502)

> 2026년(2차년도) 말 기준 현황이다.

가속기 한 장을 여러 테넌트가 나눠 쓰도록 **실행 경로에 개입해 시간과 공간을 배분**하는 런타임 계층이다.
GPU는 CUDA 호출을 가로채 커널 단위로, NPU는 벤더 런타임에 개입할 수 없어 요청 유입 경계에서 제어한다.
"얼마나 나눌지"는 `Resource-manager`의 크레딧 피더가 주기마다 넣고, 이 런타임은 그 몫을 실행 경로에서 지킨다.

---

## 구성

| 경로 | 역할 |
|---|---|
| `runtime/libbless/` | CUDA 인터셉션 라이브러리 (LD_PRELOAD). 커널 발사 · 메모리 · 동기화 API 후킹, 시간 크레딧 게이트, 메모리 쿼터, SM 공간 분할 |
| `runtime/libbless/gpu_time.hpp` | 실제 GPU 시간 청구 · GPU 상태 기준 work-conserving 모듈 (선택 기능, 기본 꺼짐) |
| `runtime/gating/` | Killer-Op 게이팅 — 무거운 커널을 제출 전 블로킹 + 스트림 동기화 |
| `runtime/timeslice/` | 라운드 관리, 타임슬라이스 배분 |
| `runtime/resource/` | 가상 SM · 가상 메모리 회계 |
| `runtime/hooks/` | CUDA 훅 |
| `runtime/npu_proxy/` | NPU 요청 게이트 — PE를 소유한 대행 프로세스(`npu_proxy.py`), 게이트 코어(`gate_core.py`), 클라이언트 |
| `runtime/shm/`, `runtime/include/` | 공유 메모리 클라이언트 · 헤더 (컨트롤러와 상태 공유) |

---

## 현재 구현 상태

### 동작 확인된 것

**GPU 시간 축** (`runtime/libbless/`)
- LD_PRELOAD 인터셉션 — 워크로드 코드를 고치지 않는다. 메모리 쿼터 강제
- 토큰 버킷 시간 크레딧 게이트. 몫 계약의 지표는 **점유 시간 비**다 — 계약 3:1에서 실측 3.00 (n=6, 2.99~3.02)
- 선점 응답 하한 약 10 ms — 커널 실행 시간이 아니라 크레딧 충전 주기(10 ms 틱)가 정한다
- 우선순위 연계 — 급함(URGENT) 등급은 정해진 한도 안에서 크레딧을 미리 빌려 쓰고 다음 충전에서 갚는다. 진행 속도는 결국 자기 몫의 충전 속도에 묶인다
- 시간축 work-conserving (`BLESS_TIME_WC`) — 상대가 쉬고 있으면 크레딧이 없어도 통과(편승)한다. 편승분은 계약 회계(점유 시간)에 넣지 않는다
- Killer-Op 게이팅 — 커널 제출 전 블로킹으로 간섭 완화

**GPU 공간 축**
- MPS `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 위임(`BLESS_SPACE_MODE=mps_env`)으로 SM 비율 제어 — 69:29 두 테넌트 동시 실행에서 처리량 비 2.29 (목표 2.38, 오차 4%. 분모는 같은 쌍 안의 저비율 테넌트)
- 시간과 공간을 둘 다 비례로 주면 처리량은 대략 몫의 제곱으로 벌어진다 — 몫 3:1에서 처리량 8.46:1

**NPU 요청 게이트** (`runtime/npu_proxy/`)
- PE를 소유한 대행 프로세스가 테넌트 요청을 받아 대신 실행하고, 실행 비율을 게이트로 배분한다
- GPU 시간 게이트와 같은 피더 · 제어 명령 계열을 쓴다 — 다루는 단위만 커널에서 요청으로 바뀐다
- 테넌트별 큐 + 계약비(점유/몫) 최소 선택, 계약 회계와 편승 회계 분리
- work-conserving 옵션

### 선택 기능 (2차년도 후반 추가 — env로 켜고, 켜지 않으면 위 동작 그대로)

| env | 내용 |
|---|---|
| `BLESS_CHARGE=gpu` | 벽시계 대신 CUPTI 커널 활동 기록(GPU 시작 · 끝)으로 청구한다. 후킹 밖 커널까지 포함하고, 스트림이 겹친 시간은 한 번만 센다. libcupti는 실행 때 불러오며(`BLESS_CUPTI_LIB`), 못 켜면 경고를 남기고 벽시계 청구로 되돌린다 |
| `BLESS_CHARGE=gpu_cap` | 청구 = 실제 GPU 시간 × 그 프로세스의 SM 비율(`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`/100) — 용량 시간 |
| `BLESS_WC_SIGNAL=event`, `BLESS_WC_DIR` | 같은 GPU의 다른 작업에 끝나지 않은 일이 없을 때만 편승한다 (공유 칸 신호) |
| `BLESS_CREDIT_CAP_US` | 크레딧 적립 상한 — 쉬는 동안 크레딧이 끝없이 쌓여 바쁜 구간에 몫을 넘겨 쓰는 것을 막는다 |
| `BLESS_TIME_WC_CAP_PCT` | 편승 비중 상한 — 편승 누적이 계약 소비의 지정 비율을 넘으면 편승을 닫는다 |
| `BLESS_GATE_EVLOG` | 게이트 차단 · 해제 이벤트 로그 (진단용) |

- 실제 GPU 시간 청구 + GPU 상태 기준 편승으로 **경합하지 않을 때 GPU를 놀리지 않는 동작**을 확인했다 (원격 GPU 한 장을 여러 워크로드가 나눠 쓰는 구성)

### 측정으로 확인된 한계

| 항목 | 내용 |
|---|---|
| 제어 양자 | GPU는 커널 1건(μs 단위), NPU는 요청 1건(수백 ms 단위) — NPU 쪽 비율 해상도가 거칠다 |
| 선점 | NPU는 실행 중 요청을 중단할 수 없다 |
| NPU 크레딧 상한 | 0.7 계약에서 실측 지분 0.613 ± 0.017 — 상한에서 잘려 버려지는 크레딧이 몫에 따라 다르다 |
| 요청 길이 분산 | 길이가 섞이면 달성률과 꼬리 지연이 나빠지고, 상한 조정으로는 해결되지 않는다 |
| GPU 시간 청구 비용 | CUPTI 커널 기록 비용이 있어, 짧은 커널이 많은 워크로드에서 처리량이 낮아질 수 있다 |
| 용량 시간 계약 | 처리량이 SM 비율에 비례하지 않는 모델에서는 용량 시간 몫과 처리량 몫이 같지 않다 |
| 편승 비중 상한 | 몫 재배치는 줄이지만 대칭 구성의 편승 이득도 깎는다 — 창 기반 비율로 다시 설계할 대상 |

---

## 앞으로 할 것

- [ ] **GPU 시간축 work-conserving 정식화** — 정밀 유휴 신호(공유 칸 신호로 시작), 청구 비용 축소, 기본값 전환 판단
- [ ] **크레딧 적립 상한 정식화** — 몫 계약 재검증과 함께
- [ ] **NPU 크레딧 상한 절삭 분리** — 쉬는 테넌트의 독식 차단과 충돌하지 않는지 검증
- [ ] **요청 길이 분포를 반영한 몫 배분**
- [ ] **GPU 공간축 재조정** — MPS는 실행 중 비율을 바꿀 수 없어 수단 교체가 필요
- [ ] Command Buffer 파싱 (설계 잔여 항목)

---

## 빌드

```bash
cd runtime/libbless && make                                  # CUDA 인터셉션 라이브러리 (CUDA_HOME 기본 /usr/local/cuda)
cd runtime/libbless && make CUDA_HOME=/usr/local/cuda-12.9   # CUDA 12.x — CUPTI 헤더는 extras/CUPTI/include 에서 찾는다
cd runtime && make                                           # gating_lib.so (아래 주의)
```

> `gating_lib.so`는 공유 메모리 헤더 `shm/kraken_shm.h`를 쓴다. 이 헤더는 `Resource-manager` 저장소에 있으므로,
> 그 저장소의 `shm/` 폴더를 이 저장소 최상위(`runtime/` 옆)에 두고 빌드한다. `libbless`는 단독으로 빌드된다.

요구 사항: CUDA 12.0 이상(CUPTI 헤더 포함 툴킷), Compute Capability 7.0 이상 NVIDIA GPU, Python 3.8 이상

> `.so` 산출물은 빌드 환경(드라이버 · glibc)에 종속적이다. 배포 대상 노드에서 재빌드해야 한다.

---

## 관련 저장소

| 저장소 | 역할 |
|---|---|
| `Resource-manager` | 배분 정책 · 크레딧 피더 · 폐루프 간섭 제어 |
| `workload-profiler` | 워크로드 분류 · 페어링 판정 · 종료 감지 |
| `pooling-device-plugin` | Kubernetes 자원 광고 · 배정 · 자동 배선 (비공개) |
| `pooling-resource-deallocator` | 자원 반납 지연 측정 · 단축 (비공개) |
| `pooling-resource-allocator` | 원격 자원 광고 · 점유 관리 · 회수 (비공개) |
