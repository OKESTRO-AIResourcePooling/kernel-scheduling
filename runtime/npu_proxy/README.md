# npu-proxy — NPU 요청 게이트

- NPU 의 PE 는 배타 단위(같은 PE 에 실행기 2개 불가)이므로 GPU 처럼 프로세스 내부에서 가로챌 수 없음
- npu-proxy 가 PE 의 유일한 실행기를 소유하고 테넌트 요청을 대신 실행하며, 실행 비율을 게이트로 배분
- NPU 는 시간 축으로만 분할 — 공간 분할은 PE 블록 배정(`pooling-device-plugin`)이 담당

## 구조 대응 (GPU ↔ NPU)

| | GPU | NPU |
|---|---|---|
| 데이터 평면 | libbless (LD_PRELOAD 주입) | npu-proxy (독립 프로세스, PE 소유) |
| 제어 채널 | `bless-<pid>.sock` | `<sock-dir>/<tenant>.sock` (같은 명령 체계) |
| 제어 평면 | 크레딧 피더 (10 ms tick) | 같은 피더 사용 (`resource: npu` 태그만 추가) |
| 회계 | 점유 시간 (`time_stats`) | 같음 — 추론 실행 시간 누적 |
| 투명성 | 워크로드 수정 없음 | 앱이 클라이언트 프로토콜 사용 필요 |
| 모델 | 테넌트별 자유 | 실행기당 모델 1개 — 같은 모델 테넌트만 지원 |

## 실행

```bash
python3 npu_proxy.py --pe npu0pe0 \
  --data-sock /run/kraken/npu-data.sock --admin-sock /run/kraken/npu-admin.sock \
  --sock-dir /run/kraken/socks --log-dir /run/kraken/logs
```

- 기동 시 워밍업 시간을 확인하고 비정상이면 중단

## 데이터 평면 (UDS stream, `--data-sock`)

1. handshake: JSON 1줄 `{"tenant": "<id>"}\n` — 미등록 테넌트는 자동 등록
2. 요청: `4B big-endian 길이` + 입력 텐서 bytes
3. 응답: `4B big-endian 길이` + 출력 텐서 bytes — 테넌트별 FIFO 순서 보존
4. 파이프라인 깊이 2 이상 권장 (깊이 1은 재제출 공백만큼 처리율 저하)

- 참조 클라이언트: `client.py` (폐루프 파이프라인 + 1초 처리율 로그)
- 핸드셰이크는 서버가 개행까지 바이트 단위로 읽음 — 버퍼링 readline 사용 시 첫 프레임을 미리 읽어 프레이밍이 깨짐

## 제어 평면 (테넌트별 UDS DGRAM)

| 명령 | 의미 |
|---|---|
| `time_mode <0\|1>` | 게이트 해제 / 무장 (1 = 크레딧 기반 실행 자격) |
| `time_credit <us>` | 잔고 설정. `0` = 차단 시작, `-1` = 무제한 |
| `time_add <us>` | 예산 주입 (피더가 tick 마다 전송) |
| `time_stats` | `<log-dir>/<tenant>.log` 에 `... total=<charged_us> kernels=<완료 수>` 출력 |

- 응답 형식이 libbless 와 같아(`total=(-?\d+) kernels=(\d+)`) 피더를 그대로 사용
- 관리 소켓(`--admin-sock`, DGRAM): `register <t>` / `unregister <t>` / `npu_stats`(→ `<log-dir>/proxy.log` 에 JSON)

## 스케줄링 (`gate_core.py`)

- 크레딧이 남고 대기 요청이 있는 테넌트 중 계약비(점유 / 주입 누적) 최소 테넌트 선택 — 주입 누적이 피더 비율을 따르므로 실행 비율도 비례
- 계약 회계와 편승(work-conserving) 회계 분리
- 실행 후 실행 시간을 점유에 누적하고 크레딧에서 차감, 크레딧 잔고 상한 적용
- 사용하지 않는 방식: 크레딧 최대 테넌트 선택 · 깊이 1 파이프라인에서의 작업 보존 — 목표와 관계없이 균등 분배로 수렴함

## 컨트롤러 연동

- `POST /feeder/register` 에 `resource: "npu"`(기본 `"gpu"`) 지정
- 채널 · 명령 · 회계가 같으므로 피더 동작은 자원 종류와 무관 (태그는 관측 · 기록용)
- 피더 비율 변경(예: 7:3 → 3:7), 테넌트 이탈 · 합류에 따라 실행 비율이 변경됨
