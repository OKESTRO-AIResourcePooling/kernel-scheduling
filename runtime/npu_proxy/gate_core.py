"""NPU 요청 게이트 코어 — 프록시의 스케줄링 · 회계 로직.

runner 를 주입받으므로 NPU SDK 가 없는 환경에서도 단위 테스트 가능.

게이트 의미론 = libbless time_credit 계열 (feeder 계약 그대로):
  time_mode 1      : 게이트 무장 — credit>0 인 동안만 실행 자격
  time_credit <us> : 잔고 설정 (0=차단 시작, -1=unlimited 해제)
  time_add <us>    : 예산 주입 (feeder 가 tick 10ms 마다)
  time_stats       : 로그에 "total=<charged_us> kernels=<완료수>" 출력

설계 원칙
  1) 선택 = min(charged/granted) 정규화 deficit. 크레딧이 가장 많은 테넌트를 고르는 방식은 쓰지 않음
     (크레딧 소비율이 균등해져 목표와 관계없이 5:5 로 수렴함). granted = 누적 주입 예산이므로
     feeder 의 주입 비율이 그대로 실행 비율이 됨
  2) 게이트 무장(armed) 테넌트는 credit ≤ 0 이면 실행하지 않음 (strict — libbless 와 같음).
     클라이언트는 파이프라인 깊이 2 이상 권장

credit 상한: 잔고는 CREDIT_CAP_US 로 제한 (유휴 후 몰아 쓰기 방지)
"""
import os
import threading
import time
from collections import deque

# 잔고 상한 (env GATE_CREDIT_CAP_US, 기본 100ms)
#   주의: 상한이 틱당 주입량보다 작으면 주입 비율이 잘림
#     예) 틱당 A 210ms · B 90ms 주입, 상한 100ms → A 만 100 으로 잘려 실효 비율 1.11:1 (목표 2.33:1)
#   요청 1건의 실행 시간이 상한보다 작을 때 목표 비율이 성립함
CREDIT_CAP_US = float(os.environ.get("GATE_CREDIT_CAP_US", "100000"))   # 잔고 상한

# 되갚음(이전 회계 방식) 비교용 스위치 — 1 이면 이전 회계를 그대로 사용함
LEGACY_REPAY = os.environ.get("GATE_LEGACY_REPAY", "0") == "1"


class Tenant:
    __slots__ = ("name", "queue", "armed", "credit_us", "granted_us",
                 "charged_us", "charged_extra_us", "done_n", "done_extra_n",
                 "unlimited", "last_run_t", "running")

    def __init__(self, name):
        self.name = name
        self.queue = deque()      # 대기 요청 (req 객체 — dict)
        self.armed = False        # time_mode 1
        self.unlimited = True     # time_credit -1 상태 (기본: 게이트 없음)
        self.credit_us = 0.0
        self.granted_us = 0.0     # 누적 주입 예산 (deficit 정규화 분모)
        # 계약 회계와 편승 회계를 분리함
        #   charged_us       = 계약분 — 크레딧으로 실행한 시간 (몫 이행 판정의 분자)
        #   charged_extra_us = 편승분 — work-conserving 으로 실행한 시간
        #     유휴 시간을 쓴 것이므로 계약 이행 판정에서 제외하고, stats() 로는 그대로 노출함
        self.charged_us = 0.0
        self.charged_extra_us = 0.0
        self.done_n = 0
        self.done_extra_n = 0
        # 동률 처리 — 계약비가 같으면 최근에 덜 실행한 테넌트를 먼저 선택함
        #   (없으면 min() 이 항상 먼저 등록된 테넌트를 골라, 같은 몫끼리 한쪽으로 기울어짐)
        self.last_run_t = 0.0
        # 실행 중인 요청 수 — pick() 으로 꺼낸 뒤 아직 finish() 하지 않은 요청
        self.running = 0


class GateCore:
    """단일 PE 의 요청 스케줄러.

    run_fn(req) -> None 은 실행만 담당하고, 시간 측정 · 차감은 GateCore.step() 이 함."""

    def __init__(self, run_fn, clock=time.monotonic, work_conserving=True):
        self._run = run_fn
        self._clock = clock
        self._lock = threading.Lock()
        self._tenants = {}
        # work_conserving: 크레딧을 소진해도 대기 요청이 있으면 후순위로 실행함 (유휴 없음)
        #   False = strict — 크레딧 소진 시 유휴 (비교용)
        self.work_conserving = work_conserving

    # ---- 테넌트 관리 ----
    def register(self, name):
        with self._lock:
            if name not in self._tenants:
                self._tenants[name] = Tenant(name)
            return self._tenants[name]

    def unregister(self, name):
        with self._lock:
            t = self._tenants.pop(name, None)
        return [] if t is None else list(t.queue)   # 미처리 요청 반환(호출자가 정리)

    def tenants(self):
        with self._lock:
            return list(self._tenants)

    # ---- 제어 명령 (libbless 계열) ----
    def cmd(self, name, cmd, arg=None):
        """time_mode/time_credit/time_add 처리. 반환: 응답 문자열 or None."""
        with self._lock:
            t = self._tenants.get(name)
            if t is None:
                return None
            if cmd == "time_mode":
                t.armed = (int(arg) == 1)
                if t.armed:
                    t.unlimited = False
                return None
            if cmd == "time_credit":
                v = int(arg)
                if v < 0:                    # -1 = unlimited (게이트 해제)
                    t.unlimited = True
                    t.credit_us = 0.0
                else:
                    t.unlimited = False
                    t.credit_us = float(min(v, CREDIT_CAP_US))
                return None
            if cmd == "time_add":
                v = float(arg)
                # 상한에 걸려 버려진 주입은 분모(granted)에 넣지 않음
                #   (분모만 계속 쌓이면 쉬던 테넌트의 계약비가 0 으로 내려가 복귀 시 독식함)
                before = t.credit_us
                t.credit_us = min(t.credit_us + v, CREDIT_CAP_US)
                if LEGACY_REPAY:
                    t.granted_us += v          # 비교용 이전 방식
                else:
                    t.granted_us += (t.credit_us - before)
                return None
            if cmd == "time_stats":
                # libbless 형식 유지 (feeder read_time_stats 정규식 호환)
                return (f"[npu-proxy] mode={1 if t.armed else 0} "
                        f"time_credit={int(t.credit_us)} "
                        f"total={int(t.charged_us)} kernels={t.done_n}")
        return None

    # ---- 제출 ----
    def submit(self, name, req):
        with self._lock:
            self._tenants[name].queue.append(req)

    @staticmethod
    def _key(t):
        """선택 키 = (계약비, 마지막 실행 시각).

        두 번째 항은 계약비가 같을 때 라운드로빈으로 순서를 정함."""
        return (t.charged_us / max(t.granted_us, 1.0), t.last_run_t)

    # ---- 선택 + 실행 (스케줄러 루프가 반복 호출) ----
    def _eligible(self):
        ready = [t for t in self._tenants.values() if t.queue]
        if not ready:
            return None, False
        cand = [t for t in ready
                if t.unlimited or (not t.armed) or t.credit_us > 0]
        if cand:
            # 계약 실행 — deficit 선택
            #   분자는 계약분(charged_us)만 사용함. 편승분은 포함하지 않음
            #   granted 가 없는 테넌트(unlimited)는 분모를 1 로 두어 charged 최소 순으로 선택
            return min(cand, key=self._key), False
        # work-conserving: 모든 테넌트가 크레딧을 소진해도 대기 요청이 있으면 실행함
        #   크레딧은 실행 순서만 정하고 실행 여부는 정하지 않음 (유휴로 인한 지연 악화 방지)
        if not self.work_conserving:
            return None, False                # strict: 전원 credit 소진 → 유휴
        # 편승 실행 순서도 계약비(charged_us/granted_us)로 정함
        #   - 총 사용량으로 정하면 편승 이력이 순서에 남아, 오래 편승한 테넌트가 이후 계속 밀림
        #   - 계약비는 편승으로 변하지 않으므로 과거 편승이 이후 배분에 영향을 주지 않음
        #   - 양쪽이 모두 활성이면 계약 실행이 계약비를 계속 갱신하므로 교대 실행이 유지됨
        return min(ready, key=self._key), True

    def pick(self):
        """실행 가능한 요청 1건을 꺼냄(실행은 호출자가 담당). 반환: 핸들 or None.
        처리기가 다른 프로세스 · 파드에 있는 경우, 실행은 게이트 밖에서 하고 소요 시간만 finish() 로 돌려줌."""
        with self._lock:
            t, extra = self._eligible()
            if t is None:
                return None
            req = t.queue.popleft()
            t.running += 1
            return (t, req, extra)

    def finish(self, handle, dt_us, ok=True):
        """pick() 으로 꺼낸 요청의 실행 완료 처리 — 소요 시간 dt_us 를 회계에 반영함.
        ok=False(실행 실패)이면 소요 시간은 청구하고 완료 건수에는 넣지 않음."""
        t, req, extra = handle
        with self._lock:
            if extra and not LEGACY_REPAY:
                # 편승 실행 — 계약 회계에 넣지 않고 크레딧도 차감하지 않음
                #   (차감하면 잔고가 음수로 묶여 이후 실행이 모두 편승이 되고 계약분이 자라지 못함)
                t.charged_extra_us += dt_us
                t.done_extra_n += 1
            else:
                t.charged_us += dt_us
                if t.armed and not t.unlimited:
                    t.credit_us -= dt_us      # 실측시간 차감 (음수 허용 — 다음 add 로 상쇄)
            if ok:
                t.done_n += 1
            elif extra and not LEGACY_REPAY:
                t.done_extra_n -= 1       # 실패한 요청은 편승 건수에서 제외
            t.running = max(0, t.running - 1)
            t.last_run_t = self._clock()
        return (t.name, req, dt_us)

    def step(self):
        """자격 있는 요청 1건 실행. 반환: (tenant_name, req, elapsed_us) or None."""
        h = self.pick()
        if h is None:
            return None
        s = self._clock()
        try:
            self._run(h[1])
        except BaseException:
            # 예외로 끝나도 회계를 마감함 — 소요 시간만큼 청구
            self.finish(h, (self._clock() - s) * 1e6, ok=False)
            raise
        return self.finish(h, (self._clock() - s) * 1e6)

    # ---- 상태 ----
    def stats(self):
        with self._lock:
            return {n: {"armed": t.armed, "unlimited": t.unlimited,
                        "credit_us": round(t.credit_us),
                        "granted_us": round(t.granted_us),
                        # 계약분 / 편승분을 나눠 노출함
                        "charged_us": round(t.charged_us),
                        "charged_extra_us": round(t.charged_extra_us),
                        "done": t.done_n, "done_extra": t.done_extra_n,
                        "queue": len(t.queue), "running": t.running}
                    for n, t in self._tenants.items()}
