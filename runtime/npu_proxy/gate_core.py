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

# 선택 순서 정책
#   deficit = 크레딧이 남은 테넌트 중 계약비(charged/granted)가 가장 작은 쪽을 선택함.
#             모두 소진되면 같은 기준으로 편승 실행함(work-conserving)
#   wfq     = 가중 공정 큐잉(시작 시각 기준 — SFQ). 테넌트마다 가상 종료 시각을 두고, 대기 중인 테넌트 가운데
#             가상 시작 시각이 가장 이른 쪽을 선택함. 가중치 = feeder 가 틱마다 주입하는 예산(time_add 값)
#   deficit 은 분모가 상한(CREDIT_CAP)에 잘린 granted 이므로 큰 몫일수록 실제 지분이 계약보다 낮아질 수 있음.
#     wfq 는 분모를 주입 비율로 두어 상한 · 예산 크기 · 요청 길이와 무관하게 비례를 유지함
#   유휴 후 복귀한 테넌트의 독점은 가상 시작 시각을 전역 가상 시각 아래로 내리지 않는 방식으로 방지함
#   wfq 에서 크레딧은 순서가 아니라 회계에만 사용함 — 크레딧이 남은 상태의 실행은 계약분(charged_us),
#     소진 후 실행은 편승분(charged_extra_us). work_conserving=False 이면 크레딧이 있을 때만 실행함
def _policy():
    v = os.environ.get("GATE_POLICY", "deficit")
    if v not in ("deficit", "wfq"):
        raise ValueError(f"GATE_POLICY={v!r} — deficit|wfq 만 지원")
    return v


POLICY = _policy()

# 복귀 대기(wfq) — 응답을 받은 클라이언트가 다음 요청을 보내기까지 수 ms 의 공백이 있음. 이때 몫이 부족한
#   테넌트의 대기열이 비어 있으면 상대 요청이 먼저 실행되어 요청 하나(수백 ms)만큼 지분이 어긋남.
#   몫이 부족한 테넌트가 방금 응답을 받았고 그동안 곧바로 복귀해 왔다면 처리기가 잠시 대기함.
#   디스크 스케줄러 CFQ 의 slice_idle 과 같은 방식이며, 요청 간격이 긴 테넌트는 기다리지 않음
#   대기 상한 = 해당 테넌트 요청 실행 시간 × HOLD_FRAC. 상한 안에 복귀하지 않으면 간격 추정이 커져
#   다음부터는 대기하지 않음. 0 = 대기하지 않음
HOLD_FRAC = float(os.environ.get("GATE_HOLD_FRAC", "0.05"))


class Tenant:
    __slots__ = ("name", "queue", "armed", "credit_us", "granted_us",
                 "charged_us", "charged_extra_us", "done_n", "done_extra_n",
                 "unlimited", "last_run_t", "weight", "vfinish", "est_us", "running",
                 "returns", "gap_s")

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
        # wfq 용: weight = 최근 time_add 값(틱당 예산), vfinish = 가상 종료 시각,
        #   est_us = 요청 1건의 실행 시간 추정(지수 이동 평균), running = 실행 중인 요청 수
        self.weight = 0.0
        self.vfinish = 0.0
        self.est_us = 0.0
        self.running = 0
        # 응답을 돌려준 시각(다음 요청이 아직 없는 것) · 응답 → 다음 요청 간격 추정(초, 지수 이동 평균)
        self.returns = deque(maxlen=256)
        self.gap_s = 0.0


class GateCore:
    """단일 PE 의 요청 스케줄러.

    run_fn(req) -> None 은 실행만 담당하고, 시간 측정 · 차감은 GateCore.step() 이 함."""

    def __init__(self, run_fn, clock=time.monotonic, work_conserving=True, policy=None, hold_frac=None):
        self._run = run_fn
        self._clock = clock
        self._lock = threading.Lock()
        self._tenants = {}
        self.policy = policy or POLICY
        if self.policy not in ("deficit", "wfq"):
            raise ValueError(f"policy={self.policy!r} — deficit|wfq 만 지원")
        self.hold_frac = HOLD_FRAC if hold_frac is None else hold_frac
        self.held_n = 0               # 대기한 횟수(관측용)
        self._vtime = 0.0             # wfq 전역 가상 시각(가장 최근에 시작한 요청의 가상 시작 시각)
        # work_conserving: 크레딧 소진해도 일 있으면 후순위로 서비스(idle 안 함).
        #   False = 기존 strict(non-work-conserving, 크레딧 소진 시 유휴 — 회귀/대조용).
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
                if v > 0:
                    t.weight = v           # 주입 비율(상한 적용 전 값) — wfq 가중치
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
            t = self._tenants[name]
            if t.returns:
                t.gap_s = (3 * t.gap_s + (self._clock() - t.returns.popleft())) / 4
            t.queue.append(req)

    @staticmethod
    def _key(t):
        """선택 키 = (계약비, 마지막 실행 시각).

        두 번째 항은 계약비가 같을 때 라운드로빈으로 순서를 정함."""
        return (t.charged_us / max(t.granted_us, 1.0), t.last_run_t)

    # ---- 선택 + 실행 (스케줄러 루프가 반복 호출) ----
    def _w(self, t):
        """wfq 가중치. 아직 예산이 주입되지 않은 테넌트(미무장 · 신규 등록)는 다른 테넌트들의 평균으로 둠
        (0 이면 계속 밀리고, 임의의 큰 값이면 독점함)."""
        if t.weight > 0:
            return t.weight
        ws = [x.weight for x in self._tenants.values() if x.weight > 0]
        return (sum(ws) / len(ws)) if ws else 1.0

    def _should_hold(self, vs):
        """몫이 더 부족한(가상 시작이 vs 보다 이른) 테넌트가 곧 복귀할 것으로 예상되는지 확인. _lock 안에서 호출함."""
        now, hold = self._clock(), False
        for x in self._tenants.values():
            if x.queue or not x.returns or x.est_us <= 0:
                continue
            w = self.hold_frac * x.est_us / 1e6
            while x.returns and now - x.returns[0] > w:      # 상한 안에 복귀하지 않음 — 추정값을 올림
                x.returns.popleft()
                x.gap_s = (3 * x.gap_s + 2 * w) / 4
            if x.returns and x.gap_s <= w and max(self._vtime, x.vfinish) < vs:
                hold = True
        return hold

    def _eligible(self):
        ready = [t for t in self._tenants.values() if t.queue]
        if not ready:
            return None, False
        if self.policy == "wfq":
            if not self.work_conserving:
                # strict: 크레딧이 남은(또는 게이트 없는) 테넌트만
                ready = [t for t in ready
                         if t.unlimited or (not t.armed) or t.credit_us > 0]
                if not ready:
                    return None, False
            t = min(ready, key=lambda x: (max(self._vtime, x.vfinish), x.last_run_t))
            if self.hold_frac > 0 and self._should_hold(max(self._vtime, t.vfinish)):
                self.held_n += 1
                return None, False
            extra = bool(t.armed and (not t.unlimited) and t.credit_us <= 0)
            return t, extra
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
            est = 0.0
            if self.policy == "wfq":
                start = max(self._vtime, t.vfinish)
                self._vtime = start
                # 실행 시간은 완료 후에 확정되므로 추정값을 먼저 반영하고(실행 중인 요청도 다음 선택에 반영됨)
                #   완료 시 실제 값으로 보정함
                est = t.est_us if t.est_us > 0 else self._est_default()
                t.vfinish = start + est / self._w(t)
            t.running += 1
            return (t, req, extra, est)

    def _est_default(self):
        es = [x.est_us for x in self._tenants.values() if x.est_us > 0]
        return (sum(es) / len(es)) if es else 0.0

    def finish(self, handle, dt_us, ok=True):
        """pick() 으로 꺼낸 요청의 실행 완료 처리 — 소요 시간 dt_us 를 회계에 반영함.
        ok=False(실행 실패)이면 소요 시간은 청구하고 완료 건수에는 넣지 않음."""
        t, req, extra, est = handle
        with self._lock:
            if self.policy == "wfq":
                t.vfinish += (dt_us - est) / self._w(t)
                # 지수 이동 평균(새 값의 비중 1/4)
                t.est_us = dt_us if t.est_us <= 0 else (t.est_us * 3 + dt_us) / 4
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
            if self.policy == "wfq":
                t.returns.append(t.last_run_t)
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
                        "queue": len(t.queue), "running": t.running,
                        "weight": round(t.weight), "est_us": round(t.est_us),
                        "gap_ms": round(t.gap_s * 1000, 2)}
                    for n, t in self._tenants.items()}
