#!/usr/bin/env python3
"""npu_gate — NPU 요청 게이트(상주 서비스)

  · 상주: 디바이스 플러그인 DaemonSet 의 사이드카로 실행됨(제어 평면 + HTTP 접수 + 스케줄러)
  · 장치 점유: 모델을 적재한 처리기(runner)는 테넌트가 있을 때만 파드로 기동함. runner 파드는
    `keti.re.kr/npu-pe` 를 정상 요청하므로 PE 점유가 K8s 회계에 그대로 반영됨. 테넌트가 없어지면
    유예(IDLE_GRACE_S) 후 종료해 장치를 반환함
  · 테넌트 = 슬롯 할당: 플러그인이 `keti.re.kr/npu-<모델>` 슬롯을 Allocate 할 때 테넌트 이름과 토큰을
    관리 소켓으로 등록함. 요청은 토큰으로 테넌트를 식별함
  · 몫 = 중앙 feeder: controller 의 feeder 가 GPU 와 같은 명령(time_mode · time_add · time_stats)으로
    테넌트별 제어 소켓에 예산을 주입함(npu_proxy.py 의 제어 평면 계약과 동일)

구성
  관리 소켓  <dir>/admin.sock (DGRAM)   register <t> <token> | unregister <t> | sync <json> | npu_stats
  제어 소켓  <dir>/socks/<t>.sock       libbless 계열 명령. time_stats 응답 → <dir>/logs/<t>.log
  처리기     <dir>/runner.sock (STREAM) runner 파드가 처리기 수만큼 연결을 맺음(한 연결 = 요청 1건씩)
  접수       HTTP :<port>               POST /v1/generate  {"prompt": "...", "max_tokens": N}
                                        Authorization: Bearer <token>   (또는 X-Token)
                                        GET /stats · GET /healthz
스케줄링 = gate_core.GateCore (정책은 GATE_POLICY — deficit | wfq).
"""
import argparse
import json
import os
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gate_core import GateCore

# 요청 1건의 응답 대기 상한(초)
REQ_TIMEOUT_S = float(os.environ.get("NPU_GATE_REQ_TIMEOUT_S", "120"))
ADOPT_S = 20.0            # 게이트 재기동 시 기존 처리기의 재연결을 기다리는 시간(처리기 재연결 시도 15 s + 여유)
LOG_MAX = 4 * 1024 * 1024  # 테넌트 로그 상한 — 초과 시 비움(feeder 는 마지막 줄만 읽음)


def jlog(ev, **kw):
    print(json.dumps({"ts": round(time.time(), 3), "event": ev, **kw}, ensure_ascii=False), flush=True)


class Req:
    __slots__ = ("prompt", "max_tokens", "ev", "text", "err", "t_submit", "t_pick", "t_done", "dead")

    def __init__(self, prompt, max_tokens):
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.ev = threading.Event()
        self.text = None
        self.err = None
        self.t_submit = time.monotonic()
        self.t_pick = None
        self.t_done = None
        self.dead = False             # 요청자가 이미 떠남 — 꺼내더라도 실행하지 않음


# ── runner 파드 수명 관리 (K8s API 직접 호출) ─────────
class K8s:
    SA = "/var/run/secrets/kubernetes.io/serviceaccount"

    def __init__(self):
        self.ok = bool(os.environ.get("KUBERNETES_SERVICE_HOST")) and os.path.exists(self.SA + "/token")
        if self.ok:
            self.api = "https://%s:%s" % (os.environ["KUBERNETES_SERVICE_HOST"],
                                          os.environ.get("KUBERNETES_SERVICE_PORT", "443"))
            self.ctx = ssl.create_default_context(cafile=self.SA + "/ca.crt")

    def call(self, method, path, body=None):
        """반환 (HTTP 코드, JSON 또는 None). 네트워크 오류는 (0, {"error": ...})."""
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.api + path, data=data, method=method, headers={
            "Authorization": "Bearer " + open(self.SA + "/token").read().strip(),
            "Content-Type": "application/json", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10, context=self.ctx) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, None
        except Exception as e:            # 연결 실패 · 시한 초과
            return 0, {"error": repr(e)}


class RunnerPod:
    """runner 파드 하나의 수명 관리 — 생성 · 조회 · 삭제"""

    def __init__(self, a, on_event):
        self.a = a
        self.k = K8s()
        self.name = "kraken-npu-runner-" + a.model_name
        self.path = "/api/v1/namespaces/%s/pods" % a.runner_ns
        self.on_event = on_event
        self.phase = "none"            # none | starting | running | failed
        self.since = time.time()
        self.detail = ""
        self.retry_at = 0.0

    def _set(self, phase, detail=""):
        if phase != self.phase or detail != self.detail:
            self.phase, self.detail, self.since = phase, detail, time.time()
            self.on_event("runner_pod", phase=phase, detail=detail)

    def blocked(self):
        """처리기를 기동할 수 없는 사유. 정상(없음 · 기동 중 · 실행 중)이면 None."""
        if self.phase == "failed":
            return self.detail or "처리기 실패"
        if self.phase == "starting" and self.detail.startswith("배치 대기"):
            return "NPU 를 다른 작업이 쓰고 있다(%s)" % self.detail
        return None

    def spec(self):
        a = self.a
        env = [{"name": "NPU_MODEL", "value": a.model_id},
               {"name": "RUNNER_SOCK", "value": os.path.join(a.dir, "runner.sock")},
               {"name": "RUNNER_WORKERS", "value": str(a.workers)},
               {"name": "PYTHONPATH", "value": "/venv/site-packages"},
               {"name": "PATH", "value": "/venv/bin:/usr/local/bin:/usr/bin:/bin"},
               {"name": "HF_HOME", "value": "/hf"},
               {"name": "HF_HUB_OFFLINE", "value": "1"},
               {"name": "FURIOSA_CACHE_DIR", "value": "/furiosa-cache"}]
        vols = [("venv", a.host_venv + "/lib/python3.10/site-packages", "/venv/site-packages", True, "Directory"),
                ("venvbin", a.host_venv + "/bin", "/venv/bin", True, "Directory"),
                ("hf", a.host_hf, "/hf", True, "Directory"),
                ("fcache", a.host_fcache, "/furiosa-cache", False, "DirectoryOrCreate"),
                ("gate", a.dir, a.dir, False, "Directory")]
        pod = {"apiVersion": "v1", "kind": "Pod",
               "metadata": {"name": self.name, "namespace": a.runner_ns,
                            "labels": {"app": "kraken-npu-runner", "kraken.keti.re.kr/npu-model": a.model_name}},
               "spec": {"restartPolicy": "Never",
                        "terminationGracePeriodSeconds": 5,
                        "tolerations": [{"operator": "Exists"}],
                        "containers": [{
                            "name": "runner", "image": a.runner_image, "imagePullPolicy": "IfNotPresent",
                            "command": ["python", os.path.join(a.dir, "code", "npu_runner.py")],
                            "env": env,
                            "resources": {"limits": {a.pe_resource: str(a.pe)}},
                            "volumeMounts": [{"name": n, "mountPath": m, "readOnly": ro} for n, _, m, ro, _ in vols]}],
                        "volumes": [{"name": n, "hostPath": {"path": h, "type": t}} for n, h, _, _, t in vols]}}
        node = os.environ.get("NODE_NAME", "")
        if node:
            # nodeName 을 직접 지정하지 않고 스케줄러를 거침 — PE 가 없으면 Pending 으로 대기함
            pod["spec"]["nodeSelector"] = {"kubernetes.io/hostname": node}
        if os.environ.get("POD_NAME") and os.environ.get("POD_UID") and os.environ.get("POD_NAMESPACE") == a.runner_ns:
            # 게이트가 속한 DaemonSet 파드가 삭제되면 runner 도 함께 삭제됨(가비지 컬렉션)
            pod["metadata"]["ownerReferences"] = [{"apiVersion": "v1", "kind": "Pod",
                                                   "name": os.environ["POD_NAME"], "uid": os.environ["POD_UID"]}]
        return pod

    def create(self):
        if not self.k.ok:
            self._set("failed", "K8s API 를 쓸 수 없다(클러스터 밖) — runner 를 띄우지 못한다")
            return
        code, body = self.k.call("POST", self.path, self.spec())
        if code in (200, 201, 202):
            self._set("starting", "created")
        elif code == 409:
            self._set("starting", "이미 있음")
        else:
            self._set("failed", "생성 실패 HTTP %s: %s" % (code, (body or {}).get("message") or body))
            self.retry_at = time.time() + 10.0

    def delete(self, why):
        if not self.k.ok:
            return
        code, body = self.k.call("DELETE", self.path + "/" + self.name + "?gracePeriodSeconds=5")
        if code in (200, 202, 404):
            self._set("none", why)
        else:
            self.on_event("runner_pod_delete_failed", code=code, body=str(body)[:200])

    def observe(self):
        """파드 상태를 조회해 phase 를 갱신함. 반환: 파드 존재 여부."""
        if not self.k.ok:
            return False
        code, body = self.k.call("GET", self.path + "/" + self.name)
        if code == 404:
            if self.phase in ("starting", "running"):
                self._set("none", "파드가 사라짐")
            return False
        if code != 200 or not body:
            return self.phase != "none"       # 조회 실패 — 상태를 바꾸지 않음
        if body.get("metadata", {}).get("deletionTimestamp"):
            return True                       # 삭제 진행 중
        ph = body.get("status", {}).get("phase", "")
        if ph in ("Failed", "Succeeded"):
            msg = ""
            for cs in body["status"].get("containerStatuses", []) or []:
                term = (cs.get("state") or {}).get("terminated") or {}
                if term:
                    msg = "exit=%s %s" % (term.get("exitCode"), term.get("reason", ""))
            self._set("failed", "runner 파드 %s %s %s" % (ph, body["status"].get("reason", ""), msg))
        elif ph == "Running":
            self._set("running", "")
        else:
            why = ""
            for c in body.get("status", {}).get("conditions", []) or []:
                if c.get("type") == "PodScheduled" and c.get("status") == "False":
                    why = "배치 대기: " + (c.get("message") or c.get("reason") or "")[:160]
            self._set("starting", why or ph)
        return True


class Gate:
    def __init__(self, a):
        self.a = a
        for d in ("", "socks", "logs", "code"):
            os.makedirs(os.path.join(a.dir, d), exist_ok=True)
        self.plog = open(os.path.join(a.dir, "logs", "proxy.log"), "a", buffering=1)
        self.core = GateCore(None, work_conserving=not a.strict)
        self.lock = threading.Lock()
        self.tenants = {}            # 이름 → 토큰
        self.by_token = {}           # 토큰 → 이름
        self.ctrl = {}               # 이름 → 제어 소켓
        self.logs = {}               # 이름 → 로그 파일
        self.runners = {}            # 연결 id → 정보
        self.runner_seq = 0
        self.runner_hello = {}
        self.t_no_tenant = time.time()
        self.rejected = {"auth": 0, "full": 0, "timeout": 0, "no_runner": 0}
        self.failed = 0
        self.pod = RunnerPod(a, self._ev) if a.runner_mode == "pod" else None
        self._ev("start", model=a.model_name, model_id=a.model_id, policy=self.core.policy,
                 work_conserving=self.core.work_conserving, workers=a.workers, pe=a.pe, port=a.port,
                 runner_mode=a.runner_mode, dir=a.dir)

    def _ev(self, ev, **kw):
        jlog(ev, **kw)
        try:
            self.plog.write(json.dumps({"ts": round(time.time(), 3), "event": ev, **kw}, ensure_ascii=False) + "\n")
        except (OSError, ValueError):
            pass

    # ── 테넌트 ──
    def register(self, name, token):
        with self.lock:
            old = self.tenants.get(name)
            if old == token:
                return False
            if old is not None:
                self.by_token.pop(old, None)      # 같은 이름으로 재할당 — 이전 토큰은 무효
            self.tenants[name] = token
            self.by_token[token] = name
            fresh = name not in self.ctrl
            if fresh:
                self.core.register(name)
                # 슬롯을 할당받은 테넌트는 처음부터 게이트 대상임. feeder 의 arm 명령은 1회만 전달되므로,
                #   게이트만 재기동된 경우에도 상태가 일치하도록 여기서 무장함
                self.core.cmd(name, "time_mode", "1")
                self.core.cmd(name, "time_credit", "0")
                self.logs[name] = open(os.path.join(self.a.dir, "logs", name + ".log"), "a", buffering=1)
                path = os.path.join(self.a.dir, "socks", name + ".sock")
                try:
                    os.unlink(path)
                except OSError:
                    pass
                s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                s.bind(path)
                self.ctrl[name] = s
                threading.Thread(target=self._ctrl_loop, args=(name, s), daemon=True).start()
        self._ev("tenant_up", tenant=name, fresh=fresh, tenants=len(self.tenants))
        return True

    def unregister(self, name):
        with self.lock:
            tok = self.tenants.pop(name, None)
            if tok is None:
                return False
            self.by_token.pop(tok, None)
            s = self.ctrl.pop(name, None)
            f = self.logs.pop(name, None)
            if not self.tenants:
                self.t_no_tenant = time.time()
        for req in self.core.unregister(name):
            req.err = (410, "테넌트가 해제됐다")
            req.ev.set()
        if s:
            s.close()
            try:
                os.unlink(os.path.join(self.a.dir, "socks", name + ".sock"))
            except OSError:
                pass
        if f:
            f.close()
        self._ev("tenant_down", tenant=name, tenants=len(self.tenants))
        return True

    def restore(self):
        """게이트 재기동 시 테넌트 복구 — 플러그인이 할당 시 기록하는 tokens.json 을 읽음.
        플러그인의 주기 동기화(10 s)를 기다리지 않고 유효한 토큰을 바로 인정하기 위함."""
        try:
            table = json.load(open(os.path.join(self.a.dir, "tokens.json")))
        except (OSError, ValueError):
            return
        for n, tok in table.items():
            self.register(n, tok)
        if table:
            self._ev("restored", tenants=len(table))

    def sync(self, table):
        """플러그인이 주기적으로 보내는 전체 목록과 일치시킴(게이트 재기동 시의 복구 경로)."""
        with self.lock:
            cur = dict(self.tenants)
        for n in [n for n in cur if n not in table]:
            self.unregister(n)
        for n, tok in table.items():
            self.register(n, tok)

    def _ctrl_loop(self, name, s):
        while True:
            try:
                data, _ = s.recvfrom(256)
            except OSError:
                return
            parts = data.decode(errors="replace").split()
            if not parts:
                continue
            cmd, arg = parts[0], (parts[1] if len(parts) > 1 else None)
            try:
                resp = self.core.cmd(name, cmd, arg)
            except (ValueError, TypeError) as e:
                self._ev("bad_cmd", tenant=name, cmd=parts, err=str(e))
                continue
            f = self.logs.get(name)
            if resp is not None and f is not None:
                try:
                    if f.tell() > LOG_MAX:
                        f.truncate(0)
                    f.write(resp + "\n")
                except (OSError, ValueError):
                    pass

    def _admin_loop(self, s):
        while True:
            try:
                data, _ = s.recvfrom(65536)
            except OSError:
                return
            txt = data.decode(errors="replace").strip()
            parts = txt.split(None, 2)
            if not parts:
                continue
            try:
                if parts[0] == "register" and len(parts) == 3:
                    self.register(parts[1], parts[2])
                elif parts[0] == "unregister" and len(parts) >= 2:
                    self.unregister(parts[1])
                elif parts[0] == "sync" and len(parts) >= 2:
                    self.sync(json.loads(txt.split(None, 1)[1]).get("tenants", {}))
                elif parts[0] == "npu_stats":
                    self._ev("npu_stats", **self.stats())
                else:
                    self._ev("bad_admin", msg=txt[:120])
            except Exception as e:                 # 관리 명령 하나의 오류로 게이트가 종료되지 않게 함
                self._ev("admin_error", msg=txt[:120], err=repr(e))

    # ── 처리기(runner) 연결 ──
    def _runner_accept(self, srv):
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=self._runner_conn, args=(conn,), daemon=True).start()

    def _runner_conn(self, conn):
        f = conn.makefile("rwb", buffering=0)
        try:
            hello = json.loads(f.readline() or b"{}")
        except ValueError:
            hello = {}
        if hello.get("hello") != "runner" or hello.get("proto") != 1:
            self._ev("runner_conn_refused", hello={k: hello.get(k) for k in ("hello", "proto")})
            conn.close()
            return
        with self.lock:
            self.runner_seq += 1
            rid = self.runner_seq
            self.runners[rid] = {"since": time.time(), "busy": False}
            self.runner_hello = {k: hello.get(k) for k in ("model", "devices", "workers", "load_s", "fake")}
            n = len(self.runners)
        self._ev("runner_conn_up", id=rid, conns=n, **self.runner_hello)
        idle_n = 0
        try:
            while True:
                h = self.core.pick()
                if h is None:
                    time.sleep(0.001)         # 대기 중 휴면(1 ms)
                    idle_n += 1
                    if idle_n % 1000 == 0:
                        # 유휴 중 연결 상태를 1 s 에 한 번 확인함(끊긴 연결로 요청을 보내지 않도록)
                        try:
                            conn.setblocking(False)
                            try:
                                if conn.recv(1, socket.MSG_PEEK) == b"":
                                    break
                            except (BlockingIOError, InterruptedError):
                                pass
                        finally:
                            conn.setblocking(True)
                    continue
                idle_n = 0
                req = h[1]
                if req.dead:
                    self.core.finish(h, 0.0, ok=False)
                    continue
                req.t_pick = time.monotonic()
                ok = False
                try:
                    self.runners[rid]["busy"] = True
                    f.write((json.dumps({"prompt": req.prompt, "max_tokens": req.max_tokens}) + "\n").encode())
                    line = f.readline()
                    if not line:
                        raise ConnectionError("runner 연결이 끊겼다")
                    out = json.loads(line)
                    if out.get("err"):
                        req.err = (502, "runner 오류: " + str(out["err"])[:200])
                    else:
                        req.text = out.get("text", "")
                        ok = True
                except (OSError, ValueError) as e:
                    req.err = (503, "runner 연결 오류: %r" % (e,))
                    raise
                finally:
                    self.runners.get(rid, {})["busy"] = False
                    req.t_done = time.monotonic()
                    self.core.finish(h, (req.t_done - req.t_pick) * 1e6, ok=ok)
                    if not ok:
                        self.failed += 1
                    req.ev.set()
        except (OSError, ValueError) as e:
            self._ev("runner_conn_error", id=rid, err=repr(e))
        finally:
            with self.lock:
                self.runners.pop(rid, None)
                n = len(self.runners)
            try:
                conn.close()
            except OSError:
                pass
            self._ev("runner_conn_down", id=rid, conns=n)

    def _runner_manager(self):
        """테넌트가 있으면 runner 를 기동하고, 없어진 뒤 유예가 지나면 종료함."""
        p = self.pod
        p.observe()
        adopt_until = 0.0
        if p.phase in ("starting", "running"):
            # 게이트 재기동 — 모델을 적재한 처리기가 남아 있으면 재사용함. 처리기는 연결이 끊기면 일정 시간
            #   재연결을 시도한 뒤 종료함(npu_runner.RECONNECT_S). 시한 안에 연결되지 않으면 새로 기동함
            adopt_until = time.time() + ADOPT_S
            self._ev("runner_adopt", phase=p.phase, wait_s=ADOPT_S)
        elif p.phase != "none":
            p.delete("게이트 재시작 — 끝난 runner 정리")
        st = {"obs": 0.0, "adopt": adopt_until, "err": None}
        while True:
            time.sleep(1.0)
            try:
                self._manage_once(p, st)
                st["err"] = None
            except Exception as e:                 # 관리 스레드가 종료되지 않도록 기록하고 계속함
                if st["err"] != repr(e):
                    st["err"] = repr(e)
                    self._ev("runner_manager_error", err=repr(e))

    def _manage_once(self, p, st):
        now = time.time()
        with self.lock:
            want = bool(self.tenants)
            idle_s = now - self.t_no_tenant
            conns = len(self.runners)
        if now - st["obs"] >= (2.0 if p.phase in ("starting", "failed") else 10.0):
            st["obs"] = now
            exists = p.observe()
            if p.phase == "failed" and exists and now >= p.retry_at:
                p.delete("실패한 runner 정리")
                p.retry_at = now + 10.0
                return
        if want:
            if p.phase == "none" and now >= p.retry_at:
                p.create()
            elif st["adopt"] and (conns > 0 or now > st["adopt"]):
                if conns == 0 and p.phase == "running":
                    p.delete("다시 붙지 않은 runner 재기동")
                st["adopt"] = 0.0
            elif p.phase == "running" and conns == 0 and now - p.since > 120.0:
                # 파드는 Running 이나 2분 동안 연결이 없음 — 모델 적재 실패 등으로 보고 재기동함
                self._ev("runner_stuck", since_s=round(now - p.since, 1))
                p.delete("연결 없는 runner 재기동")
                p.retry_at = now + 5.0
        elif p.phase != "none" and idle_s >= self.a.idle_grace:
            p.delete("테넌트 없음 %.0f s — 장치를 놓는다" % idle_s)

    # ── 접수 ──
    def submit(self, token, tenant_hdr, prompt, max_tokens):
        """반환 (HTTP 코드, 본문 dict)."""
        with self.lock:
            name = self.by_token.get(token or "")
            if name is None or (tenant_hdr and tenant_hdr != name):
                self.rejected["auth"] += 1
                return 403, {"error": "토큰이 등록된 테넌트와 맞지 않는다"}
            no_runner = not self.runners
        blocked = self.pod.blocked() if (no_runner and self.pod) else None
        if blocked:
            # 처리기를 기동할 수 없는 상태(NPU 사용 중 · 처리기 실패) — 대기시키지 않고 사유와 함께 바로 응답함.
            #   정상 기동 중(약 10 s)이면 대기열에서 기다림
            self.rejected["no_runner"] += 1
            return 503, {"error": "처리기를 띄울 수 없다 — " + blocked}
        st = self.core.stats().get(name, {})
        if st.get("queue", 0) >= self.a.max_queue:
            self.rejected["full"] += 1
            return 429, {"error": "대기열이 가득 찼다(%d)" % self.a.max_queue}
        req = Req(prompt, max_tokens or self.a.max_tokens)
        try:
            self.core.submit(name, req)
        except KeyError:
            return 410, {"error": "테넌트가 해제됐다"}
        if not req.ev.wait(timeout=REQ_TIMEOUT_S):
            req.dead = True
            with self.lock:
                no_runner = not self.runners
            self.rejected["no_runner" if no_runner else "timeout"] += 1
            if no_runner:
                ph = self.pod.phase if self.pod else "external"
                return 503, {"error": "처리기(runner)가 없다 — %s %s" % (ph, self.pod.detail if self.pod else "")}
            return 504, {"error": "응답 대기 %d s 초과" % REQ_TIMEOUT_S}
        if req.err:
            return req.err[0], {"error": req.err[1]}
        return 200, {"text": req.text, "tenant": name,
                     "ttft_ms": round((req.t_done - req.t_submit) * 1000, 1),
                     "queue_ms": round((req.t_pick - req.t_submit) * 1000, 1),
                     "run_ms": round((req.t_done - req.t_pick) * 1000, 1)}

    def stats(self):
        with self.lock:
            runner = {"mode": self.a.runner_mode, "conns": len(self.runners),
                      "busy": sum(1 for r in self.runners.values() if r["busy"]),
                      "hello": self.runner_hello}
            if self.pod:
                runner.update(pod=self.pod.name, phase=self.pod.phase, detail=self.pod.detail,
                              phase_age_s=round(time.time() - self.pod.since, 1))
            n = len(self.tenants)
        return {"model": self.a.model_name, "policy": self.core.policy,
                "work_conserving": self.core.work_conserving, "tenants_n": n,
                "tenants": self.core.stats(), "runner": runner,
                "rejected": dict(self.rejected), "failed": self.failed}

    def serve(self):
        a = self.a
        adm = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        for name in ("admin.sock", "runner.sock"):
            try:
                os.unlink(os.path.join(a.dir, name))
            except OSError:
                pass
        adm.bind(os.path.join(a.dir, "admin.sock"))
        threading.Thread(target=self._admin_loop, args=(adm,), daemon=True).start()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(os.path.join(a.dir, "runner.sock"))
        os.chmod(os.path.join(a.dir, "runner.sock"), 0o666)
        srv.listen(64)
        self.restore()
        threading.Thread(target=self._runner_accept, args=(srv,), daemon=True).start()
        if self.pod:
            threading.Thread(target=self._runner_manager, daemon=True).start()
        gate = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _send(self, code, obj):
                out = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                if code in (429, 503):
                    self.send_header("Retry-After", "2")
                self.end_headers()
                self.wfile.write(out)

            def do_POST(self):
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    mt = body.get("max_tokens")
                    if mt is not None:
                        mt = int(mt)
                        if not (1 <= mt <= a.max_tokens_limit):
                            raise ValueError("max_tokens 는 1~%d" % a.max_tokens_limit)
                    prompt = str(body.get("prompt", ""))
                    if not prompt:
                        raise ValueError("prompt 가 비었다")
                except (ValueError, TypeError) as e:
                    return self._send(400, {"error": "잘못된 요청: %s" % e})
                tok = self.headers.get("X-Token", "")
                auth = self.headers.get("Authorization", "")
                if auth.startswith("Bearer "):
                    tok = auth[7:].strip()
                code, obj = gate.submit(tok, self.headers.get("X-Tenant", ""), prompt, mt)
                try:
                    self._send(code, obj)
                except OSError:
                    pass                      # 클라이언트가 먼저 연결을 종료함

            def do_GET(self):
                p = self.path.rstrip("/")
                if p == "/stats":
                    self._send(200, gate.stats())
                elif p == "/healthz":
                    st = gate.stats()
                    self._send(200, {"ok": True, "tenants": st["tenants_n"], "runner": st["runner"]})
                else:
                    self._send(404, {"error": "not found"})

            def log_message(self, *x):
                pass

        httpd = ThreadingHTTPServer((a.bind, a.port), H)
        httpd.daemon_threads = True
        self._ev("serving", bind=a.bind, port=a.port)
        httpd.serve_forever()


def main():
    e = os.environ.get
    ap = argparse.ArgumentParser(prog="npu-gate")
    ap.add_argument("--model-name", default=e("NPU_GATE_MODEL", "qwen25"), help="리소스 접미 — keti.re.kr/npu-<이름>")
    ap.add_argument("--model-id", default=e("NPU_GATE_MODEL_ID", "furiosa-ai/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--dir", default=e("NPU_GATE_DIR", ""))
    ap.add_argument("--bind", default=e("NPU_GATE_BIND", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(e("NPU_GATE_PORT", "18200")))
    ap.add_argument("--workers", type=int, default=int(e("NPU_GATE_WORKERS", "4")),
                    help="runner 가 맺는 연결 수 = 동시에 도는 요청 수 (표준 조건 4)")
    ap.add_argument("--pe", type=int, default=int(e("NPU_GATE_PE", "8")), help="runner 가 요청하는 PE 수 (표준 조건 8)")
    ap.add_argument("--pe-resource", default=e("NPU_GATE_PE_RESOURCE", "keti.re.kr/npu-pe"))
    ap.add_argument("--max-tokens", type=int, default=int(e("NPU_GATE_MAX_TOKENS", "64")), help="요청이 안 적었을 때의 길이")
    ap.add_argument("--max-tokens-limit", type=int, default=int(e("NPU_GATE_MAX_TOKENS_LIMIT", "1024")))
    ap.add_argument("--max-queue", type=int, default=int(e("NPU_GATE_MAX_QUEUE", "64")), help="테넌트별 대기 상한")
    ap.add_argument("--idle-grace", type=float, default=float(e("NPU_GATE_IDLE_GRACE_S", "30")),
                    help="테넌트가 없어진 뒤 runner 를 내리기까지")
    ap.add_argument("--strict", action="store_true", default=e("NPU_GATE_STRICT", "0") == "1",
                    help="크레딧이 있어야만 실행(work-conserving 끔)")
    ap.add_argument("--runner-mode", default=e("NPU_GATE_RUNNER", "pod"), choices=["pod", "external"],
                    help="pod = 게이트가 runner 파드를 띄우고 내린다 / external = 밖에서 띄운 runner 가 붙는다(시험용)")
    ap.add_argument("--runner-image", default=e("NPU_GATE_RUNNER_IMAGE", "kraken-npu:qwen"))
    ap.add_argument("--runner-ns", default=e("NPU_GATE_RUNNER_NS", e("POD_NAMESPACE", "kube-system")))
    ap.add_argument("--host-venv", default=e("NPU_GATE_HOST_VENV", "/opt/npu_test/rngd-verify/.venv"))
    ap.add_argument("--host-hf", default=e("NPU_GATE_HOST_HF", "/opt/.cache/huggingface"))
    ap.add_argument("--host-fcache", default=e("NPU_GATE_HOST_FCACHE", "/opt/.cache/furiosa"))
    a = ap.parse_args()
    if not a.dir:
        a.dir = "/var/lib/kraken/npu-gate/" + a.model_name
    Gate(a).serve()


if __name__ == "__main__":
    main()
