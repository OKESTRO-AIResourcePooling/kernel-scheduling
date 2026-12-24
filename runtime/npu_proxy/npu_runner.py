#!/usr/bin/env python3
"""npu_runner — NPU 요청 게이트(npu_gate.py)의 처리기.

모델을 장치에 적재하고, 게이트의 runner.sock 에 처리기 수만큼 연결함. 연결마다 요청을 하나씩 받아
furiosa-llm 으로 실행하고 결과를 돌려줌. 스케줄링 · 회계는 게이트가 담당함

  게이트 → runner : {"prompt": "...", "max_tokens": N}\\n
  runner → 게이트 : {"text": "..."}\\n   또는  {"err": "..."}\\n
  연결 직후 runner 가 먼저 한 줄:  {"hello": "runner", "model": ..., "devices": ..., "workers": k, "load_s": ...}

게이트 연결이 끊기면 RECONNECT_S 동안 재연결을 시도함(게이트만 재기동된 경우 모델을 다시 적재하지 않음).
재연결에 실패하면 종료해 장치를 반환함
env: NPU_MODEL · KETI_NPU_DEVICES(플러그인이 주입) · RUNNER_SOCK · RUNNER_WORKERS
     RUNNER_FAKE_MS=<ms> 이면 모델 없이 지정 시간만큼 대기 후 응답함(장치 없이 게이트를 확인하는 용도)
"""
import json
import os
import signal
import socket
import sys
import threading
import time

MODEL = os.environ.get("NPU_MODEL", "furiosa-ai/Qwen2.5-0.5B-Instruct")
DEVICES = os.environ.get("KETI_NPU_DEVICES", "")
SOCK = os.environ.get("RUNNER_SOCK", "")
WORKERS = int(os.environ.get("RUNNER_WORKERS", "4"))
FAKE_MS = os.environ.get("RUNNER_FAKE_MS", "")
RECONNECT_S = float(os.environ.get("RUNNER_RECONNECT_S", "15"))   # 컨테이너 재시작(수 초)보다 길게 둠


def log(ev, **kw):
    print(json.dumps({"ts": round(time.time(), 3), "event": ev, **kw}, ensure_ascii=False), flush=True)


# 컨테이너의 1번 프로세스는 SIGTERM 을 기본으로 무시함 — 직접 처리해 유예(5 s)를 기다리지 않고 바로 종료함
#   (다음 작업이 장치를 빨리 할당받도록 함)
signal.signal(signal.SIGTERM, lambda *a: (log("exit", reason="종료 요청(SIGTERM)"), os._exit(0)))

if not SOCK:
    log("fatal", err="RUNNER_SOCK 이 없다")
    sys.exit(2)

log("start", model=MODEL, devices=DEVICES or "auto", workers=WORKERS, fake=bool(FAKE_MS))
t0 = time.time()
if FAKE_MS:
    def generate(prompt, max_tokens):
        time.sleep(float(FAKE_MS) / 1000.0)
        return "fake:%d" % max_tokens
else:
    from furiosa_llm import LLM, SamplingParams
    llm = LLM(MODEL, **({"devices": DEVICES} if DEVICES else {}))
    _sp = {}

    def generate(prompt, max_tokens):
        sp = _sp.get(max_tokens)
        if sp is None:
            sp = _sp[max_tokens] = SamplingParams(max_tokens=max_tokens, temperature=0.0)
        return llm.generate(prompt, sp).outputs[0].text
LOAD_S = round(time.time() - t0, 3)
log("loaded", elapsed=LOAD_S)

alive = threading.Event()
alive.set()


def connect():
    """게이트에 연결함. RECONNECT_S 동안 연결하지 못하면 None."""
    t_end = time.monotonic() + RECONNECT_S
    while time.monotonic() < t_end:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(SOCK)
            return s
        except OSError:
            s.close()
            time.sleep(0.2)
    return None


def worker(i):
    while True:
        s = connect()
        if s is None:
            break
        t0 = time.monotonic()
        serve(i, s)
        log("disconnected", i=i, served_s=round(time.monotonic() - t0, 1))
        if time.monotonic() - t0 < 0.5:
            time.sleep(0.5)                   # 연결 직후 끊김이 반복되는 것을 방지
    alive.clear()                             # 게이트가 복귀하지 않음 — 장치를 반환하고 종료


def serve(i, s):
    try:
        f = s.makefile("rwb", buffering=0)
        f.write((json.dumps({"hello": "runner", "proto": 1, "model": MODEL, "devices": DEVICES or "auto",
                             "workers": WORKERS, "load_s": LOAD_S, "fake": bool(FAKE_MS)}) + "\n").encode())
        while True:
            line = f.readline()
            if not line:
                break
            req = json.loads(line)
            try:
                out = {"text": generate(req["prompt"], int(req["max_tokens"]))}
            except Exception as e:            # 요청 하나의 실패로 처리기가 종료되지 않게 함 — 게이트에 오류를 전달
                out = {"err": "%s: %s" % (type(e).__name__, e)}
            f.write((json.dumps(out, ensure_ascii=False) + "\n").encode())
    except (OSError, ValueError) as e:
        log("worker_error", i=i, err=repr(e))
    finally:
        try:
            s.close()
        except OSError:
            pass


ths = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(WORKERS)]
for th in ths:
    th.start()
log("serving", workers=WORKERS)
while alive.is_set():
    time.sleep(0.5)
log("exit", reason="게이트 연결이 끊겼다")
os._exit(0)
