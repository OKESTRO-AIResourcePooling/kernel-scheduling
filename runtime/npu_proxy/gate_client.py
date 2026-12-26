#!/usr/bin/env python3
"""NPU 요청 게이트 클라이언트 — 슬롯(keti.re.kr/npu-<모델>)을 할당받은 파드 안에서 사용함.

디바이스 플러그인이 주입한 환경 변수만으로 동작함:
  KETI_NPU_GATE_URL    게이트 주소          KETI_NPU_GATE_TOKEN  이 파드의 토큰(테넌트 식별)
  KETI_NPU_GATE_TENANT 테넌트 이름(표시용)  KETI_NPU_GATE_SHARE  시간 몫(슬롯/10)

단일 요청:     gate_client.py "질문"
부하(측정용):  gate_client.py --load --dur 60 --conc 4 [--mix 16,64,256] [--go-file F] [--out F]
               닫힌 루프 — 연결마다 응답을 받으면 다음 요청을 보냄
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

URL = os.environ.get("KETI_NPU_GATE_URL", "http://127.0.0.1:18200")
TOKEN = os.environ.get("KETI_NPU_GATE_TOKEN", "")
PROMPT = "What is the capital of France? Answer in one sentence."   # 측정용 고정 문장


def ask(prompt, max_tokens=None, timeout=130):
    body = {"prompt": prompt}
    if max_tokens:
        body["max_tokens"] = max_tokens
    req = urllib.request.Request(URL + "/v1/generate", data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + TOKEN})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}
    except Exception as e:
        return 0, {"error": repr(e)}


def load(a):
    mix = [int(x) for x in a.mix.split(",") if x.strip()] if a.mix else []
    if a.go_file:
        if a.ready_file:
            open(a.ready_file, "w").write("ready\n")
        while not os.path.exists(a.go_file):
            time.sleep(0.05)
    lock = threading.Lock()
    done, lat, codes = [], [], {}
    t0 = time.monotonic()

    def w(k):
        i = k
        while time.monotonic() - t0 < a.dur:
            mt = mix[i % len(mix)] if mix else None
            i += 1
            s = time.monotonic()
            code, d = ask(PROMPT, mt)
            with lock:
                codes[code] = codes.get(code, 0) + 1
                if code == 200:
                    done.append(round(time.monotonic() - t0, 3))
                    lat.append(round((time.monotonic() - s) * 1000, 1))
            if code != 200:
                time.sleep(0.2)        # 거절 · 오류 시 재시도 간격
    ths = [threading.Thread(target=w, args=(k,)) for k in range(a.conc)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    el = time.monotonic() - t0
    ls = sorted(lat)
    out = {"tenant": os.environ.get("KETI_NPU_GATE_TENANT", ""), "share": os.environ.get("KETI_NPU_GATE_SHARE", ""),
           "elapsed": round(el, 2), "conc": a.conc, "done": len(done), "rps": round(len(done) / el, 3),
           "codes": codes,
           "lat_p50_ms": ls[len(ls) // 2] if ls else None,
           "lat_p95_ms": ls[int(len(ls) * 0.95)] if ls else None,
           "lat_max_ms": ls[-1] if ls else None,
           "done_t": done}
    txt = json.dumps(out)
    if a.out:
        tmp = a.out + ".tmp"
        open(tmp, "w").write(txt)
        os.replace(tmp, a.out)
    print(txt, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default=PROMPT)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--dur", type=float, default=60.0)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--mix", default="")
    ap.add_argument("--ready-file", default="")
    ap.add_argument("--go-file", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if not TOKEN:
        print("KETI_NPU_GATE_TOKEN 이 없다 — keti.re.kr/npu-<모델> 슬롯을 요청한 파드에서 실행해야 한다", file=sys.stderr)
        sys.exit(2)
    if a.load:
        load(a)
    else:
        code, d = ask(a.prompt, a.max_tokens or None)
        print(json.dumps({"code": code, **d}, ensure_ascii=False))
        sys.exit(0 if code == 200 else 1)


if __name__ == "__main__":
    main()
