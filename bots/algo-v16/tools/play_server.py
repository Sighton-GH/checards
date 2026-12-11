#!/usr/bin/env python3
"""play_server.py - play Checards in the browser against the TS engine, the algorithmic bot or a network.

    python tools/play_server.py            # then open http://127.0.0.1:8765  (opens automatically)

It starts `checards play-server` (the real C++ rules, the same driver used in training and evaluation) and serves
tools/play.html. Needs: the built checards binary, and Node.js on PATH for the TS engine. Every finished game is
appended to --save as a FULL-information game record (readable by tools/analyze_games.py), so your wins against TS
can be analysed with the same tools as the bots' games.

Results log: every game start, finish (win/draw/loss), resignation, abandoned game and note you type is appended to
<save>.log.jsonl (finished games carry their full record). The page's "Download all results" button, or
http://127.0.0.1:8765/download, saves that log as one checards_results_<date>.jsonl file to send back.

If a network opponent is missing from the list, add it:  --net "Label=path/to/model.bin"   (repeatable)
The TS engine is an opponent only if the bundle ran: the page shows an error instead of silently falling back to a
network (the web app's old behaviour).
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
V13 = ("Algo bot v13=algo:hiddenAceTarget=1,loneAce=150,aceGuard=60,prior=1,aceJoker=150,kl=1,hunt=1000,huntFlee=1,"
       "endCards=8,klOppLook=1")
V14 = V13.replace("Algo bot v13", "Algo bot v14") + ",atkExpose=1,selfRead=0.5"
V15 = V14.replace("Algo bot v14", "Algo bot v15") + ",atkFix=1,klOppPartial=1"
V16 = V15.replace("Algo bot v15", "Algo bot v16") + ",quickWorlds=8"


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def result_for(end, human):
    """W / D / L from the human's point of view."""
    if end in ("RedWins", "BlackWins"):
        return "W" if (end == "RedWins") == (human == 0) else "L"
    return "D"


def default_exe():
    for rel in ("../bin-dev/checards.exe", "../bin/checards.exe", "../bin/checards", "../bin-win/checards.exe"):
        p = os.path.normpath(os.path.join(HERE, rel))
        if os.path.exists(p):
            return p
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=default_exe())
    ap.add_argument("--ts-bridge", default=os.path.join(HERE, "ts", "ts_engine_bridge.mjs"))
    ap.add_argument("--node", default="node")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--net", action="append", default=[], help='extra network opponent "Label=path.bin"')
    ap.add_argument("--sims", type=int, default=800, help="simulations per move for network opponents")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-fixes", action="store_true", help="network opponents use the historical (buggy) search")
    ap.add_argument("--save", default=os.path.join(os.path.expanduser("~"), "Downloads", "checards_human_games.jsonl"))
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    if not args.exe or not os.path.exists(args.exe):
        sys.exit("checards binary not found; pass --exe (build with: make OBJDIR=build/obj-win BINDIR=bin-dev all)")

    opponents = [V16, V15, V14, V13, "Algo bot v2=algo:hiddenAceTarget=1,loneAce=60,aceGuard=15,prior=1", "TS engine=ts"]
    for cand in (os.path.expanduser("~/Downloads/champion-fir.bin"), os.path.join(HERE, "..", "assets", "champion-fir.bin")):
        if os.path.exists(cand):
            opponents.append("Net champion-fir=" + os.path.normpath(cand))
            break
    for n in args.net:
        opponents.append(n)
    cmd = [args.exe, "play-server", "--opponents", "|".join(opponents), "--sims", str(args.sims),
           "--threads", str(args.threads), "--fixes", "0" if args.no_fixes else "1", "--save", args.save,
           "--ts-bridge", args.ts_bridge, "--ts-node", args.node]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    lock = threading.Lock()

    def rpc(obj):
        with lock:
            if proc.poll() is not None:
                return {"ok": False, "error": "the engine process has exited"}
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            return json.loads(line) if line else {"ok": False, "error": "no reply from the engine"}

    log_path = args.save + ".log.jsonl"
    track_lock = threading.Lock()
    log_lock = threading.Lock()
    cur = {}  # the game in progress: opp, human, started, turn, done, id

    def log_event(ev):
        ev = {"time": now(), **ev}
        with log_lock:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev) + "\n")
        return ev

    def read_jsonl(path):
        out = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            out.append(json.loads(line))
                        except ValueError:
                            pass
        return out

    def summary():
        tally = {}
        games = []
        for ev in read_jsonl(log_path):
            if ev.get("type") not in ("end", "resign", "abandoned"):
                continue
            t = tally.setdefault(ev.get("opp", "?"), {"W": 0, "D": 0, "L": 0, "abandoned": 0})
            if ev["type"] == "abandoned":
                t["abandoned"] += 1
            else:
                t[ev.get("result", "D")] += 1
            games.append(ev)
        notes = sum(1 for ev in read_jsonl(log_path) if ev.get("type") == "note")
        return {"ok": True, "tally": tally, "recent": games[-12:][::-1], "notes": notes, "log": log_path}

    def close_current(kind, extra=None):
        """Log the game in progress as resigned or abandoned (it never reached the engine's save file)."""
        if not cur or cur.get("done"):
            return None
        st = rpc_raw({"cmd": "state", "since": 0, "wait_ms": 0})
        moves = [e for e in st.get("events", [])] if st.get("ok") else []
        cur["done"] = True
        ev = {"type": kind, "game": cur["id"], "opp": cur["opp"], "human": cur["human"], "turn": st.get("turn"),
              "events": moves}
        if kind == "resign":
            ev["result"] = "L"
        return log_event({**ev, **(extra or {})})

    def track(req, rep):
        """Watch the engine's replies and log starts and finishes."""
        if not rep.get("ok"):
            return
        if req.get("cmd") == "new":
            gid = len([e for e in read_jsonl(log_path) if e.get("type") == "start"]) + 1
            cur.clear()
            cur.update({"id": gid, "opp": req.get("opp"), "human": rep.get("human", req.get("human")), "done": False})
            log_event({"type": "start", "game": gid, "opp": cur["opp"], "human": cur["human"], "setup": req.get("setup")})
        if cur and not cur.get("done") and rep.get("done"):
            cur["done"] = True
            res = result_for(rep.get("end"), cur["human"]) if not rep.get("error") else "D"
            rec = None
            if not rep.get("error"):  # the engine appended this game's full record before replying
                saved = read_jsonl(args.save)
                if saved and saved[-1].get("meta", {}).get("opponent") == cur["opp"]:
                    rec = saved[-1]
            log_event({"type": "end", "game": cur["id"], "opp": cur["opp"], "human": cur["human"], "end": rep.get("end"),
                       "result": res, "turn": rep.get("turn"), "error": rep.get("error") or None,
                       "record": rec})

    def rpc_raw(obj):
        return rpc(obj)

    def rpc_logged(req):
        if req.get("cmd") == "new":
            close_current("abandoned")
        rep = rpc(req)
        track(req, rep)
        return rep

    def bundle():
        lines = [json.dumps({"type": "header", "created": now(), "engine": args.exe, "opponents": opponents,
                             "summary": summary()["tally"]})]
        lines += [json.dumps(ev) for ev in read_jsonl(log_path)]
        return ("\n".join(lines) + "\n").encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, open(os.path.join(HERE, "play.html"), "rb").read(), "text/html; charset=utf-8")
            elif self.path == "/download":
                body = bundle()
                name = "checards_results_" + datetime.datetime.now().strftime("%Y-%m-%d_%H%M") + ".jsonl"
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/summary":
                self._send(200, json.dumps(summary()).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path not in ("/api", "/note", "/resign"):
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length", "0"))
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, b'{"ok":false,"error":"bad JSON"}', "application/json")
            if self.path == "/note":
                text = str(req.get("text", "")).strip()[:4000]
                if not text:
                    return self._send(200, b'{"ok":false,"error":"empty note"}', "application/json")
                ev = log_event({"type": "note", "game": req.get("game") or (cur.get("id") if cur else None),
                                "opp": req.get("opp") or cur.get("opp"), "turn": req.get("turn"), "text": text})
                return self._send(200, json.dumps({"ok": True, "note": ev}).encode(), "application/json")
            if self.path == "/resign":
                with track_lock:
                    ev = close_current("resign")
                return self._send(200, json.dumps({"ok": ev is not None, "event": ev,
                                                   "error": None if ev else "no game in progress"}).encode(),
                                  "application/json")
            if req.get("cmd") == "quit":  # the page must not be able to stop the engine
                req = {"cmd": "hello"}
            with track_lock:
                rep = rpc_logged(req)
            self._send(200, json.dumps(rep).encode(), "application/json")

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), H)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Checards play server on {url}\n  engine: {args.exe}\n  opponents: {[o.split('=')[0] for o in opponents]}\n"
          f"  games are saved to {args.save}\n  results log: {log_path}\n"
          f"  send back: the page's 'Download all results' button, or {url}/download\n  Ctrl+C to stop")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            proc.stdin.write('{"cmd":"quit"}\n')
            proc.stdin.flush()
        except Exception:
            pass
        proc.terminate()


if __name__ == "__main__":
    main()
