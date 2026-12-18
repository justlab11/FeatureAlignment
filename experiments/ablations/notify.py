"""
Discord pings for long runs (a convenience for iterating; not part of the project proper).

The webhook URL comes from the DISCORD_WEBHOOK environment variable, else from configs/bot.yaml (any string value starting with
http in that file). It is never printed or logged. With no URL, or on any network error, everything here silently does nothing, so
it can never break a run.

    python experiments/ablations/notify.py send "text"
    python experiments/ablations/notify.py run NAME [--every 3600] -- <command ...>
        runs the command, sends a heartbeat every --every seconds (0 = none), and when it ends sends ok / FAILED, the elapsed time and
        the last line of output; the exit code is the command's own
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BOT = os.path.join(ROOT, "configs", "bot.yaml")


def _find_url(node):
    if isinstance(node, str):
        return node if node.startswith("http") else None
    for v in (node.values() if isinstance(node, dict) else node if isinstance(node, list) else []):
        found = _find_url(v)
        if found:
            return found
    return None


def webhook():
    url = os.environ.get("DISCORD_WEBHOOK")
    if url:
        return url
    try:
        import yaml
        with open(BOT) as f:
            return _find_url(yaml.safe_load(f))
    except Exception:
        return None


def send(text):
    """Post a message (cut to Discord's 2000 characters). Returns True if it was delivered."""
    url = webhook()
    if not url:
        return False
    try:
        req = urllib.request.Request(url, data=json.dumps({"content": str(text)[:1990]}).encode(),
                                     headers={"Content-Type": "application/json", "User-Agent": "run-notifier"})
        urllib.request.urlopen(req, timeout=5).close()
        return True
    except Exception:
        return False


def _fmt(seconds):
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h{rem // 60:02d}m"


def run(name, every, command):
    host = os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")
    start, last = time.time(), [""]
    send(f"started: {name} ({host})")
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    done = threading.Event()

    def beat():
        while every and not done.wait(every):
            send(f"still running: {name}, {_fmt(time.time() - start)} in. last output: {last[0][:300]}")

    threading.Thread(target=beat, daemon=True).start()
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if line.strip():
            last[0] = line.strip()
    code = proc.wait()
    done.set()
    send(f"{'ok' if code == 0 else 'FAILED (exit ' + str(code) + ')'}: {name}, {_fmt(time.time() - start)}. last output: {last[0][:500]}")
    return code


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["send"] and len(args) > 1:
        print("sent" if send(" ".join(args[1:])) else "not sent (no webhook, or the request failed)")
    elif args[:1] == ["run"] and "--" in args:
        i = args.index("--")
        opts = args[1:i]
        every = int(opts[opts.index("--every") + 1]) if "--every" in opts else 3600
        name = [o for k, o in enumerate(opts) if o != "--every" and (k == 0 or opts[k - 1] != "--every")][0]
        sys.exit(run(name, every, args[i + 1:]))
    else:
        print(__doc__)
