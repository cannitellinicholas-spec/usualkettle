#!/usr/bin/env bash
set -euo pipefail

# Live dual-process Mode A E2E test harness for UsualKettle (llama-server + kettle-coopd).
# Uses /usr/bin/python3 (stdlib only) to avoid Homebrew python3 hangs on macOS.
#
# Modes:
#   --mode harness  (default): runs compiled dual-process C++20 test_kettle_coop_e2e + kettle-coopd
#   --mode server   : launches patched llama-server on STAGING port (default 18099, NEVER 18081)
#                     + standalone kettle-coopd, runs JSON+Python SSE streams, mid-stream SIGKILL,
#                     and clean daemon restart/reconnection.

MODE="harness"
BUILD_DIR="./build"
LLAMA_SERVER=""
MODEL_GGUF=""
PORT="18099"
SHM_NAME="/ktl_live_$$"
PIN_CPU=""
ENFORCE_FLAG=""
PY_BIN="/usr/bin/python3"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)         MODE="$2"; shift 2 ;;
        --build-dir)    BUILD_DIR="$2"; shift 2 ;;
        --llama-server) LLAMA_SERVER="$2"; shift 2 ;;
        --model)        MODEL_GGUF="$2"; shift 2 ;;
        --port)         PORT="$2"; shift 2 ;;
        --shm)          SHM_NAME="$2"; shift 2 ;;
        --pin-cpu)      PIN_CPU="$2"; shift 2 ;;
        --enforce)      ENFORCE_FLAG="--kettle-coop-enforce"; shift ;;
        *)              echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ "$PORT" == "18081" ]]; then
    echo "REFUSING to run E2E test on production GPU port 18081. Use a staging port (e.g. 18099)." >&2
    exit 1
fi

COOPD_BIN="${BUILD_DIR}/kettle-coopd"
E2E_BIN="${BUILD_DIR}/test_kettle_coop_e2e"

if [[ "$MODE" == "harness" ]]; then
    if [[ ! -x "$COOPD_BIN" || ! -x "$E2E_BIN" ]]; then
        echo "[e2e] Building kettle-coopd and test_kettle_coop_e2e in ${BUILD_DIR}..."
        cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
        cmake --build "$BUILD_DIR" --target kettle-coopd test_kettle_coop_e2e -j 4
    fi
    exec "$E2E_BIN" "$COOPD_BIN"
fi

if [[ "$MODE" != "server" ]]; then
    echo "Unknown --mode '$MODE' (expected harness or server)" >&2
    exit 2
fi

if [[ -z "$LLAMA_SERVER" || ! -x "$LLAMA_SERVER" ]]; then
    echo "ERROR: --llama-server <path> is required in --mode server" >&2
    exit 2
fi
if [[ -z "$MODEL_GGUF" || ! -f "$MODEL_GGUF" ]]; then
    echo "ERROR: --model <path.gguf> is required in --mode server" >&2
    exit 2
fi
if [[ ! -x "$COOPD_BIN" ]]; then
    echo "ERROR: kettle-coopd not found at $COOPD_BIN (build first)" >&2
    exit 2
fi

TMPDIR_E2E="$(mktemp -d /tmp/kettle_coop_e2e.XXXXXX)"
SERVER_PID=""
COOPD_PID=""

cleanup() {
    set +e
    [[ -n "$COOPD_PID" ]]  && kill -TERM "$COOPD_PID" 2>/dev/null || true
    [[ -n "$SERVER_PID" ]] && kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$COOPD_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    rm -rf "$TMPDIR_E2E"
}
trap cleanup EXIT INT TERM

echo "[e2e] Launching staging llama-server on :${PORT} with --kettle-coop-shm ${SHM_NAME}"
"$LLAMA_SERVER" \
    --model "$MODEL_GGUF" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --ctx-size 2048 \
    --n-predict 96 \
    --kettle-coop-shm "$SHM_NAME" \
    --kettle-coop-hb-ms 50 \
    $ENFORCE_FLAG \
    >"${TMPDIR_E2E}/server.log" 2>&1 &
SERVER_PID=$!

# Wait for /health
"$PY_BIN" - "$PORT" <<'PY'
import sys, time, urllib.request, json
port = sys.argv[1]
deadline = time.monotonic() + 60.0
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                sys.exit(0)
    except Exception:
        pass
    time.sleep(0.25)
sys.stderr.write("ERROR: staging llama-server did not become healthy\n")
sys.exit(1)
PY

start_coopd() {
    local logfile="$1"
    local pin_args=()
    [[ -n "$PIN_CPU" ]] && pin_args=(--pin-cpu "$PIN_CPU")
    "$COOPD_BIN" \
        --shm "$SHM_NAME" \
        --gguf "$MODEL_GGUF" \
        --mode auto \
        --hb-interval-ms 10 \
        --stats-interval-ms 250 \
        "${pin_args[@]}" \
        >"$logfile" 2>&1 &
    COOPD_PID=$!
    for _ in $(seq 1 40); do
        if grep -q "attached shm=" "$logfile" 2>/dev/null; then
            return 0
        fi
        sleep 0.1
    done
    echo "ERROR: kettle-coopd failed to attach" >&2
    cat "$logfile" >&2
    exit 1
}

echo "[e2e] (a) Starting kettle-coopd #1 and verifying live handshake..."
start_coopd "${TMPDIR_E2E}/coopd1.log"
COOPD_PID1="$COOPD_PID"
echo "[e2e]     kettle-coopd #1 attached (pid=${COOPD_PID1})"

echo "[e2e] (b) Streaming JSON + Python grammar requests and verifying < 50 us p99..."
"$PY_BIN" - "$PORT" <<'PY'
import sys, json, urllib.request

port = sys.argv[1]
prompts = [
    ("json", '{"tool": "read_file", "args": {"file_path": "src/coop/syntax_verifier.cpp", "mode": "', 48),
    ("python", "def compute_prefix_sum(values):\n    total = 0\n    out = []\n    for v in values:\n        ", 48),
]
for label, prompt, max_tok in prompts:
    body = json.dumps({
        "prompt": prompt,
        "n_predict": max_tok,
        "temperature": 0.0,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        assert resp.status == 200, f"{label} HTTP {resp.status}"
        data = json.loads(resp.read())
        assert data.get("tokens_predicted", 0) > 0, f"{label} zero tokens"
        print(f"[e2e]     {label} completion ok: tokens={data['tokens_predicted']}")
PY

sleep 0.35
"$PY_BIN" - "${TMPDIR_E2E}/coopd1.log" <<'PY'
import sys, re
txt = open(sys.argv[1]).read()
matches = re.findall(r"epochs=(\d+).*verify_p99_us=([0-9.]+)", txt)
assert matches, f"No telemetry lines in coopd1.log:\n{txt}"
epochs, p99 = int(matches[-1][0]), float(matches[-1][1])
print(f"[e2e]     [PASS] (a)+(b) epochs={epochs}, verify_p99_us={p99:.2f} us")
assert epochs > 10, f"Expected > 10 epochs, got {epochs}"
assert p99 < 50.0, f"FALSIFIED: verify_p99_us={p99} >= 50.0 us"
PY

echo "[e2e] (c) Streaming SSE request and firing SIGKILL at kettle-coopd #1 (pid=${COOPD_PID1}) mid-stream..."
"$PY_BIN" - "$PORT" "$COOPD_PID1" <<'PY'
import sys, os, signal, time, json, urllib.request

port = sys.argv[1]
coopd_pid = int(sys.argv[2])
body = json.dumps({
    "prompt": "Write a concise Python function implementing binary search with edge-case checks:\n\ndef binary_search(arr, target):\n",
    "n_predict": 96,
    "temperature": 0.0,
    "stream": True,
}).encode("utf-8")
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/completion",
    data=body,
    headers={"Content-Type": "application/json"},
)

itls_ms = []
t_prev = None
killed = False
tok_cnt = 0

with urllib.request.urlopen(req, timeout=90) as resp:
    assert resp.status == 200
    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload:
            continue
        now = time.monotonic()
        if t_prev is not None:
            itls_ms.append((now - t_prev) * 1000.0)
        t_prev = now
        tok_cnt += 1
        if tok_cnt == 15 and not killed:
            os.kill(coopd_pid, signal.SIGKILL)
            killed = True
        ev = json.loads(payload)
        if ev.get("stop"):
            break

assert killed, f"Stream ended before token 15 (tok_cnt={tok_cnt})"
assert tok_cnt >= 20, f"Stream aborted early after SIGKILL (tok_cnt={tok_cnt})"
pre = sorted(itls_ms[:12])
post = sorted(itls_ms[14:])
pre_p50 = pre[len(pre)//2] if pre else 1.0
post_max = max(post) if post else 0.0
# Verify zero hang/stall spike (> max(500 ms, 8x baseline ITL))
stall_limit = max(500.0, pre_p50 * 8.0)
print(f"[e2e]     [PASS] (c) SIGKILL mid-stream survived: tok_cnt={tok_cnt}, pre_p50={pre_p50:.1f}ms, post_max={post_max:.1f}ms")
assert post_max < stall_limit, f"Stall spike detected after SIGKILL: {post_max:.1f}ms >= {stall_limit:.1f}ms"
PY
wait "$COOPD_PID1" 2>/dev/null || true
COOPD_PID=""

kill -0 "$SERVER_PID" || { echo "ERROR: llama-server crashed after SIGKILL!" >&2; exit 1; }

echo "[e2e] (d) Restarting kettle-coopd #2 against same live llama-server (pid=${SERVER_PID})..."
start_coopd "${TMPDIR_E2E}/coopd2.log"
COOPD_PID2="$COOPD_PID"
if [[ "$COOPD_PID2" == "$COOPD_PID1" ]]; then
    echo "WARNING: OS reused PID (rare)" >&2
fi

"$PY_BIN" - "$PORT" <<'PY'
import sys, json, urllib.request
port = sys.argv[1]
body = json.dumps({
    "prompt": '{"tool": "grep_search", "args": {"file_path": "include/kettle/coop_ring.hpp", "mode": "',
    "n_predict": 40,
    "temperature": 0.0,
    "stream": False,
}).encode("utf-8")
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/completion",
    data=body,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=60) as resp:
    assert resp.status == 200
    data = json.loads(resp.read())
    assert data.get("tokens_predicted", 0) > 0
PY

sleep 0.35
"$PY_BIN" - "${TMPDIR_E2E}/coopd2.log" <<'PY'
import sys, re
txt = open(sys.argv[1]).read()
matches = re.findall(r"epochs=(\d+).*verify_p99_us=([0-9.]+)", txt)
assert matches, f"No telemetry lines in coopd2.log:\n{txt}"
epochs, p99 = int(matches[-1][0]), float(matches[-1][1])
print(f"[e2e]     [PASS] (d) Reconnected cleanly: epochs={epochs}, verify_p99_us={p99:.2f} us")
assert epochs > 5, f"Reconnected daemon did not receive epochs ({epochs})"
assert p99 < 50.0, f"FALSIFIED after reconnect: verify_p99_us={p99} >= 50.0 us"
PY

echo "[e2e] Stopping staging llama-server cleanly to verify torn=0 in server shutdown log..."
kill -TERM "$SERVER_PID"
wait "$SERVER_PID" 2>/dev/null || true
SERVER_PID=""
grep "kettle-coop shutdown:" "${TMPDIR_E2E}/server.log" || true
"$PY_BIN" - "${TMPDIR_E2E}/server.log" <<'PY'
import sys, re
txt = open(sys.argv[1]).read()
m = re.search(r"kettle-coop shutdown:.*hook_b=(\d+).*hits=(\d+).*torn=(\d+)", txt)
assert m, f"Missing kettle-coop shutdown summary in server.log"
hb, hits, torn = map(int, m.groups())
print(f"[e2e]     server stats: hook_b={hb}, hook_a_hits={hits}, torn={torn}")
assert hb > 0 and hits > 0 and torn == 0, f"Bad server stats: {m.group(0)}"
PY

echo "ALL LIVE SERVER + KETTLE-COOPD E2E CHECKS (a)-(d) PASSED"
