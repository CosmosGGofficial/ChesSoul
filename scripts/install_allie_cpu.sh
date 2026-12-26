#!/usr/bin/env bash
set -euo pipefail

# Reproducible zero-CUDA CPU installer for Allie 2.2 (y0mingzhang/allie) +
# native Rust int8 engine (rust/allie-fast, INTERFACE=5) into ChesSoul's .venv.
# Strictly preserves CPU-only PyTorch and verifies cached yimingzhang/allie-2.2
# weights plus warm single-threaded CPU inference latency (<80 ms/move).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PYTHON="${VENV_PYTHON:-${REPO_ROOT}/.venv/bin/python}"
ALLIE_GIT_URL="${ALLIE_GIT_URL:-git+https://github.com/y0mingzhang/allie.git}"
ALLIE_REPO_ID="${ALLIE_REPO_ID:-yimingzhang/allie-2.2}"
FORCE_REINSTALL="${FORCE_REINSTALL:-0}"
MAX_WARM_LATENCY_MS="${MAX_WARM_LATENCY_MS:-80}"

export PATH="/opt/cargo/bin:${HOME}/.cargo/bin:/opt/pipx/bin:${HOME}/.local/bin:${PATH}"
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"

echo "[install_allie_cpu] Repo root: ${REPO_ROOT}"
echo "[install_allie_cpu] Target Python: ${VENV_PYTHON}"

if [[ ! -x "${VENV_PYTHON}" ]]; then
  echo "[install_allie_cpu] ERROR: Python executable not found at ${VENV_PYTHON}" >&2
  exit 1
fi
for bin in uv rustc cargo; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    echo "[install_allie_cpu] ERROR: Required tool '${bin}' not found on PATH=${PATH}" >&2
    exit 1
  fi
done

# rust/allie-fast requires x86-64-v3 (AVX2 + FMA) on x86_64 CPUs.
if [[ "$(uname -m)" == "x86_64" && -r /proc/cpuinfo ]]; then
  if ! grep -m1 -E '^flags[[:space:]]*:' /proc/cpuinfo | grep -q '\bavx2\b'; then
    echo "[install_allie_cpu] ERROR: CPU lacks AVX2 required by rust/allie-fast" >&2
    exit 1
  fi
  if ! grep -m1 -E '^flags[[:space:]]*:' /proc/cpuinfo | grep -q '\bfma\b'; then
    echo "[install_allie_cpu] ERROR: CPU lacks FMA required by rust/allie-fast" >&2
    exit 1
  fi
fi

# 1. Verify CPU-only PyTorch BEFORE making any package changes.
TORCH_BEFORE="$("${VENV_PYTHON}" -c '
import importlib.metadata as md, torch
ver = torch.__version__
assert not torch.cuda.is_available(), f"Expected CPU torch, cuda available ({ver})"
assert "+cu" not in ver, f"Expected CPU torch, got CUDA build {ver}"
bad = sorted({
    d.metadata["Name"]
    for d in md.distributions()
    if (d.metadata["Name"] or "").lower().startswith(("nvidia-", "triton", "cupy"))
    or "cuda" in (d.metadata["Name"] or "").lower()
})
assert not bad, f"Unexpected CUDA/GPU packages before install: {bad}"
print(ver)
')"
echo "[install_allie_cpu] Verified CPU torch before install: ${TORCH_BEFORE}"

# 2. Install lightweight Allie runtime dependencies (no torch/CUDA touched).
echo "[install_allie_cpu] Ensuring huggingface_hub, safetensors, zstandard..."
uv pip install --python "${VENV_PYTHON}" \
  "huggingface_hub>=0.24" "safetensors>=0.4" "zstandard>=0.22"

# 3. Install pure-Python `allie` with --no-deps to bypass upstream GPU torch pin.
if [[ "${FORCE_REINSTALL}" == "1" ]] || ! "${VENV_PYTHON}" -c "import allie.lichess.api" >/dev/null 2>&1; then
  REINSTALL_FLAG=()
  if [[ "${FORCE_REINSTALL}" == "1" ]]; then
    REINSTALL_FLAG=(--reinstall)
  fi
  echo "[install_allie_cpu] Installing allie (--no-deps) from ${ALLIE_GIT_URL}..."
  uv pip install --python "${VENV_PYTHON}" --no-deps "${REINSTALL_FLAG[@]}" \
    "allie @ ${ALLIE_GIT_URL}"
else
  echo "[install_allie_cpu] allie already installed (set FORCE_REINSTALL=1 to reinstall)"
fi

# 4. Build and install native Rust `allie-fast` (INTERFACE == 5) with --no-deps.
if [[ "${FORCE_REINSTALL}" == "1" ]] || ! "${VENV_PYTHON}" -c "import allie_fast; assert getattr(allie_fast, 'INTERFACE', None) == 5" >/dev/null 2>&1; then
  REINSTALL_FLAG=()
  if [[ "${FORCE_REINSTALL}" == "1" ]]; then
    REINSTALL_FLAG=(--reinstall)
  fi
  echo "[install_allie_cpu] Building & installing rust/allie-fast (--no-deps)..."
  uv pip install --python "${VENV_PYTHON}" --no-deps "${REINSTALL_FLAG[@]}" \
    "allie-fast @ ${ALLIE_GIT_URL}#subdirectory=rust/allie-fast"
else
  echo "[install_allie_cpu] allie-fast (INTERFACE=5) already installed (set FORCE_REINSTALL=1 to rebuild)"
fi

# 5. Strictly verify CPU PyTorch is unchanged and zero CUDA packages entered .venv.
"${VENV_PYTHON}" - "${TORCH_BEFORE}" <<'PY'
import importlib.metadata as md
import sys
import torch

expected = sys.argv[1]
actual = torch.__version__
assert actual == expected, f"torch version changed! before={expected} after={actual}"
assert not torch.cuda.is_available(), f"CUDA unexpectedly enabled ({actual})"
assert "+cu" not in actual, f"CUDA torch installed: {actual}"
bad = sorted({
    d.metadata["Name"]
    for d in md.distributions()
    if (d.metadata["Name"] or "").lower().startswith(("nvidia-", "triton", "cupy"))
    or "cuda" in (d.metadata["Name"] or "").lower()
})
assert not bad, f"Unexpected CUDA/GPU packages after install: {bad}"
print(f"[install_allie_cpu] CPU torch preserved: {actual} (zero CUDA packages)")
PY

# 6. Verify HF weight cache (yimingzhang/allie-2.2), INTERFACE == 5, RSS & warm latency.
"${VENV_PYTHON}" - "${ALLIE_REPO_ID}" "${MAX_WARM_LATENCY_MS}" <<'PY'
import resource
import statistics
import sys
import time
from pathlib import Path

import allie
import allie_fast
from allie.lichess.api import Allie
from allie.lichess.engine import Engine, resolve

repo_id = sys.argv[1]
max_warm_ms = float(sys.argv[2])

assert getattr(allie_fast, "INTERFACE", None) == 5, (
    f"Expected allie_fast.INTERFACE == 5, got {getattr(allie_fast, 'INTERFACE', None)}"
)

home = resolve(repo_id)
for fname, min_bytes in (
    ("model.safetensors", 500_000_000),
    ("look.safetensors", 50_000_000),
    ("strength.json", 1_000),
):
    fpath = Path(home) / fname
    assert fpath.is_file(), f"Missing cached weight file: {fpath}"
    sz = fpath.stat().st_size
    assert sz >= min_bytes, f"Unexpected small weight file {fpath}: {sz} bytes"
    print(f"[install_allie_cpu] Cached {fname}: {sz / (1024 * 1024):.1f} MiB ({fpath})")

# Warm latency smoke check with threads=1, spin=0.0, look=None (zero spin-barrier contention).
t_load = time.perf_counter()
net = allie_fast.Engine(str(Path(home) / "model.safetensors"), look=None, threads=1, spin=0.0)
model = Allie(Engine(net, constants=None))
load_s = time.perf_counter() - t_load

moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"]
clocks = [180.0, 180.0, 178.0, 179.0, 176.0, 177.0, 174.0, 175.0]
warm_ms = []
last_out = None
for k in range(1, len(moves) + 1):
    t0 = time.perf_counter()
    last_out = model.analyze(
        moves=moves[:k],
        white_elo=3200,
        black_elo=3100,
        time_control="180+0",
        clocks=clocks[:k],
        search=0,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if k >= 3:
        warm_ms.append(dt_ms)

assert last_out is not None and len(last_out["moves"]) > 0
assert abs(sum(last_out["moves"].values()) - 1.0) < 1e-4
assert last_out["think_time"] is not None and last_out["think_time"] >= 0.0

med_ms = statistics.median(warm_ms)
mean_ms = statistics.mean(warm_ms)
peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
top_move, top_prob = next(iter(last_out["moves"].items()))
print(
    f"[install_allie_cpu] Verified allie_fast INTERFACE={allie_fast.INTERFACE} "
    f"(threads=1, spin=0.0): load={load_s:.2f}s, warm_med={med_ms:.1f}ms, "
    f"warm_mean={mean_ms:.1f}ms, peak_rss={peak_rss_mib:.1f} MiB, "
    f"top_move={top_move} ({top_prob:.3f}), think={last_out['think_time']:.2f}s"
)
assert med_ms < max_warm_ms, (
    f"Warm median latency {med_ms:.1f} ms exceeded threshold {max_warm_ms:.1f} ms"
)
PY
