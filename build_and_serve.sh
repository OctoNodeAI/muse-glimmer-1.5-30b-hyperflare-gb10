#!/usr/bin/env bash
set -euo pipefail
umask 077

export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"

recipe_url=https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git
recipe_revision=2bbdfb347d726d26f37083049ef38ed71ca7cbae
flare_version=v0.8.0
ignition_revision=73a95ac8c240535f869a648079dcdf17b6620189
flashinfer_revision=5d81c9e41ce3833c0595c03ccec34284ab152c31
flare_sha=9d862689009e7e6e60942f734ea4f3d4123cadeedc5d33c2795777a3c617d50e

target=meta-models/Muse-Glimmer-1.5-30B-NVFP4
target_revision=10be8b0abc62ea899ac715f7d9ad29517b203604
assistant=${target}-assistant
assistant_revision=29586efd3008f8df8f0c6fd573ec283e3cd85e43
recipe_model=muse-glimmer-1.5-30b-nvfp4

root=${WORK_ROOT:-"$PWD/work"}
hub=${HF_HUB_CACHE:-"$HOME/.cache/huggingface/hub"}
recipes=${RECIPES_DIR:-"$root/recipes"}
local_flare="$root/bin/flare"
ignition="$recipes/.venv/bin/ignition"
hf="$recipes/.venv/bin/hf"
bind_host=${BIND_HOST:-127.0.0.1}
bind_port=${BIND_PORT:-8006}
served_alias=${SERVED_MODEL_NAME:-muse-glimmer-1.5-30b}
prefix_disk_limit=${PREFIX_CACHE_DISK_LIMIT:-64G}

target_dir="$hub/models--${target/\//--}/snapshots/$target_revision"
assistant_dir="$hub/models--${assistant/\//--}/snapshots/$assistant_revision"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

fail() { printf '%s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'USAGE'
Usage:
  ./build_and_serve.sh prepare
  ./build_and_serve.sh download
  ./build_and_serve.sh check
  ./build_and_serve.sh export fp8-k15-c6-1m|fp8-k7-c6-1m|bf16-k15-c6-1m
  ./build_and_serve.sh plan   fp8-k15-c6-1m|fp8-k7-c6-1m|bf16-k15-c6-1m MEMORY
  ./build_and_serve.sh serve  fp8-k15-c6-1m|fp8-k7-c6-1m|bf16-k15-c6-1m MEMORY
  ./build_and_serve.sh smoke

Environment overrides:
  WORK_ROOT, HF_HUB_CACHE, RECIPES_DIR, BIND_HOST, BIND_PORT,
  SERVED_MODEL_NAME, PREFIX_CACHE_DISK_LIMIT, ACCEPT_LOCAL=1
USAGE
}

require_host() {
  [[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] ||
    fail "This script targets Linux ARM64 (NVIDIA GB10 / SM121)."
}

resolve_flare() {
  local want="${flare_version#v}"
  if [[ -x /usr/bin/flare ]] && [[ " $(/usr/bin/flare --version 2>/dev/null || true) " == *" $want "* ]]; then
    flare=/usr/bin/flare
  elif [[ -x "$local_flare" ]]; then
    flare="$local_flare"
  else
    fail "Flare $flare_version not found. Install it or run './build_and_serve.sh prepare'."
  fi
}

prepare() {
  command -v uv >/dev/null || fail "uv is required."
  mkdir -p "$root/bin"
  if [[ ! -e $recipes ]]; then
    git init "$recipes"
  fi
  if ! git -C "$recipes" cat-file -e "$recipe_revision^{commit}" 2>/dev/null; then
    git -C "$recipes" fetch --depth 1 "$recipe_url" "$recipe_revision"
  fi
  if [[ $(git -C "$recipes" rev-parse --verify HEAD 2>/dev/null || true) != "$recipe_revision" ]]; then
    git -C "$recipes" switch --detach "$recipe_revision"
  fi

  python3 - "$recipes/pyproject.toml" "$ignition_revision" "$flashinfer_revision" <<'PY'
from pathlib import Path
import subprocess, sys

path = Path(sys.argv[1])
source = subprocess.check_output(
    ["git", "-C", str(path.parent), "show", "HEAD:pyproject.toml"], text=True
)
pinned = source
for repo, revision in zip(("NVIDIA/hyperflare-inference", "local-inference-lab/flashinfer"), sys.argv[2:]):
    old = f'https://github.com/{repo}.git", branch = "main"'
    if pinned.count(old) != 1:
        sys.exit(f"Unexpected upstream source declaration: {repo}")
    pinned = pinned.replace(old, f'https://github.com/{repo}.git", rev = "{revision}"')

override = f'    "flashinfer-python @ git+https://github.com/local-inference-lab/flashinfer.git@{sys.argv[3]}",'
pinned_override = pinned.replace("override-dependencies = [", "override-dependencies = [\n" + override, 1)
if path.read_text() not in (source, pinned, pinned_override):
    sys.exit(f"Unexpected edits in {path}")
if path.read_text() != pinned_override:
    path.write_text(pinned_override)
PY

  local py_ver=${PYTHON_BIN:-3.12}
  (cd "$recipes" && uv lock --python "$py_ver" && uv sync --locked --python "$py_ver")
  local want="${flare_version#v}"
  if [[ ! -x "$local_flare" ]] || [[ " $("$local_flare" --version 2>/dev/null || true) " != *" $want "* ]]; then
    (
      temp=$(mktemp -d "$root/bin/.flare.XXXXXX")
      trap 'rm -rf -- "$temp"' EXIT
      curl -fL --retry 3 -o "$temp/flare.tgz" \
        "https://github.com/NVIDIA/hyperflare-inference/releases/download/$flare_version/flare-linux-arm64.tgz"
      printf '%s  %s\n' "$flare_sha" "$temp/flare.tgz" | sha256sum -c -
      tar -xzf "$temp/flare.tgz" -C "$temp"
      binary=$(find "$temp" -type f -name flare -print -quit)
      install -m 0755 "$binary" "$local_flare"
    )
  fi
  check_cli
}

check_cli() {
  resolve_flare
  [[ -x $ignition ]] || fail "Run './build_and_serve.sh prepare' first."
  pkg-config --exists liburing || fail "Missing liburing-dev."
  command -v nvcc >/dev/null || fail "nvcc not found in PATH."
  printf 'flare: OK (%s)\n' "$("$flare" --version)"
  printf 'nvcc: OK (%s)\n' "$(nvcc --version | tail -n 1)"
  printf 'recipe: OK (%s)\n' "$(git -C "$recipes" rev-parse HEAD)"
}

check_weights() {
  python3 - "$target_dir" "$assistant_dir" <<'PY'
import hashlib, json, sys
from pathlib import Path

target, assistant = map(Path, sys.argv[1:3])
expected = (
    {
        "model-00001-of-00005.safetensors": "577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc",
        "model-00002-of-00005.safetensors": "902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d",
        "model-00003-of-00005.safetensors": "e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd",
        "model-00004-of-00005.safetensors": "8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b",
        "model-00005-of-00005.safetensors": "331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b",
    },
    {"model.safetensors": "afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe"},
)
for snapshot, checksums in zip((target, assistant), expected):
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    files = sorted(set(index["weight_map"].values()))
    if set(files) != checksums.keys():
        sys.exit(f"Unexpected checkpoint shards: {snapshot}")
    for name in files:
        path = snapshot / name
        digest = hashlib.sha256()
        with path.open("rb") as shard:
            for chunk in iter(lambda: shard.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != checksums[name]:
            sys.exit(f"SHA-256 mismatch: {path}")
    print(f"weights: OK ({snapshot.name}, {len(files)} shard(s))", flush=True)
PY
}

download_weights() {
  local hf_bin="$hf"
  [[ -x "$hf_bin" ]] || hf_bin=$(command -v hf || true)
  [[ -n "$hf_bin" ]] || fail "hf CLI not found."
  HF_HUB_OFFLINE=0 "$hf_bin" download "$target" --revision "$target_revision" --cache-dir "$hub"
  HF_HUB_OFFLINE=0 "$hf_bin" download "$assistant" --revision "$assistant_revision" --cache-dir "$hub"
  check_weights
}

select_profile() {
  concurrency=6
  prefill_chunk=2048
  kv_limit="6291456"
  case "$1" in
    fp8-k15-c6-1m)  kv_dtype=fp8;  draft_tokens=15 ;;
    fp8-k7-c6-1m)   kv_dtype=fp8;  draft_tokens=7 ;;
    bf16-k15-c6-1m) kv_dtype=bf16; draft_tokens=15; kv_limit="3145728" ;;
    *) fail "Unknown profile: $1" ;;
  esac
  profile="$root/$1"
  config="$profile/config.toml"
}

export_core() {
  check_cli
  check_weights
  mkdir -p "$profile"/{cores,kernels,staging,prefix}
  python3 - "$profile" "$hub" "$prefix_disk_limit" > "$config" <<'PY'
import json, sys
from pathlib import Path
profile, hub = map(Path, sys.argv[1:3])
disk_limit = sys.argv[3]
print('[server]\nadvertise = false\n\n[paths]')
for k, p in (("hub_cache", hub), ("core_cache", profile / "cores"),
             ("kernel_cache", profile / "kernels"), ("export_staging", profile / "staging"),
             ("prefix_cache", profile / "prefix")):
    print(f"{k} = {json.dumps(str(p))}")
print(f'\n[prefix_cache]\nmemory = "0"\ndisk_limit = {json.dumps(disk_limit)}')
PY
  local log
  log=$(mktemp "$profile/export.XXXXXX.log")
  HF_HUB_CACHE="$hub" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
    PATH="$recipes/.venv/bin:$PATH" \
    "$ignition" export "$recipe_model" --config "$config" --gpus 0 \
    --max-concurrency "$concurrency" --prefill-chunk-size "$prefill_chunk" \
    --kv-cache-dtype "$kv_dtype" \
    --speculative-method dflash2 --mtp-draft-tokens "$draft_tokens" 2>&1 | tee "$log"
  local entry
  entry=$(sed -n 's/^Exported cache entry: //p' "$log" | tail -n 1)
  [[ -f "$entry/model.safetensors" ]] || fail "Could not find exported core in $log."
  printf '%s\n' "$entry" > "$profile/core.path"
}

run_core() {
  local action=$1 memory=$2 core
  resolve_flare
  IFS= read -r core < "$profile/core.path"
  local args=(
    "$action" "$core" --config "$config" --gpus 0
    --host "$bind_host" --port "$bind_port" --no-advertise
    --served-model-name "$served_alias"
    --max-concurrency "$concurrency" --memory-limit "$memory"
    --kv-cache-limit "$kv_limit"
    --prefix-cache-disk "$profile/prefix" --prefix-cache-disk-limit "$prefix_disk_limit"
    --verify-weights --publisher-keys "$profile/development-publisher.json"
    --trust-store "$profile/trust.toml"
  )
  if [[ $action == run && ${ACCEPT_LOCAL:-0} == 1 && ! -f $profile/trust.toml ]]; then
    local fp
    fp=$("$flare" inspect "$core" --config "$config" --json \
      --publisher-keys "$profile/development-publisher.json" |
      python3 -c 'import json,sys; print(json.load(sys.stdin)["core"]["publisher"]["fingerprint"])')
    args+=(--dangerously-approve-key "$fp" --dangerously-accept-publisher local-development)
  fi
  CUDA_VISIBLE_DEVICES=0 exec "$flare" "${args[@]}"
}

case "${1:-help}" in
  help|-h|--help) usage ;;
  prepare)  require_host; prepare ;;
  download) require_host; download_weights ;;
  check)    require_host; check_cli; check_weights ;;
  export)   require_host; select_profile "$2"; export_core ;;
  plan)     require_host; select_profile "$2"; run_core plan "$3" ;;
  serve)    require_host; select_profile "$2"; run_core run "$3" ;;
  smoke)    python3 "$script_dir/smoke.py" "http://$bind_host:$bind_port" "$served_alias" ;;
  *) usage >&2; exit 2 ;;
esac
