#!/bin/bash
# Session hyperflare-tiers-20261221 (2026-12-21): session hyperflare-20261221's launch helpers with the KV cache tiers
# changed to match White Whale's production tiers (~/llm/models/white-whale.yml: live KV swap 48 GiB RAM + 128 GiB disk,
# prefix cache 6 GiB RAM + 64 GiB disk, both disk tiers on /home; 54 GiB RAM + 192 GiB disk in all):
#   - --prefix-cache-memory 54G (the card had 12G): all of White Whale's RAM tiers. Binary units: flare reports it as
#     47.5 GiB of checkpoint slots + 6.8 GiB prepared-input limit (12G was 10.5 + 1.5);
#   - --prefix-cache-disk /prefix --prefix-cache-disk-limit 192G: HF_PREFIX_DIR on /home (PCIe 5 NVMe), emptied before
#     every boot (a fresh tier per boot, as the White Whale harness does); Hyperflare has no disk tier for live KV, so
#     White Whale's two disk tiers (128 + 64 GiB) go to its one prefix disk tier;
#   - --kv-cache-extend NOT passed (as on the card; HF_KV_EXTEND only for the smoke variants): the card's boot keeps
#     7.08M KV tokens in VRAM and no host KV pages. Any explicit value (auto, 21.5M, 39.3M tokens) moved KV into host
#     VMM and shrank the VRAM KV to 3.5M / 0.13M tokens (smokes S1 - S3; 0.13M: a cold 401k essay prefilled at half
#     speed, decode 141 tok/s): no host-RAM live-KV tier comparable to White Whale's swap RAM tier on this core;
#   - no lossless KV compression (White Whale has none).
# Everything else is the card configuration below, unchanged. Session hyperflare-20261221's header follows.
# Session hyperflare-20261221: Hyperflare (NVIDIA hyperflare-inference, `flare` runtime) launch helpers, sourced by
# cmp/final.sh and matrix.sh after lib.sh (load_key, ww_curl, stop_production must exist).
# The launch is the model card's "TP=2 Recommended (2x 96 GB)" command
# (https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE/raw/gb202/README.md,
# card revision be569936), with these changes only:
#   - the image pinned by digest instead of --pull=always (same tag, 0.7.5-lil-dcp);
#   - the core from the local download (`hf download --revision gb202`) mounted read-only at /models, instead of the
#     runtime's own download (`run <repo> --revision gb202 --filename model.safetensors`);
#   - host GPUs 1,2 (the inference cards; never GPU 0), seen in the container as 0,1 (`--gpus 0,1` as on the card);
#   - port 8001 on 127.0.0.1 only (the harness port), bearer auth via --api-key-file (the harness key, from a 0600
#     file outside the repository), --served-model-name "DeepSeek V4.1 Flash" (the harness model id), --no-advertise
#     (mDNS cannot cross the bridge);
#   - --bypass-performance-check: flare refuses TP>1 on this host otherwise; its PCIe preflight (flare-doctor.txt) wants
#     NVIDIA module options this workstation does not set (EnablePCIERelaxedOrderingMode=1, EnableResizableBar=1,
#     RegistryDwords ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1). Changing them needs a
#     driver reload under production, so White Whale and vLLM ran without them and so does Hyperflare; GPU 1 <-> 2
#     peer reads report OK (nvidia-smi topo -p2p r), IOMMU is off;
#   - the container runs as the invoking user with HOME=/home/flare on a bind-mounted directory (trust store,
#     scheduler cost cache), so the key file and the core stay owner-only; publisher trust: the core's publisher.json
#     (identical to the repository's main-branch file), accepted unattended for the namespace and the fingerprint
#     the session recorded (FLARE_FPR).
HF_IMAGE=${HF_IMAGE:-ghcr.io/local-inference-lab/flare@sha256:ee4857382a787d81b6e8e21f258553b0a5de4b5c2bd52552bfaf0aac5bda21eb}
HF_CORE=${HF_CORE:-/mnt/models/dsv41-flash-1214-trellismx-2.65-flare}
HF_STATE=${HF_STATE:-$HOME/.cache/flare-hyperflare}
HF_NAME=hyperflare
HF_PREFIX_DIR=${HF_PREFIX_DIR:-$HF_STATE/prefix}
HF_KV_EXTEND=${HF_KV_EXTEND:-}
HF_PREFIX_MEM=${HF_PREFIX_MEM:-54G}
HF_PREFIX_DISK_LIMIT=${HF_PREFIX_DISK_LIMIT:-192G}
# signing key of the core (flare inspect --publisher-keys: "local-inference-lab (signatures verified)", "published key")
FLARE_FPR=${FLARE_FPR:-937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1}
HF_ENGRAM=("$HF_CORE"/weights/shard-0*/engram-*-weights.safetensors "$HF_CORE"/weights/shard-0*/engram-*-scales.safetensors)
HF_ARGS=(--deployment gb202-tp2-pool
         --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7
         --mtp-adaptive-verification --mtp-max-verification-token-budget 64
         --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced
         --pool-vram 76G --pool-ram 24G
         --embedding-table-storage disk --embedding-table-cache-size 16G
         --prefix-cache-memory "$HF_PREFIX_MEM" --kv-cache-limit memory
         --prefix-cache-disk /prefix --prefix-cache-disk-limit "$HF_PREFIX_DISK_LIMIT"
         --bypass-performance-check)
[ -n "$HF_KV_EXTEND" ] && HF_ARGS+=(--kv-cache-extend "$HF_KV_EXTEND")
HF_FATAL_RE='panicked|CUDA_ERROR|illegal memory|Xid|fatal error|FATAL|out of memory|SIGSEGV|core dumped'

hf_key_file() { # the harness key into a 0600 file outside the repository (never on a command line)
    mkdir -p "$HF_STATE/secrets" "$HF_STATE/home"; chmod 700 "$HF_STATE/secrets"
    ( umask 077; printf '%s' "$API_KEY" > "$HF_STATE/secrets/api-key" )
}

hf_fresh_prefix() { # an empty prefix disk tier for every boot (owned by the invoking user; the container runs as it)
    case $HF_PREFIX_DIR in "$HOME"/.cache/flare-hyperflare/*) ;; *) echo "refusing to empty $HF_PREFIX_DIR" >&2; return 1 ;; esac
    rm -rf "$HF_PREFIX_DIR" && mkdir -p "$HF_PREFIX_DIR" && chmod 700 "$HF_PREFIX_DIR"
}

hf_prefix_du() { du -sb "$HF_PREFIX_DIR" 2>/dev/null | awk '{printf "%.1fGiB", $1/2^30}'; }

hf_evict_engram() { # drop the core's Engram files from the page cache (a defined cold state before every boot)
    python3 -I - "${HF_ENGRAM[@]}" <<'PY'
import os, sys
for p in sys.argv[1:]:
    fd = os.open(p, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
PY
}

hf_resident() { fincore -b -n -o RES,SIZE "${HF_ENGRAM[@]}" 2>/dev/null | awk '{r+=$1; s+=$2} END {if (s) printf "%.1f%%", 100*r/s}'; }

hf_up() { # hf_up: production and any previous Hyperflare container down, start the card's configuration, wait for /v1/models
    stop_production
    hf_down
    hf_key_file
    hf_fresh_prefix || return 1
    local trust=()
    [ -n "${FLARE_FPR:-}" ] && trust=(--dangerously-accept-publisher local-inference-lab --dangerously-approve-key "$FLARE_FPR")
    docker run -d --init --name "$HF_NAME" \
        --gpus '"device=1,2"' --ulimit memlock=-1:-1 \
        --security-opt seccomp=unconfined \
        -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
        --user "$(id -u):$(id -g)" -e HOME=/home/flare \
        -v "$HF_STATE/home:/home/flare" \
        -v "$HF_STATE/secrets/api-key:/run/flare/api-key:ro" \
        -v "$HF_PREFIX_DIR:/prefix" \
        --mount "type=bind,src=$HF_CORE,dst=/models,readonly" \
        -p 127.0.0.1:8001:8001 --stop-timeout 120 \
        "$HF_IMAGE" run /models/model.safetensors \
        --publisher-keys /models/publisher.json "${trust[@]}" \
        "${HF_ARGS[@]}" \
        --served-model-name "DeepSeek V4.1 Flash" --api-key-file /run/flare/api-key \
        --no-advertise --host 0.0.0.0 --port 8001 > /dev/null || return 1
    local i
    for i in $(seq 1 720); do
        ww_curl -sf -m 5 http://127.0.0.1:8001/v1/models > /dev/null 2>&1 && return 0
        docker ps -q -f name="^$HF_NAME\$" | grep -q . || { echo "hyperflare exited during boot" >&2; return 1; }
        sleep 5
    done
    echo "hyperflare did not come up in 60 min" >&2; return 1
}

hf_down() { # SIGTERM drains native GPU work (QUICKSTART); then remove the container
    docker ps -aq -f name="^$HF_NAME\$" | grep -q . || return 0
    docker stop -t 120 "$HF_NAME" > /dev/null 2>&1; docker rm "$HF_NAME" > /dev/null 2>&1
    return 0
}
