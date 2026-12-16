#!/usr/bin/env bash
# End-to-end SSH-drop-resilient Colab launcher for refactored CountBaseModel + FairGNN + Visualizations.
# - Provisions A100 -> L4 -> T4, installs nflows/pyro-ppl/trackio/umap-learn/matplotlib.
# - Retries transient Colab HTTP 429 SSH handoffs cleanly.
# - Runs detached training (batch_size 256 on A100/L4, 128 on T4) + periodic UMAP snapshots + final viz.
# - Guarantees automatic download of visualizations, metrics, Trackio DB, and best.pt + immediate colab stop.
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-count-base-fairgnn}"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
SCRATCH_DIR="/home/main/.gemini/antigravity/brain/03ffa33f-fdb8-461f-bc39-997749b8937e/scratch"
SSH_KEY="${SSH_KEY:-$SCRATCH_DIR/colab_key}"
PROJECT_DIR="/home/main/Projects/2026/DEC/scratch"
DATA_BUNDLE="${DATA_BUNDLE:-$SCRATCH_DIR/csr_bundle.tar.zst}"
CODE_TAR="${SCRATCH_DIR}/count_base_code.tar.gz"

RUN_DIR_NAME="count_base_spline_flow_fairgnn"
REMOTE_OUT_DIR="/content/runs/${RUN_DIR_NAME}"
LOCAL_RUNS_ROOT="${PROJECT_DIR}/runs"
LOCAL_OUT_DIR="${LOCAL_RUNS_ROOT}/${RUN_DIR_NAME}"
LOCAL_STREAM_LOG="${LOCAL_OUT_DIR}/streamed_train.log"

PROVISIONED=0

ssh_run() {
    local attempt
    for attempt in 1 2 3 4 5; do
        if "${COLAB_BIN}" ssh -s "${SESSION_NAME}" -i "${SSH_KEY}" --force -- "$1" </dev/null; then
            return 0
        fi
        echo "[launcher] SSH command retry ${attempt}/5 in 4s..." >&2
        sleep 4
    done
    return 1
}

cleanup() {
    local exit_code=$?
    set +e
    if [ "${PROVISIONED}" -eq 1 ]; then
        echo ""
        echo "[launcher] Run ended (exit=${exit_code}). Downloading visualizations, metrics, Trackio DB, and best.pt..."
        mkdir -p "${LOCAL_OUT_DIR}"
        sleep 3

        # 1. Fast download of PNGs, snapshots, npz, metrics, summary, logs, and Trackio DB
        "${COLAB_BIN}" ssh -s "${SESSION_NAME}" -i "${SSH_KEY}" --force -- \
            "if [ -d '${REMOTE_OUT_DIR}' ]; then tar -C '/content/runs' -czf - --exclude='best.pt' --exclude='latest.pt' '${RUN_DIR_NAME}'; fi" \
            </dev/null | tar -C "${LOCAL_RUNS_ROOT}" -xzf - || echo "[launcher] Warning: artifacts download failed"

        sleep 3
        # 2. Download best.pt checkpoint
        "${COLAB_BIN}" ssh -s "${SESSION_NAME}" -i "${SSH_KEY}" --force -- \
            "if [ -f '${REMOTE_OUT_DIR}/best.pt' ]; then cat '${REMOTE_OUT_DIR}/best.pt'; fi" \
            </dev/null > "${LOCAL_OUT_DIR}/best.pt.tmp" \
            && [ -s "${LOCAL_OUT_DIR}/best.pt.tmp" ] \
            && mv "${LOCAL_OUT_DIR}/best.pt.tmp" "${LOCAL_OUT_DIR}/best.pt" \
            || rm -f "${LOCAL_OUT_DIR}/best.pt.tmp"

        echo "[launcher] Downloaded artifacts:"
        ls -lh "${LOCAL_OUT_DIR}" || true

        echo "[launcher] De-provisioning Colab session '${SESSION_NAME}'..."
        "${COLAB_BIN}" stop -s "${SESSION_NAME}" || true
        "${COLAB_BIN}" sessions || true
    fi
    exit "${exit_code}"
}
trap cleanup EXIT INT TERM

mkdir -p "${LOCAL_OUT_DIR}"
: > "${LOCAL_STREAM_LOG}"

echo "[launcher] Packaging src/ and CountBaseModel scripts..."
tar -C "${PROJECT_DIR}" -czf "${CODE_TAR}" \
    --exclude='__pycache__' \
    src/custom_machine_learning_blocks \
    scratch/train_count_base_colab.py \
    scratch/visualize_count_base_colab.py
ls -lh "${CODE_TAR}"

# Provision fastest available GPU: A100 -> L4 -> T4
ALLOCATED_GPU=""
for gpu in A100 L4 T4; do
    echo "[launcher] Attempting to provision Colab --gpu ${gpu} (${SESSION_NAME})..."
    if "${COLAB_BIN}" new -s "${SESSION_NAME}" --gpu "${gpu}"; then
        ALLOCATED_GPU="${gpu}"
        PROVISIONED=1
        echo "[launcher] Provisioned ${gpu} successfully!"
        break
    fi
    echo "[launcher] ${gpu} unavailable; trying next GPU..."
done

if [ -z "${ALLOCATED_GPU}" ]; then
    echo "[launcher] Failed to provision any GPU (A100/L4/T4)." >&2
    exit 1
fi

echo "[launcher] Installing nflows, pyro-ppl, trackio, zstandard, umap-learn, matplotlib, scikit-learn on Colab (${ALLOCATED_GPU})..."
"${COLAB_BIN}" install -s "${SESSION_NAME}" nflows pyro-ppl trackio zstandard umap-learn matplotlib scikit-learn

echo "[launcher] Uploading code bundle, batch_labels.npy, and cell_line_labels.npy..."
"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${CODE_TAR}" /content/count_base_code.tar.gz

echo "[launcher] Streaming CSR dataset bundle (787 MB) over SSH..."
"${COLAB_BIN}" ssh -s "${SESSION_NAME}" -i "${SSH_KEY}" --force -- \
    "cat > /content/csr_bundle.tar.zst && ls -lh /content/csr_bundle.tar.zst" \
    < "${DATA_BUNDLE}"
sleep 3

echo "[launcher] Extracting code and CSR dataset on Colab..."
ssh_run "python3 -c '
import os, tarfile, time, zstandard
t0 = time.perf_counter()
with tarfile.open(\"/content/count_base_code.tar.gz\", \"r:gz\") as tar:
    tar.extractall(\"/content\")
os.remove(\"/content/count_base_code.tar.gz\")
dctx = zstandard.ZstdDecompressor()
with open(\"/content/csr_bundle.tar.zst\", \"rb\") as fh, dctx.stream_reader(fh) as r, tarfile.open(fileobj=r, mode=\"r|\") as tar:
    tar.extractall(\"/content\")
os.remove(\"/content/csr_bundle.tar.zst\")
print(\"Extracted code + CSR bundle in\", round(time.perf_counter() - t0, 1), \"s\")
'"

"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${SCRATCH_DIR}/csr_bundle/batch_labels.npy" /content/csr_bundle/batch_labels.npy
"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${SCRATCH_DIR}/csr_bundle/cell_line_labels.npy" /content/csr_bundle/cell_line_labels.npy
sleep 3

# Auto-detect GPU VRAM and select safe micro-batch & K chunk size for zero OOMs
VRAM_GB=$(ssh_run "python3 -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory / 1e9))'" | tail -n 1 | tr -d '[:space:]')
if [ "${VRAM_GB:-0}" -ge 70 ]; then
    BATCH_SIZE=256
    MICRO_BS=64
    K_CHUNK=25
    MAX_STEPS_PER_EPOCH=150
    EPOCHS=10
    PLOT_EVERY=2
    EVAL_CELLS=2048
elif [ "${VRAM_GB:-0}" -ge 35 ]; then
    BATCH_SIZE=256
    MICRO_BS=32
    K_CHUNK=25
    MAX_STEPS_PER_EPOCH=150
    EPOCHS=10
    PLOT_EVERY=2
    EVAL_CELLS=2048
elif [ "${VRAM_GB:-0}" -ge 20 ]; then
    BATCH_SIZE=256
    MICRO_BS=32
    K_CHUNK=25
    MAX_STEPS_PER_EPOCH=100
    EPOCHS=6
    PLOT_EVERY=1
    EVAL_CELLS=1536
else
    BATCH_SIZE=128
    MICRO_BS=16
    K_CHUNK=25
    MAX_STEPS_PER_EPOCH=80
    EPOCHS=8
    PLOT_EVERY=1
    EVAL_CELLS=1024
fi
echo "[launcher] Detected VRAM=${VRAM_GB}GB (${ALLOCATED_GPU}) -> batch_size=${BATCH_SIZE}, micro_batch_size=${MICRO_BS}, K=100 (k_chunk=${K_CHUNK}), epochs=${EPOCHS}, max_steps=${MAX_STEPS_PER_EPOCH}"
sleep 3

echo "[launcher] Starting detached ${EPOCHS}-epoch CountBaseModel + FairGNN training + auto-visualization on Colab..."
ssh_run "
mkdir -p '${REMOTE_OUT_DIR}'
rm -f '${REMOTE_OUT_DIR}/exit_code.txt' '${REMOTE_OUT_DIR}/train.pid' '${REMOTE_OUT_DIR}/train.log'
cat > /content/run_count_base_train.sh << 'EOF'
#!/usr/bin/env bash
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 -u /content/scratch/train_count_base_colab.py \
  --batch-size ${BATCH_SIZE} \
  --micro-batch-size ${MICRO_BS} \
  --epochs ${EPOCHS} \
  --max-steps-per-epoch ${MAX_STEPS_PER_EPOCH} \
  --max-eval-cells ${EVAL_CELLS} \
  --plot-every ${PLOT_EVERY} \
  --embed-umap-every 10 \
  --num-samples 100 \
  --k-chunk-size ${K_CHUNK} \
  --max-gene-tokens 1536 \
  --gene-keep-prob 0.80 \
  --dim 128 \
  --n-layers 6 \
  --n-heads 4 \
  --flow-hidden 256 \
  --flow-type spline_coupling \
  --decoder-hidden 256 \
  --size-factor-dim 32 \
  --lr 1e-4 \
  --min-lr 5e-6 \
  --adv-lr 3e-4 \
  --warmup-epochs 1.0 \
  --weight-decay 1e-2 \
  --adv-mode maxent \
  --lambda-adv 0.5 \
  --adv-warmup-epochs 1.0 \
  --grad-checkpoint \
  --log-every 1 \
  --print-every 5 \
  --trackio-share \
  --out-dir '${REMOTE_OUT_DIR}' \
  --run-name count_base_spline_flow_fairgnn_b${BATCH_SIZE} \
  > '${REMOTE_OUT_DIR}/train.log' 2>&1
EC=\$?
if [ \"\$EC\" -eq 0 ] && [ -f '${REMOTE_OUT_DIR}/best.pt' ]; then
  echo '[remote] Training finished cleanly! Generating base/guided reconstruction, KL, and FairGNN CLS visualizations...' >> '${REMOTE_OUT_DIR}/train.log'
  python3 -u /content/scratch/visualize_count_base_colab.py \
    --ckpt '${REMOTE_OUT_DIR}/best.pt' \
    --metrics-jsonl '${REMOTE_OUT_DIR}/metrics.jsonl' \
    --data-dir /content/csr_bundle \
    --out-dir '${REMOTE_OUT_DIR}' \
    --n-cells ${EVAL_CELLS} \
    --batch-size ${MICRO_BS} \
    --num-samples 100 \
    --k-chunk-size ${K_CHUNK} \
    >> '${REMOTE_OUT_DIR}/train.log' 2>&1
  EC=\$?
fi
echo \"\$EC\" > '${REMOTE_OUT_DIR}/exit_code.txt'
exit \"\$EC\"
EOF
chmod +x /content/run_count_base_train.sh
nohup setsid /content/run_count_base_train.sh </dev/null >/dev/null 2>&1 &
echo \$! > '${REMOTE_OUT_DIR}/train.pid'
echo \"[remote] Launched detached training + viz PID=\$(cat '${REMOTE_OUT_DIR}/train.pid')\"
"

sleep 3
# Resilient log-streaming loop (survives transient Colab SSH drops)
LAST_LINE=0
SSH_FAILS=0
while true; do
    "${COLAB_BIN}" ssh -s "${SESSION_NAME}" -i "${SSH_KEY}" --force -- "
        touch '${REMOTE_OUT_DIR}/train.log'
        tail -n +$((LAST_LINE + 1)) -F '${REMOTE_OUT_DIR}/train.log' &
        TAIL_PID=\$!
        while [ ! -f '${REMOTE_OUT_DIR}/exit_code.txt' ]; do
            PID=\$(cat '${REMOTE_OUT_DIR}/train.pid' 2>/dev/null || true)
            if [ -n \"\$PID\" ] && ! kill -0 \"\$PID\" 2>/dev/null; then
                sleep 2
                break
            fi
            sleep 5
        done
        sleep 2
        kill \$TAIL_PID 2>/dev/null || true
    " </dev/null 2>/dev/null | tee -a "${LOCAL_STREAM_LOG}" || true

    LAST_LINE=$(wc -l < "${LOCAL_STREAM_LOG}" 2>/dev/null || echo 0)
    sleep 3

    DONE_CODE=$("${COLAB_BIN}" ssh -s "${SESSION_NAME}" -i "${SSH_KEY}" --force -- \
        "if [ -f '${REMOTE_OUT_DIR}/exit_code.txt' ]; then cat '${REMOTE_OUT_DIR}/exit_code.txt'; elif [ -f '${REMOTE_OUT_DIR}/train.pid' ] && kill -0 \$(cat '${REMOTE_OUT_DIR}/train.pid') 2>/dev/null; then echo RUNNING; else echo DEAD; fi" \
        </dev/null 2>/dev/null | tr -d '[:space:]' || echo "SSH_ERR")

    if [ "${DONE_CODE}" = "RUNNING" ]; then
        SSH_FAILS=0
        echo "[launcher] SSH tunnel dropped; training still running on Colab (line ${LAST_LINE}). Reconnecting in 5s..."
        sleep 5
        continue
    elif [ "${DONE_CODE}" = "SSH_ERR" ]; then
        SSH_FAILS=$((SSH_FAILS + 1))
        if [ "${SSH_FAILS}" -ge 20 ]; then
            echo "[launcher] Lost contact with Colab after ${SSH_FAILS} retries." >&2
            exit 1
        fi
        echo "[launcher] Transient SSH error (${SSH_FAILS}/20); retrying in 10s..."
        sleep 10
        continue
    elif [ "${DONE_CODE}" = "DEAD" ]; then
        echo "[launcher] Remote training process exited unexpectedly without exit_code.txt." >&2
        exit 1
    else
        echo "[launcher] Remote training + visualization finished cleanly with exit code ${DONE_CODE}."
        exit "${DONE_CODE}"
    fi
done
