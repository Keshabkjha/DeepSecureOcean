#!/bin/bash
set -euo pipefail

echo "=========================================="
echo " SECURE OCEAN PROJECT — FULL AUDIT START"
echo "=========================================="

ROOT="secure_ocean_system"
DATA="$ROOT/data/processed"
OUT="audit_report.txt"

echo "" > "$OUT"

log () {
    echo "$1" | tee -a "$OUT"
}

############################################
# 1. DATASET CHECK
############################################

log "== DATASET CHECK =="

python << 'EOF' >> "$OUT"
from pathlib import Path

data_root = Path("secure_ocean_system/data/processed")
splits = ["train", "val", "test"]

for split in splits:
    raw_dir = data_root / split / "raw"
    ref_dir = data_root / split / "ref"

    if not raw_dir.exists():
        print(f"[FAIL] Missing {split}/raw")
        raise SystemExit(1)
    if not ref_dir.exists():
        print(f"[FAIL] Missing {split}/ref")
        raise SystemExit(1)

    raw = len(list(raw_dir.iterdir()))
    ref = len(list(ref_dir.iterdir()))
    if raw != ref:
        print(f"[FAIL] {split} raw/ref mismatch: raw={raw} ref={ref}")
        raise SystemExit(1)
    print(f"[PASS] {split} samples: {raw}")
EOF


############################################
# 2. IMAGE SIZE CHECK
############################################

log ""
log "== IMAGE SIZE CHECK =="

python << 'EOF' >> "$OUT"
from pathlib import Path
from PIL import Image

imgs = list((Path("secure_ocean_system/data/processed/train/raw")).iterdir())[:20]
ok = True

for f in imgs:
    try:
        with Image.open(f) as im:
            if im.size != (256, 256):
                print(f"[FAIL] Wrong size: {f} {im.size}")
                ok = False
    except Exception as exc:
        print(f"[FAIL] Could not read image: {f} ({exc})")
        ok = False

if ok:
    print("[PASS] All checked images are 256x256")
EOF


############################################
# 3. CHECKPOINT CHECK
############################################

log ""
log "== MODEL CHECK =="

if [ ! -f "checkpoints/secure_autoencoder.pt" ]; then
    log "[FAIL] Missing checkpoint: checkpoints/secure_autoencoder.pt"
    exit 1
fi
log "[PASS] Found checkpoint: checkpoints/secure_autoencoder.pt"


############################################
# 4. RUN EVALUATION
############################################

log ""
log "== RUNNING EVALUATION =="

python -m secure_ocean_system.evaluate_security_suite \
    --data-root "$DATA" \
    --split test \
    --checkpoint checkpoints/secure_autoencoder.pt \
    --wrong-key \
    --report-json reports/security.json \
    --report-csv reports/security.csv

log "[PASS] Evaluation completed"


############################################
# 5. PARSE METRICS
############################################

log ""
log "== METRIC VALIDATION =="

python << 'EOF' >> "$OUT"
import json

with open("reports/security.json") as f:
    m = json.load(f)

normal = m.get("normal_metrics", {})
wrong = m.get("wrong_key_metrics", {})

psnr = normal.get("psnr", 0.0)
ssim = normal.get("ssim", 0.0)
entropy = normal.get("entropy", 0.0)
uaci = normal.get("uaci", 0.0)
ber = normal.get("ber", 1.0)
wrong_psnr = wrong.get("psnr", 999.0)
wrong_ssim = wrong.get("ssim", 1.0)

def chk(name, val, thr, gt=True):
    if (val >= thr if gt else val <= thr):
        print(f"[PASS] {name}: {val}")
    else:
        print(f"[FAIL] {name}: {val}")

chk("PSNR", psnr, 30)
chk("SSIM", ssim, 0.9)
chk("Entropy", entropy, 7.5)
chk("UACI", uaci, 0.30)
chk("BER", ber, 1e-3, False)
chk("WrongKeyPSNR", wrong_psnr, 5, False)
chk("WrongKeySSIM", wrong_ssim, 0.10, False)
EOF


############################################
# 6. ATTACK TEST
############################################

log ""
log "== ATTACK EVALUATION =="

python -m secure_ocean_system.evaluate_attack_robustness \
    --data-root "$DATA" \
    --split test \
    --checkpoint checkpoints/secure_autoencoder.pt

python -m secure_ocean_system.evaluate_multi_attack \
    --data-root "$DATA" \
    --split test \
    --checkpoint checkpoints/secure_autoencoder.pt \
    --wrong-key

log "[PASS] Attack tests done"


############################################
# 7. BASELINE CHECK
############################################

log ""
log "== BASELINE CHECK =="

if [ -f "checkpoints/plain_autoencoder.pt" ]; then
    log "[PASS] Found plain AE checkpoint"
else
    log "[WARN] Missing plain AE checkpoint (run train_baseline.py)"
fi

if [ -f "checkpoints/aes_cnn_baseline.pt" ]; then
    log "[PASS] Found AES+CNN checkpoint"
else
    log "[WARN] Missing AES+CNN checkpoint (run train_aes_cnn_baseline.py)"
fi


############################################
# 8. SPEED TEST
############################################

log ""
log "== SPEED BENCHMARK =="

python -m secure_ocean_system.evaluate_security_suite \
    --data-root "$DATA" \
    --split test \
    --checkpoint checkpoints/secure_autoencoder.pt \
    --report-json reports/security_bench.json >> "$OUT"

############################################
# 9. DOC CHECK
############################################

log ""
log "== DOCUMENTATION CHECK =="

for f in README.md requirements.txt config.yaml; do
    if [ ! -f "$f" ]; then
        log "[FAIL] Missing $f"
        exit 1
    fi
    log "[PASS] Found $f"
done


############################################
# FINAL
############################################

log ""
log "=========================================="
log " AUDIT COMPLETE"
log "=========================================="

echo ""
echo "Report saved in: audit_report.txt"
