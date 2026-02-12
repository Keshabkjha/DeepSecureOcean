$ErrorActionPreference = "Stop"

Write-Host "=========================================="
Write-Host " SECURE OCEAN PROJECT - FULL AUDIT START"
Write-Host "=========================================="

$Root = "secure_ocean_system"
$Data = "$Root/data/processed"
$Out = "audit_report.txt"

"" | Out-File -FilePath $Out -Encoding utf8

function Log($Message) {
    $Message | Tee-Object -FilePath $Out -Append
}

############################################
# 1. DATASET CHECK
############################################
Log "== DATASET CHECK =="

$datasetCheck = @'
from pathlib import Path

data_root = Path("secure_ocean_system/data/processed")
for split in ["train", "val", "test"]:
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
'@

python - << $datasetCheck | Tee-Object -FilePath $Out -Append

############################################
# 2. IMAGE SIZE CHECK
############################################
Log ""
Log "== IMAGE SIZE CHECK =="

$imageSizeCheck = @'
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
'@

python - << $imageSizeCheck | Tee-Object -FilePath $Out -Append

############################################
# 3. CHECKPOINT CHECK
############################################
Log ""
Log "== MODEL CHECK =="

if (-not (Test-Path "checkpoints/secure_autoencoder.pt")) {
    Log "[FAIL] Missing checkpoint: checkpoints/secure_autoencoder.pt"
    exit 1
}
Log "[PASS] Found checkpoint: checkpoints/secure_autoencoder.pt"

############################################
# 4. RUN EVALUATION
############################################
Log ""
Log "== RUNNING EVALUATION =="

python -m secure_ocean_system.evaluate_security_suite `
    --data-root $Data `
    --split test `
    --checkpoint checkpoints/secure_autoencoder.pt `
    --wrong-key `
    --report-json reports/security.json `
    --report-csv reports/security.csv

Log "[PASS] Evaluation completed"

############################################
# 5. PARSE METRICS
############################################
Log ""
Log "== METRIC VALIDATION =="

$metricCheck = @'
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
'@

python - << $metricCheck | Tee-Object -FilePath $Out -Append

############################################
# 6. ATTACK TEST
############################################
Log ""
Log "== ATTACK EVALUATION =="

python -m secure_ocean_system.evaluate_attack_robustness `
    --data-root $Data `
    --split test `
    --checkpoint checkpoints/secure_autoencoder.pt

python -m secure_ocean_system.evaluate_multi_attack `
    --data-root $Data `
    --split test `
    --checkpoint checkpoints/secure_autoencoder.pt `
    --wrong-key

Log "[PASS] Attack tests done"

############################################
# 7. BASELINE CHECK
############################################
Log ""
Log "== BASELINE CHECK =="

if (Test-Path "checkpoints/plain_autoencoder.pt") {
    Log "[PASS] Found plain AE checkpoint"
} else {
    Log "[WARN] Missing plain AE checkpoint (run train_baseline.py)"
}

if (Test-Path "checkpoints/aes_cnn_baseline.pt") {
    Log "[PASS] Found AES+CNN checkpoint"
} else {
    Log "[WARN] Missing AES+CNN checkpoint (run train_aes_cnn_baseline.py)"
}

############################################
# 8. SPEED BENCHMARK
############################################
Log ""
Log "== SPEED BENCHMARK =="

python -m secure_ocean_system.evaluate_security_suite `
    --data-root $Data `
    --split test `
    --checkpoint checkpoints/secure_autoencoder.pt `
    --report-json reports/security_bench.json | Tee-Object -FilePath $Out -Append

############################################
# 9. DOC CHECK
############################################
Log ""
Log "== DOCUMENTATION CHECK =="

foreach ($f in @("README.md", "requirements.txt", "config.yaml")) {
    if (-not (Test-Path $f)) {
        Log "[FAIL] Missing $f"
        exit 1
    }
    Log "[PASS] Found $f"
}

############################################
# FINAL
############################################
Log ""
Log "=========================================="
Log " AUDIT COMPLETE"
Log "=========================================="

Write-Host ""
Write-Host "Report saved in: audit_report.txt"
