# DeepSeaShield: A Secure End-to-End Framework for Underwater Image Transmission

End-to-end deep learning framework for secure underwater image transmission with channel-aware training and key-based latent encryption.

## Project description
DeepSeaShield trains a secure convolutional autoencoder that compresses underwater images into a latent representation, encrypts that latent with a learned key embedding, and reconstructs the image at the receiver side. A physics-inspired underwater channel simulator injects blur, noise, attenuation, and packet loss during training so the model learns to be robust to realistic underwater impairments. The project includes sender/receiver pipeline emulation, security evaluation under correct/wrong keys, and report generation for reproducible auditing.

Key components:
- Secure autoencoder with key-conditional latent protection
- Channel-aware training with underwater degradations
- Sender/receiver packetization and buffering
- Security suite evaluation and attack robustness checks
- Export and quantization utilities for deployment experiments

Typical flow:
1. Preprocess paired underwater images into train/val/test splits.
2. Train the secure autoencoder with channel perturbations.
3. Evaluate reconstruction quality and security metrics under correct and wrong keys.
4. Generate reports and optional ONNX exports for deployment testing.

## What is included
- Secure convolutional autoencoder
- Key-based latent encryption/decryption
- Underwater channel simulator (noise, blur, attenuation, packet loss)
- Sender/receiver pipeline emulation
- Training + evaluation hooks

## Device selection
- Default `--device auto` chooses `cuda` if available, otherwise `mps`, then `cpu`.
- For Apple Silicon, use `--device mps`.
- For NVIDIA GPUs, use `--device cuda`.
- For maximum determinism, use `--device cpu` and a fixed seed.
- Add `--no-mixed-precision` to disable AMP explicitly.

## Dataset layout
Processed datasets must look like this:
```
<DATA_ROOT>/
   train/
      raw/
      ref/
   val/
      raw/
      ref/
   test/
      raw/
      ref/
```

## Step 0: Prepare your dataset
### Option A: Use the built-in UIEB preprocessing
The script expects UIEB data here:
```
secure_ocean_system/data/raw/UIEB/
   input/        (or raw/)
   reference/
```
Run:
```bash
python preprocess_pairs.py
```
Outputs:
- secure_ocean_system/data/processed/train/raw
- secure_ocean_system/data/processed/train/ref
- secure_ocean_system/data/processed/val/raw
- secure_ocean_system/data/processed/val/ref
- secure_ocean_system/data/processed/test/raw
- secure_ocean_system/data/processed/test/ref

### Why processed is smaller than raw
The preprocessing step resizes and normalizes the images before saving, which reduces storage even though the dataset is split into train/val/test.

What happens in preprocessing:
- Images are resized to 256x256 pixels (see [preprocess_pairs.py](preprocess_pairs.py)).
- Images are saved as 8-bit RGB after normalization (float32 in memory, uint8 on disk).
- Any extra metadata from the original files is dropped.
- Augmentation is applied on the fly but does not create extra files.

Example size comparison from this workspace (UIEB):
- Raw: 1,487,774,149 bytes (~1.39 GiB)
- Processed: 234,512,978 bytes (~0.22 GiB)

Your numbers may vary depending on the source resolution and format.

### Option B: Prepare your own dataset
Create the processed folder structure shown above, ensuring raw and ref images have identical file names in each split.

## Step 1: Choose your config
- config.yaml: CPU-friendly defaults, smaller batch size.
- configs/gpu_tuned.yaml: faster training defaults (auto device, larger batch size).
You can override any config value with CLI flags.

## Step 2: Install dependencies
### macOS (Apple Silicon, M4)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements.txt
```

### Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Step 3: Train the model
### macOS (Apple Silicon, M4)
```bash
python -m secure_ocean_system.train \
   --config configs/gpu_tuned.yaml \
   --data-root secure_ocean_system/data/processed \
   --device mps
```

### Linux (CUDA or CPU)
```bash
python -m secure_ocean_system.train \
   --config configs/gpu_tuned.yaml \
   --data-root secure_ocean_system/data/processed \
   --device auto
```
To force CUDA:
```bash
python -m secure_ocean_system.train \
   --config configs/gpu_tuned.yaml \
   --data-root secure_ocean_system/data/processed \
   --device cuda
```

### Windows (PowerShell, CUDA or CPU)
```powershell
python -m secure_ocean_system.train `
   --config configs/gpu_tuned.yaml `
   --data-root secure_ocean_system/data/processed `
   --device auto
```
To force CUDA:
```powershell
python -m secure_ocean_system.train `
   --config configs/gpu_tuned.yaml `
   --data-root secure_ocean_system/data/processed `
   --device cuda
```

Outputs:
- checkpoints/secure_autoencoder.pt
- reports/training_log.json
- reports/training_curves.png

## Step 4: Evaluate security suite (primary metrics)
```bash
python -m secure_ocean_system.evaluate_security_suite \
   --data-root secure_ocean_system/data/processed \
   --split test \
   --device auto \
   --checkpoint checkpoints/secure_autoencoder.pt \
   --wrong-key \
   --report-json reports/security.json \
   --report-csv reports/security.csv
```
Outputs:
- reports/security.json
- reports/security.csv

## Step 5: Run all metrics and checks (full audit)
This verifies dataset integrity, runs evaluations, and validates metrics.
Prerequisite: checkpoints/secure_autoencoder.pt exists.
- macOS/Linux: `bash run_full_audit.sh`
- Windows cmd: `run_full_audit.bat`
- Windows PowerShell: `./run_full_audit.ps1`
Outputs:
- audit_report.txt
- reports/security.json
- reports/security.csv
- reports/security_bench.json

## Additional evaluation runs
### Attack robustness
```bash
python -m secure_ocean_system.evaluate_attack_robustness \
   --data-root secure_ocean_system/data/processed \
   --split test \
   --device auto \
   --checkpoint checkpoints/secure_autoencoder.pt
```

### Multi-attack sweep
```bash
python -m secure_ocean_system.evaluate_multi_attack \
   --data-root secure_ocean_system/data/processed \
   --split test \
   --device auto \
   --checkpoint checkpoints/secure_autoencoder.pt \
   --wrong-key
```

### Ablations
```bash
python -m secure_ocean_system.evaluate_ablation_runner \
   --data-root secure_ocean_system/data/processed \
   --device auto \
   --checkpoint checkpoints/secure_autoencoder.pt
```

### Cross-dataset evaluation
```bash
python -m secure_ocean_system.evaluate_cross_dataset \
   --data-roots secure_ocean_system/data/processed \
   --device auto \
   --checkpoint checkpoints/secure_autoencoder.pt \
   --wrong-key
```

### Simulation (single image)
```bash
python -m secure_ocean_system.simulate \
  --image "secure_ocean_system\data\raw\UIEB\input\2_img_.png" \
  --checkpoint checkpoints/secure_autoencoder.pt \
  --device auto \
  --output outputs/recon.png
```

### Export and quantize (optional)
```bash
python -m secure_ocean_system.export_onnx \
   --checkpoint checkpoints/secure_autoencoder.pt \
   --output-dir exports/onnx \
   --device cpu

python -m secure_ocean_system.quantize_onnx \
   --input exports/onnx/encoder.onnx \
   --output exports/onnx/encoder.int8.onnx

python -m secure_ocean_system.quantize_onnx \
   --input exports/onnx/decoder.onnx \
   --output exports/onnx/decoder.int8.onnx
```

### Baselines
```bash

python -m pip install pycryptodome
python -m secure_ocean_system.train_baseline --data-root secure_ocean_system/data/processed --device auto
python -m secure_ocean_system.train_aes_cnn_baseline --data-root secure_ocean_system/data/processed --device auto
```
Note: AES+CNN baseline requires `pycryptodome`.

### Tables (LaTeX)
```bash
python -m secure_ocean_system.report_tables \
   --csv reports/security.csv \
   --output reports/security.tex
```

## Project layout
- secure_ocean_system/
   - data_loader/
   - encoder/
   - decoder/
   - security/
   - channel/
   - network/
   - evaluation/
   - interface/
- docs/hardware_deployment.md

## Notes
- This is a software-defined prototype meant for future hardware integration.
- Modules are intentionally compact and easy to extend.

