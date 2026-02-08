# Secure Ocean System

End-to-end deep learning framework for secure underwater image transmission with channel-aware training and key-based latent encryption.

## What’s included
- Secure convolutional autoencoder
- Key-based latent encryption/decryption
- Underwater channel simulator (noise, blur, attenuation, packet loss)
- Sender/receiver pipeline emulation
- Training + evaluation hooks

## Quick start
1. Create a Python environment (3.9+ recommended).
2. Install dependencies from requirements.txt.
3. Prepare datasets (UIEB/EUVP/RUIE) as image folders.
4. Train:
   - Run secure_ocean_system/train.py with --data-root.
5. Simulate:
   - Run secure_ocean_system/simulate.py with --image.
6. Evaluate attacks:
   - Run secure_ocean_system/evaluate_attack_robustness.py
7. Run security suite (metrics + NIST-style + throughput):
   - Run secure_ocean_system/evaluate_security_suite.py
8. Run ablations:
   - Run secure_ocean_system/evaluate_ablation_runner.py
9. Cross-dataset evaluation:
   - Run secure_ocean_system/evaluate_cross_dataset.py --data-roots <UIEB_ROOT> <EUVP_ROOT> <RUIE_ROOT>
10. Export/quantize:
   - Run secure_ocean_system/export_onnx.py
   - Run secure_ocean_system/quantize_onnx.py --input exports/onnx/encoder.onnx --output exports/onnx/encoder.int8.onnx
11. Multi-attack evaluation:
   - Run secure_ocean_system/evaluate_multi_attack.py --wrong-key
12. LaTeX tables:
   - Run secure_ocean_system/report_tables.py --csv reports/security.csv --output reports/security.tex
13. Baselines:
   - Plain AE: secure_ocean_system/train_baseline.py
   - AES+CNN: secure_ocean_system/train_aes_cnn_baseline.py (requires pycryptodome)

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
