# Geometry backend (VGGT-Omega)

Default pipeline uses **VGGT-Omega** for geometric uncertainty.

```bash
export VGGT_OMEGA_CHECKPOINT=/path/to/vggt_omega_1b_512.pt
export VLM_MODEL_NAME=/path/to/InternVL2_5-8B

bash scripts/run_active_recon.sh room_0
```

Or:

```bash
cd src
python active_recon.py --config configs/runs/room_0.yaml
```

Weights (`vggt_weight`, `vlm_weight`, `uncertainty_decay`, …) live in `configs/policy/` and `configs/runs/`.
