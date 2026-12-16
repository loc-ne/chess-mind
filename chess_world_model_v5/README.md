# Chess Mind V5 (`chess_world_model_v5`)

Triển khai đầy đủ 24 ý kiến trúc đã chốt trong:
- `../CHOT_KIEN_TRUC.md`
- `../DAC_TA_PHAN_1_KIEN_TRUC_LOI.md` (`W, V, A, AE, AC, AD, F, D, R`)
- `../DAC_TA_PHAN_2_TIN_HIEU_VA_LOSS.md` (`E, Q, Z, C, AL, AJ, AK, AM`)
- `../DAC_TA_PHAN_3_DU_LIEU_VA_TRAIN_H100.md` (`B, G, I, J, Y, X, AG`)

## Cài đặt nhanh
```bash
cd chess_world_model_v5
cd rust/chess_v5_rust && VIRTUAL_ENV="$(cd ../.. && pwd)/.venv" PATH="$HOME/.cargo/bin:$PATH" ../../.venv/bin/maturin develop --release
cd ../..
.venv/bin/pytest -v tests/
```

## Chạy train V5 (H100 / A/B)
```bash
.venv/bin/python train_v5.py --preset mini --t80 /path/to/t80_ctx --limit 5000000 --name v5_ab
```
