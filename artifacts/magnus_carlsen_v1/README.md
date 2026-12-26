# ChesSoul — Magnus Carlsen PoC Bundle (`magnus_carlsen_v1`)

- **Prior backbone:** `allie-2.2` (`yimingzhang/allie-2.2`)
- **Tactical engine:** Stockfish 16 MultiPV (`depth=8`, `time_limit=0.03s`)
- **Dataset:** 434 unique games / 18694 decisions (clock coverage 100.0%)
- **Sources:** `{'lichess': 75, 'chesscom': 359}` | **Time classes:** `{'bullet': 212, 'blitz': 222}`
- **Chronological splits (rows):** train `12925`, val `3073`, test `2696`

## Held-Out Chronological Test Metrics

| Model | Params | NLL (nats) | Top-1 | Top-3 | CPL Gap | Quiet KL | Think MAE (s) | Think Spearman |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_prior` | 316,584 | 0.9407 | 65.91% | 90.99% | +11.04 | 0.0000 | 1.957 | 0.727 |
| `temp_scaled_prior` | 1 | 0.9406 | 65.91% | 90.99% | +10.85 | 0.0001 | 1.957 | 0.727 |
| `linear_tactical_fusion` | 2 | 0.9191 | 67.03% | 91.39% | +1.64 | 0.0107 | 1.957 | 0.727 |
| `chessoul_no_clock` | 316,584 | 0.9089 | 67.99% | 91.58% | +1.79 | 0.0222 | 1.723 | 0.729 |
| `chessoul_no_kl` | 316,584 | 0.9099 | 67.99% | 91.73% | +0.77 | 0.0283 | 1.708 | 0.732 |
| `chessoul_full` | 316,584 | 0.9101 | 67.88% | 91.77% | +1.54 | 0.0227 | 1.711 | 0.732 |

## Counterfactual Clock Probe (`chessoul_full`)

- **Expected CPL shift (critical 3% − comfortable 80%):** `+3.71 cp`
- **Predicted think-time shift (comfortable − critical):** `+0.15 s`

## Files
- `chessoul_best.pt`: Schema v2.0 PyTorch checkpoint (`StylePreservingTacticalReranker`)
- `final_info.json`: Locked 6-model evaluation metrics & 95% game-clustered bootstrap CIs
- `dataset_manifest.json` & `feature_manifest.json`: Provenance & split manifests
- `figures/*.png`: 4 diagnostic plots
