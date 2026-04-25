# ml/ — offline training pipeline

## Prerequisites
```
pip install numpy scikit-learn torch
```
CPU-only is fine; the model is tiny.

## Workflow

1. Capture samples on-device via the `/capture` screen.
   Export via the Share sheet → get a `.ndjson` file.
2. Train:
   ```
   python ml/train.py --input samples.ndjson \
     --out ../src/game/weights/model.v1.json \
     --report ../ml/reports/model.v1.json
   ```
3. Inspect the report. Gate for shipping: **LOSO macro-F1 ≥ 0.90**.
   Below that, look at the confusion matrix and iterate on features.

## Files
- `extract_features.py` — mirror of `src/game/features.ts`. Keep them in sync.
- `train.py` — trains MLP, runs LOSO eval, fits temperature, exports weights.
- `reports/` — generated metrics JSON.

## When you add a new class or feature
Change both `extract_features.py` AND `src/game/features.ts`. Bump the
`version` field in the exported weights JSON so `classifier.ts` can assert
compatibility at load time.
