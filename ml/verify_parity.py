"""
Verify that Python `build_features` produces the same 106-dim vectors as
TypeScript `buildFeatures` for a shared set of fixtures.

Drift between the two implementations silently corrupts training: the model
is trained on Python features but queried with TS features at inference.
Run this after any change to features.ts OR extract_features.py.

Usage:
    python ml/verify_parity.py
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import build_features, hand_from_sample_entry  # noqa: E402

FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "expected_features.json"
ATOL = 1e-5  # tight enough to catch real bugs; loose enough for float noise


def main() -> int:
    if not FIXTURES_PATH.exists():
        print(
            f"fixtures missing: {FIXTURES_PATH}\n"
            "run `node --experimental-strip-types scripts/generate-fixtures.ts`",
            file=sys.stderr,
        )
        return 2

    cases = json.loads(FIXTURES_PATH.read_text())
    total = len(cases)
    bad = 0
    for case in cases:
        name = case["name"]
        hands = [hand_from_sample_entry(h) for h in case["input"]["hands"]]
        py_vec = build_features(hands)
        ts_vec = np.array(case["expected"], dtype=np.float32)
        if py_vec.shape != ts_vec.shape:
            print(f"[FAIL] {name}: shape {py_vec.shape} vs {ts_vec.shape}")
            bad += 1
            continue
        diff = np.abs(py_vec - ts_vec)
        max_diff = float(diff.max()) if diff.size else 0.0
        if max_diff > ATOL:
            worst_idx = int(diff.argmax())
            print(
                f"[FAIL] {name}: max |Δ|={max_diff:.6g} at idx {worst_idx} "
                f"(ts={ts_vec[worst_idx]:.6g} py={py_vec[worst_idx]:.6g})"
            )
            bad += 1
        else:
            print(f"[ ok ] {name}: max |Δ|={max_diff:.2e}")
    print(f"\n{total - bad}/{total} fixtures passed")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
