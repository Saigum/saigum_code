"""Compare rebuilt adamson fold-0 TAR caches/preds with the existing ones (array-by-array max abs diff)."""
import sys, numpy as np
old_cache, new_cache, old_pred, new_pred = sys.argv[1:5]
for a, b in [(f"{old_cache}/adamson_fold0.npz", f"{new_cache}/adamson_fold0.npz"),
             (f"{old_cache}/adamson_fold0_all.npz", f"{new_cache}/adamson_fold0_all.npz"),
             (f"{old_pred}/adamson_fold0.npz", f"{new_pred}/adamson_fold0.npz")]:
    x, y = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    print("==", a, "vs", b)
    print("  keys only in old:", sorted(set(x.files) - set(y.files)), "only in new:", sorted(set(y.files) - set(x.files)))
    for k in sorted(set(x.files) & set(y.files)):
        u, v = x[k], y[k]
        if u.shape != v.shape: print(f"  {k}: SHAPE {u.shape} vs {v.shape}"); continue
        if u.dtype.kind in "fc": d = float(np.nanmax(np.abs(u.astype(float) - v.astype(float)))) if u.size else 0.0; print(f"  {k}: max|diff|={d:.3g}")
        else: print(f"  {k}: equal={bool(np.array_equal(u, v))}")
