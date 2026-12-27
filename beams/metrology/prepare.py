"""Reconstruct profiles from *pinned* public HDF5s. Set --fetch to permit downloads."""

import sys, hashlib, json
from pathlib import Path
import urllib.request
import numpy as np
from scipy.ndimage import distance_transform_edt
from maps import root, HOLDOUT

ALL = sum(HOLDOUT, ())
url = "https://dcc.ligo.org/public/0182/T2200149/001/"
if __name__ == "__main__":
    import h5py

    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    processed = root / "processed"
    processed.mkdir(exist_ok=True)
    known = json.loads((root / "sources.json").read_text())
    out = {}
    for name in ALL:
        path = raw / (name + ".h5")
        source = url + path.name
        if not path.is_file() and "--fetch" in sys.argv:
            urllib.request.urlretrieve(source, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if known[name]["sha256"] != sha:
            raise ValueError(f"Checksum mismatch for {name}")
        with h5py.File(path, "r") as f:
            x, y, a = (f[n][()] for n in ("x", "y", "A"))
        assert a.shape == (len(y), len(x))
        for c in x, y:
            assert np.allclose(c, np.linspace(-0.16, 0.16, len(c)), atol=1.0e-8)
        r = np.hypot(x[None, :], y[:, None])
        mask = ~np.isfinite(a)
        ii = distance_transform_edt(mask, return_indices=True, return_distances=False)
        z = a[tuple(ii)]
        nm = (z * 1.0e9).astype(np.float32)
        assert np.max(np.abs(a[~mask] - nm[~mask].astype(float) * 1e-9)) < 2e-14
        np.savez_compressed(processed / (name + ".npz"), z_nm=nm)
        out[name] = dict(
            url=source,
            sha256=sha,
            rows=len(y),
            cols=len(x),
            fill_pct=float(np.mean(mask[r <= 0.16])) * 100,
        )
    print("Verified", sorted(out))
    print(
        "Checked",
        len(out),
        "T2200149 surface files. Max nearest-neighbor fill over nominal disk (%)",
        max(c["fill_pct"] for c in out.values()),
    )
