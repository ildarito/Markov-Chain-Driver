"""Download (on request) and verify the paired replay matrices independently of training."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
RELEASES = "https://github.com/ildarito/Markov-Chain-Driver/releases/download/"
DECODER = "state_ids state_ticks state_values dt speed_step_kmh driver_signal_names".split()
CSR = "row_speed_bin row_current_state row_start_1based target_state probability".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_file(path, item):
    require(path.stat().st_size == item["bytes"], f"Unexpected size of {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    require(digest.hexdigest() == item["sha256"], f"SHA-256 mismatch for {path}")


def download(path, item):
    """Keep an incomplete or incorrect download out of the reader's MAT directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        print(f"Downloading {path.name}", flush=True)
        with urlopen(item["url"], timeout=180) as response, pending.open("wb") as stream:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(block)
                require(stream.tell() <= item["bytes"], f"Oversized response for {path.name}")
        verify_file(pending, item)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def check_csr(m, states):
    speed, current, ptr, target, prob = (m[k] for k in CSR)
    require(all(x.ndim == 1 for x in (speed, current, ptr, target, prob)), "Expected vectors")
    require(all(x.dtype.kind in "iu" for x in (speed, current, ptr, target)), "Invalid index type")
    require(len(speed) == len(current) == len(ptr) - 1 > 0, "Inconsistent row lengths")
    require(len(target) == len(prob) > 0, "Inconsistent edge lengths")
    require(ptr[0] == 1 and ptr[-1] == len(prob) + 1, "Invalid one-based endpoints")
    require(current.min() >= 1 and current.max() <= states, "Invalid current state")
    require(target.min() >= 1 and target.max() <= states, "Invalid target state")
    require(prob.dtype.kind == "f", "Expected real probabilities")
    error = 0.0
    # Compare keys across block boundaries and reduce complete rows in each block.
    for a in range(0, len(current), 100_000):
        b = min(a + 100_000, len(current))
        e, s = speed[a:b+1], current[a:b+1]
        require(np.all((e[1:] > e[:-1]) | ((e[1:] == e[:-1]) & (s[1:] > s[:-1]))),
                "Duplicate or unsorted row key")
        offsets = ptr[a:b+1].astype(np.int64) - 1
        require(0 <= offsets[0] < offsets[-1] <= len(prob) and
                np.all(offsets[1:] > offsets[:-1]), "Invalid row offsets")
        p = prob[offsets[0]:offsets[-1]]
        require(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "Invalid probability")
        sums = np.add.reduceat(p, offsets[:-1] - offsets[0])
        error = max(error, float(np.max(np.abs(sums - 1))))
    require(error <= 1e-9, f"Maximum row sum error {error}")
    return error


def check_variant(path, base, item):
    m = loadmat(path, variable_names=DECODER + CSR, squeeze_me=True)
    require(float(m["dt"]) == item["dt"] == float(base["dt"]), "Sampling interval mismatch")
    require(float(m["speed_step_kmh"]) == float(base["speed_step_kmh"]) == 0.5,
            "Speed step mismatch")
    # Row i (one-based) of state_values decodes ID i even in the reduced donor export.
    for key in ("driver_signal_names", "state_values", "state_ids", "state_ticks"):
        if key in m or key in ("driver_signal_names", "state_values") or item["variant"] == "n1":
            require(np.array_equal(m[key], base[key]), f"Mismatch in {key}")
    require(np.isfinite(m["state_values"]).all(), "Nonfinite control value")
    error = check_csr(m, len(base["state_ids"]))
    print(f"PASS {path.name}  rows={len(m['row_speed_bin'])}  edges={len(m['probability'])}"
          f"  max_row_sum_error={error:.3g}", flush=True)


def verify(directory, fetch=False):
    manifest = json.loads((ROOT / "models/variants.json").read_text(encoding="utf-8"))
    originals = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))["models"]
    items = {(x["scenario"], x["variant"]): x for x in manifest["matrices"]}
    require(len(items) == len(manifest["matrices"]) == 12, "Expected three entries for each of S1–S4")
    for number in range(1, 5):
        scenario = f"S{number}"
        dt = 0.1 if number == 1 else 0.01
        original = items[scenario, "n10" if number == 1 else "n5"]
        ref = next(x for x in originals if x["scenario"].startswith(f"{number:02d}_"))
        require(all(original[k] == ref[k] for k in ("file", "bytes", "sha256")),
                f"Baseline manifest mismatch for {scenario}")
        path = ROOT / original["file"]
        verify_file(path, original)
        base = loadmat(path, variable_names=DECODER, squeeze_me=True)
        require(float(base["dt"]) == original["dt"] == dt, "Unexpected baseline interval")
        require(np.array_equal(base["state_ids"], np.arange(1, len(base["state_values"]) + 1)),
                "Inconsistent baseline state IDs")
        print(f"PASS {scenario} filtered  SHA-256 and state IDs", flush=True)
        for variant in ("n1", "n1_donor"):
            item = items[scenario, variant]
            path = directory / f"{scenario}_{variant}.mat"
            require(item["url"] == f"{RELEASES}{manifest['release_tag']}/{path.name}",
                    f"Unexpected release URL for {path.name}")
            if not path.exists():
                if not fetch:
                    raise FileNotFoundError(f"{path} is missing. Run with --download to fetch it.")
                download(path, item)
            else:
                verify_file(path, item)
            check_variant(path, base, item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "models/variants",
                        help="Directory for the eight release assets (default models/variants)")
    parser.add_argument("--download", action="store_true", help="Fetch missing release assets")
    args = parser.parse_args()
    verify(args.directory, args.download)
