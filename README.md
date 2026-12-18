# Markov-Chain-Driver

Speed-conditioned, count-based Markov models of joint driver controls for urban electric transport.
Companion implementation for *Environment-Dependent Markov Models of Driver Actions for Urban Electric Transport*.

[Download the transition probability matrices](#transition-probability-matrices) for the paired comparison without running the training scripts.

## Quick start

Install the dependencies with Python 3.9 or later.

```powershell
python -m pip install -r requirements.txt
```

## Transition probability matrices

Four model configurations, each with three transition probability matrix variants.

Each row in the table corresponds to one driver state definition and one sampling interval. The three variants share the same ordered state dictionary within that configuration. The [archived baseline](https://github.com/ildarito/Markov-Chain-Driver/commit/132d07b01cffc8ddb5302f6be05f199f637a9074) supplies the original filtered matrices. The eight additional MAT files for the paired comparison are [release assets](https://github.com/ildarito/Markov-Chain-Driver/releases/tag/matrix-variants-v1.0.0). The [matrix manifest](models/variants.json) gives the paths or versioned URLs, file sizes in bytes, SHA-256 digests and `dt` in seconds.

| Configuration | dt (s) | Original filter | All counts | All counts + neighboring-speed substitution |
| --- | ---: | --- | --- | --- |
| S1 | 0.1 | [n10](models/01_pedals_parking_selector.mat) | [n1](https://github.com/ildarito/Markov-Chain-Driver/releases/download/matrix-variants-v1.0.0/S1_n1.mat) | [n1_donor](https://github.com/ildarito/Markov-Chain-Driver/releases/download/matrix-variants-v1.0.0/S1_n1_donor.mat) |
| S2 | 0.01 | [n5](models/02_pedals_parking_selector_doors.mat) | [n1](https://github.com/ildarito/Markov-Chain-Driver/releases/download/matrix-variants-v1.0.0/S2_n1.mat) | [n1_donor](https://github.com/ildarito/Markov-Chain-Driver/releases/download/matrix-variants-v1.0.0/S2_n1_donor.mat) |
| S3 | 0.01 | [n5](models/03_pedals_parking_selector_steering_doors.mat) | [n1](https://github.com/ildarito/Markov-Chain-Driver/releases/download/matrix-variants-v1.0.0/S3_n1.mat) | [n1_donor](https://github.com/ildarito/Markov-Chain-Driver/releases/download/matrix-variants-v1.0.0/S3_n1_donor.mat) |
| S4 | 0.01 | [n5](models/04_pedals_parking_selector_steering_doors_directions.mat) | [n1](https://github.com/ildarito/Markov-Chain-Driver/releases/download/matrix-variants-v1.0.0/S4_n1.mat) | [n1_donor](https://github.com/ildarito/Markov-Chain-Driver/releases/download/matrix-variants-v1.0.0/S4_n1_donor.mat) |

* **Original filter** (`n10` in S1, `n5` in S2–S4). For each speed bin and current state, retain transitions whose pooled training count reaches the threshold and normalize the retained counts.
* **All counts** (`n1`). Retain every observed transition and normalize its count by the original row total. The exports record `minimum_count = 0`. Thresholds zero and one retain exactly the same positive counts.
* **All counts with neighboring-speed substitution** (`n1_donor`). Start from `n1`. A row is eligible for substitution if it is empty or contains **one to five observations in total**, all returning to the same state. The file already contains the resulting probability rows. **Apply no further substitution when loading or sampling.**

The donor is the nearest original row for the same full state with an observed exit, within 1 km/h (two bins). Negative and nonnegative speed bins remain separate. Equal distances favor the larger original row count, then the lower bin index. The entire distribution is copied, including any probability of holding. Copied rows never serve as donors. If no donor qualifies, retain the original rule. A query with no stored row holds the current state.

### Download and verify

From the repository root, after installing the dependencies, run

```powershell
python verify_variants.py --download
```

This downloads the eight files (717,063,060 bytes in total) to `models/variants/` and checks them against the manifest and the filtered state dictionaries. To verify an existing download offline, run `python verify_variants.py`. For a manual download, save the eight linked assets under their original names and use `python verify_variants.py --directory PATH`. The usual filtered workflow and `verify_models.py` require no release assets.

### Load a matrix

This example samples one transition from a stored row of S1 using a fixed random seed. The offsets and state IDs in the [sparse format](docs/model_format.md) are one-based.

```python
import numpy as np
from scipy.io import loadmat

fields = ["row_speed_bin", "row_current_state", "row_start_1based",
          "target_state", "probability", "state_values", "dt"]
m = loadmat("models/variants/S1_n1_donor.mat", variable_names=fields, squeeze_me=True)
r = int(np.argmax(np.diff(m["row_start_1based"])))
lo, hi = m["row_start_1based"][r:r+2].astype(np.int64) - 1
targets = m["target_state"][lo:hi]
next_id = int(np.random.default_rng(4713692).choice(targets, p=m["probability"][lo:hi]))
print(m["row_speed_bin"][r], m["row_current_state"][r], next_id, m["dt"])
print(m["state_values"][next_id - 1])
```

For `paired_replay.py` in Supplementary Material S1, match one table row to `--published`, `--n1` and `--donor`, respectively. The SHA-256 digests correspond to `model_sha256` in the four paired replay summaries. Replaying the same trips requires the private aligned windows or authorized access to the original operational records and split information. The public matrices support generation under a supplied speed profile. The filtered matrices alone cannot recover discarded transition counts.

## Training the filtered configurations

Train and evaluate S1, S2 and S3 sequentially.

```powershell
python run_three_scenarios.py --data "D:\my_logs" --output "results/runs"
```

Train and evaluate **S4 only**.

```powershell
python run_fourth_scenario.py --data "D:\my_logs" --output "results/runs_s4"
```

Both scripts save compact MAT files, JSON/CSV metrics and PNG/PDF figures. Repeating a command with unchanged input files and settings resumes completed training logs. Raw logs are not included. Without `--data`, the scripts use `data/` or the `MARKOV_DATA_DIR` environment variable.

| Configuration | Driver state | dt, s | Filter threshold n | Runner |
| --- | --- | ---: | ---: | --- |
| S1 | signed pedal, parking brake, selector | 0.1 | 10 | `run_three_scenarios.py` |
| S2 | S1 + any door open | 0.01 | 5 | `run_three_scenarios.py` |
| S3 | S2 + steering angle | 0.01 | 5 | `run_three_scenarios.py` |
| **S4** | **S3 + pedal-change sign + steering-change sign** | **0.01** | **5** | **`run_fourth_scenario.py`** |

Speed is the environment signal in all four configurations. Pedal bins are 0.5 percentage points, speed bins are 0.5 km/h and steering bins are 10 degrees. Steering is supplied in radians; samples outside ±1260 degrees are rejected before interpolation, breaking affected transitions. Three door channels are combined by logical OR. The signed pedal is accelerator minus brake in percent; equal differences do not distinguish simultaneous accelerator/brake inputs.

Counts are pooled across training logs before removing transition types observed strictly fewer than `n` times. A count equal to `n` is retained. Empty or absent state–speed rows hold the current state. Signal names, channels, steps and thresholds can be changed in the settings at the top of each runner.

## Input and outputs

Each MAT signal must be a numeric `[time_seconds, value]` array or a supported time/value structure. The `MAT_SIGNALS` mapping names the required channels. Speed is derived from left/right motor rpm using the configured wheel radius and gear ratio; adjust these for your vehicle. Files lacking required channels are reported and excluded per configuration.

The 80/20 split groups matching log basenames. This does not establish independence between drivers, vehicles, routes or days. Outputs include six prediction rules, Brier score, strict and clipped NLL, accuracy, zero-probability and fallback rates, change detection, calibration, whole-log bootstrap intervals, speed-specific scores, storage/band diagnostics and limited recorded-speed generation. Scores across different state definitions or time steps are not directly comparable.

## Recent pedal and steering changes in S4

S4 adds the signs of one-step backward differences of the raw signed pedal and steering angle in degrees. Each signal uses previous-value hold at the 0.01 s grid times. Before quantization, a difference within `32 × ε × max(1, |x[t]|, |x[t−1]|)` of zero receives the label 0, where ε is machine epsilon for double precision. The other labels are −1 for a decrease and +1 for an increase.

Samples without continuous preceding history are excluded. The physical steering component retains the offline linear interpolation used in S3. All three S4 variants sample both signs as components of the joint state. Never recompute them from generated quantized controls.

To reuse the exact split produced by an S1–S3 run, pass its `split_manifest.csv`.

```powershell
python run_fourth_scenario.py --split-manifest "results/runs/run_ID/split_manifest.csv" --output "results/runs_s4"
```

Replace `run_ID` with the actual run directory. `--split-manifest` checks file integrity and is used instead of `--data`. The original experimental split contains restricted operational paths and is not distributed.

The S3 and S4 configurations share 1770 accepted training logs and 408 nonempty test logs. S4 requires valid preceding history, so their valid transition sets differ slightly. The additional labels change the prediction target; joint-state scores must be distinguished from physical-control scores. See [S4 diagnostics](docs/s4_results.md) and `results/s4_coverage_audit.json` for detailed results.

## Filtered matrices and baseline results

`models/` contains compact filtered MAT exports for **S1, S2, S3 and S4**. `models/manifest.json` identifies their SHA-256 checksums and experimental provenance. [The format guide](docs/model_format.md) and `models/format.json` describe one-based state IDs and compressed observed rows. MATLAB can load the files using `load`; these exports are not full Cartesian transition matrices.

| Configuration | Numeric sparse probability storage, MiB |
| --- | ---: |
| S1 | 6.58 |
| S2 | 9.51 |
| S3 | 98.57 |
| **S4** | **232.07** |

These values describe numeric probability/index buffers before MAT compression and exclude counts, decoders and process overhead. Sparse storage is smaller than the corresponding exact bands. Aggregate results are in `results/scenario_table.csv` and `results/baseline_table.csv`.

For S4, joint-state Brier is 0.3469 versus 0.6190 for holding and 0.3301 for the chain without speed. Decoded five-control accuracy rounds to 95.48% for both the filtered conditional model and holding; the unrounded results show no physical-action accuracy advantage. Zero-probability test outcomes make strict NLL infinite. Recorded-speed generation shows distributional and temporal discrepancies; coupled-vehicle behavior has not been validated.

Raw operational logs, internal directory names, per-log audit files and the original split manifest are not distributed. Reproducing the original fit requires those inputs. A new training run creates its own manifest locally.

## Verification

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python verify_models.py
```

The checks cover counting, discretization, filtering, normalization, band/permutation equivalence, evaluation, splitting and runner behavior. The baseline verifier checks hashes, indices and row normalization without accessing the original logs.

## Author and availability

Ildar Ahtamovich Akhmetshin — Moscow Polytechnic University; Innovation Center KAMAZ LLC.
Repository: https://github.com/ildarito/Markov-Chain-Driver

No open-source license has been selected for this release. Public visibility permits viewing; it does not itself grant a software or data license. No redistribution license for raw operational records is provided.
