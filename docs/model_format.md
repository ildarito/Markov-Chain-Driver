# Sparse transition probability matrices

Four model configurations, each with three transition probability matrix variants.

The table describes the filtered MAT files in `models/` (schema `vasiliy-observed-state-csr-v1`). Load with `scipy.io.loadmat(..., simplify_cells=True)` or MATLAB `load`.

| Field | Meaning |
| --- | --- |
| state_ids | Contiguous observed state IDs, 1 through N |
| state_ticks, state_values | N-by-D discrete tuples and physical signal values |
| driver_signal_names | Column order in the tuples |
| row_speed_bin, row_current_state | Lexicographically sorted keys (speed bin, current state ID) |
| row_start_1based | R+1 offsets into retained edges, first=1 and last=E+1 |
| target_state, probability, retained_count | Parallel E-element vectors for retained edges |
| initial_state_ids, initial_state_counts | Training initial-state distribution |
| dt, minimum_count | Sampling step in seconds and global training count threshold |
| speed_step_kmh, pedal_step_percent, steering_step_degrees | Quantization steps |
| configuration_json | Scenario configuration, without input-log paths |

For speed v use `e=floor(v/speed_step_kmh)`; a signed speed bin e represents `[e*step,(e+1)*step)`. It is not a one-based context ID. Find the observed row `(e,current_state_id)`; if none exists, hold the current state. For a found row r, sample one target using its normalized probability entries. MATLAB edge indices are `row_start_1based(r):row_start_1based(r+1)-1`. Python subtracts one from both offsets to form a half-open slice. Decode with `state_values(target_id,:)` in MATLAB or `state_values[target_id-1]` in Python. Advance at the saved dt; changing the sampling time does not preserve the learned process.

## Additional variants

The [matrix manifest](../models/variants.json) identifies the files for each configuration. The `n1` exports include the state IDs, tick tuples, initial state distribution and counts for all observed transitions. Both additional variants use `minimum_count = 0` because all positive counts qualify before any substitution.

The `n1_donor` exports contain the effective probability rows, including copied distributions for eligible rows as described in the [variant definitions](../README.md#transition-probability-matrices). Load these rows directly. Substitution has already been applied. The available fields are `schema`, `minimum_count`, `state_values`, `driver_signal_names`, `dt`, `speed_step_kmh`, `row_speed_bin`, `row_current_state`, `row_start_1based`, `target_state`, `probability` and `derivation`. The one-based row number in `state_values` gives the state ID. Use the matching `n1` file for `state_ticks` and original counts. A copied distribution adds no training observations.

Keep all three variants sparse. An absent row in the selected file always results in a hold.
