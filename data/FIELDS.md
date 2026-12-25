# Fields of the data files

## runs_registry.csv

One row per cluster run, 683 rows.

| Field | Meaning |
|---|---|
| `id` | row number, 1 to 683 |
| `experiment`, `run` | stable key of the run; the pair is unique |
| `rule`, `seed` | placement rule or method, seed |
| `load_requested`, `offered_fps` | requested and actual rate, frames per second |
| `deadline_ms`, `background` | deadline; whether the background load was on |
| `submitted` | frames the sources captured and passed to sending |
| `ontime_all_pct` | share of submitted frames with a result within the deadline (P) |
| `ontime_admitted_pct` | the same share among admitted frames (G) |
| `goodput_fps` | frames on time per second; for `e13_decoding_threads/single_node` the processing rate of one node |
| `p50_ms`, `p95_ms` | latency from capture to result |
| `duplicates` | results recorded more than once for one frame; 0 in all runs |
| `table` | dissertation table that uses the run, `text` or `fig` if it is used in the text or in a figure |
| `source_file` | file with all metrics of the run; the row is found by `run`, or by node and threads for `single_node` |

Empty cells mean that the value does not exist for the run: the single node test measures only the processing rate, and the four service runs (`service_run_*`) were made for accuracy and node timing.

## Per run files

| Field | Meaning |
|---|---|
| `captured`, `submitted` | captured frames; frames passed to sending |
| `processed`, `rejected`, `lost`, `missing` | completed; refused by the coordinator; admitted without a result; no record |
| `ontime_all`, `ontime_adm` | P and G, % |
| `pre_`, `post_`, `post2_` | before the event, after the event, from two seconds after the event |
| `share_*`, `s_mean_*`, `clk_*` | per node: share of frames, mean service time, clock offset |

## Denominators and windows

`failover_counters.csv` is built by `analysis/failover_counters.py` from `failover_logs`. Time is counted from the event: SIGSTOP of the coordinator process or the reboot of its module.

| Window | Interval, s |
|---|---|
| `before` | from 10 s after the first frame to 0 |
| `after_all` | from 0 to the end of the run |
| `after_0_2s`, `after_from_2s` | 0 to 2; from 2 to the end |
| `after_0_5s`, `after_5_35s`, `after_from_5s` | 0 to 5; 5 to 35; from 5 to the end |

| Field | Meaning |
|---|---|
| `captured`, `passed`, `sent` | captured by the sources; passed the filter; written to the socket. `passed` exceeds `sent` by up to four frames per run, only while the sources switch to the standby |
| `no_record` | sent, but neither coordinator recorded the frame: lost in the stopped coordinator. In the window before the reboot it also counts the last 0.2 s of its log, which was not saved |
| `rejected`, `admitted`, `completed` | decisions of the coordinator and results |
| `not_completed` | `sent` minus `completed`: lost, rejected and admitted without a result |
| `ontime_source_clock` | result within 100 ms after capture, clocks of the source and the coordinator |
| `ontime_coordinator_clock` | result within 100 ms after arrival at the coordinator, one clock |
| `p_sent_pct`, `p_passed_pct`, `g_admitted_pct` | on time by the source clock among sent, passed and admitted frames |
| `first_result_s` | first result of the standby coordinator |

Table 2.14 uses `p_sent_pct`. The files `main/coordinator_freeze.csv` and `e06_coordinator_freeze/per_run.csv` were made by another script: their `ontime_all` divides by `passed`, and the window before the event starts at the first frame. This explains the differences of up to 0.05 points.

`e08_link_loss/nx1_reboot.csv`: `e2e_5_35` covers 5 to 35 s, `e2e_5s_end` covers 5 s to the end of the run, both by the source clock; `coord_5s_end` is the last window by the coordinator clock. The time server ran on nx1, so about 40 s after the reboot the clocks of the modules drifted apart, and the source clock is not valid at the end of the run. An earlier version of this file had one more column, `ontime_5_35s`. Its name was wrong: it held `e2e_5s_end` rounded to two digits.

The sources read frames from files at the moment of sending. While the socket of the stopped coordinator blocks, for up to 1.0 s, reading stops, and the frames of the pause are stamped later. A live camera would lose or delay these frames, so the shares in the windows that include the first two seconds are optimistic for live cameras.

## failover_logs

One file per run, one row per captured frame. Times are in milliseconds from the event; absolute times are removed. `coordinator` is `c1` (primary) or `c2` (standby), empty if no coordinator recorded the frame. `decision` is `send` or `reject`.
