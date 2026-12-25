# Heterogeneous distributed neural inference for moving object recognition

Code and aggregated measurements for the PhD dissertation of Bohdan Tsiunyk, Department of Electronic Computing Machines, Lviv Polytechnic National University:
"A heterogeneous system model and methods of distributed neural network computing for moving object recognition".

[Українською](README.uk.md)

## What is here

| Folder | Content | Dissertation |
|---|---|---|
| `cluster` | coordinator, agent, source, full chain with tiles, tile preparation, whole frames, TensorRT inference | chapters 2-4, 6 |
| `experiments` | shell scripts that run the series on the cluster | 2.9, 2.10, 3.5, 4.4, 5.4 |
| `analysis` | run metrics, confidence intervals, cluster bounds, frame filter check | chapters 2, 4 |
| `tiling` | MOT20 subset, decomposition, fusion rules, accuracy | chapter 3 |
| `partitioning` | crossing sets, feasibility criterion, model split between two nodes | chapter 5 |
| `simulation` | assignment policies, rules on shared traces | 4.3 |
| `data` | registry of 683 runs, metrics of every run, bounds computed before the series, tensor sizes, boxes before fusion | all chapters |
| `tables` | script that rebuilds the main tables from `data` | see below |

## Novelty items and code

| Item | Chapter | Key code |
|---|---|---|
| Model of the system: per-frame admission by measured state, coordinator recovery | 2 | `cluster/cluster.py`: `predict`, `choose`, `failover`, `watch_primary` |
| Frame decomposition and detection fusion | 3 | `tiling/decomposition_model.py`, `cluster/frame_chain.py`: `make_grid_tiles`, `merge` |
| Dynamic assignment of subtasks and capacity bounds | 4 | `cluster/frame_chain.py`: `plan`; `analysis/cluster_bounds.py` |
| Feasibility criterion for layer-wise partitioning | 5 | `partitioning/measure_split_points.py`: `crossing_sets`; `partitioning/split_criterion.py` |

## Rebuild the tables

Only Python 3.9 or newer is needed.

```
python tables/make_tables.py
python tables/make_tables.py 2.11 2.16 4.9
python analysis/cluster_bounds.py data/main/service_rates_119fps.json
python analysis/cluster_bounds.py data/e09_full_chain/bound.json --key rate --sources 1:8,1:8,1:4,1:6
python simulation/shared_traces.py
python simulation/shared_traces.py --sweep
python analysis/failover_counters.py
```

Rebuilt tables: 2.11, 2.12, 2.14, 2.16 (with paired t test and Holm correction), 3.11, 3.12, 3.14, 4.9, 4.10, 4.11, 4.12, 4.13, 5.6 (`make_tables.py`) and 4.8 (`shared_traces.py`). The confidence limits can differ from the dissertation by 0.1 because of rounding in the CSV files.

Fusion rules (table 3.9 and per-scene table 3.10) need `numpy`, `pycocotools`, `sahi`, `opencv-python` and the MOT20 annotations, which are not included:

```
python tiling/prepare_mot20.py --root datasets/MOT20 --out data/dts_a
python tiling/fusion_rules.py mk
python tiling/fusion_rules.py ev 1 2 3 4 5 native v1920
python tiling/fusion_statistics.py
python tiling/fusion_by_scene.py
```

Run the commands from the repository root. The boxes before fusion are in `data/fusion_data`, so no GPU is needed. `fusion_by_scene.py` takes about eight minutes on one CPU core.

## Data

The fields, denominators and time windows are described in [data/FIELDS.md](data/FIELDS.md). `data/failover_logs` holds the frame logs of all 21 runs with a coordinator failure, with times counted from the event.

`data/runs_registry.csv` lists all 683 cluster runs: experiment, rule, seed, offered rate, deadline, share of frames on time, goodput, latency and the dissertation table that uses the run. 679 runs carry a load; 4 service runs were made for accuracy and node timing. The 27 runs of the model split are listed separately in `data/e11_model_split/per_run.csv`.

Column meaning: `ontime_all` is the share of submitted frames whose result came within the deadline, `ontime_adm` is the same share among admitted frames, `goodput` is the number of frames on time per second.

Rule names:

| Name | Dissertation |
|---|---|
| `round_robin_cap4`, `round_robin_cap8` | Ц |
| `earliest_finish_cap4`, `earliest_finish_cap8` | НЗ with a queue limit of 4 or 8 |
| `earliest_finish_cap32` | НЗ 3/2: limit 3 on Orin NX, 2 on Orin Nano |
| `earliest_finish_capD` | НЗ with limits recomputed for the deadline |
| `least_outstanding_cap4` | НД |
| `least_loaded` | ЗГ |
| `rigid` | ЖІ |
| `proposed` | ЗП with the background term, gamma = 0.2 |
| `proposed_g0` | ЗП, gamma = 0 |
| `proposed_fin` | ЗПВ: gamma = 0, probe frame, limited service time |
| `proposed_finage` | ЗПВ with the frame age |

The registry holds valid series only; calibration runs are not counted. Two series were repeated. The first run of the slowed node series was discarded because a script error left the processors at 960 MHz instead of 1984 MHz. The first series with deadlines of 80 and 150 ms were discarded because the recomputed limits were derived from truncated numbers.

Raw per-frame logs of the other runs are not included because of their size. The simulation program of section 2.11 (admission and failures, published at Litteris et Artibus 2026) is not included.

## Hardware

Four Jetson Orin NX 16 GB (nx1 to nx4) and one Jetson Orin Nano 8 GB (nano1), gigabit switch, JetPack 7.2, TensorRT 10.16.2, YOLOv8s at 640 x 640 in FP16. Sources: MOT20-01, 02, 03, 05. Detections on MOT20 were computed on an RTX 3060.

## Notes

`partitioning/measure_split_points.py` counts one output tensor per layer and stops if a layer on a cut has several. In YOLOv8s every such layer has one output.

The files contain no comments. Names, messages and paths were unified for publication; the order of computation was not changed.

MOT20 frames and annotations belong to their authors and must be downloaded from the MOTChallenge site under its terms. Put them into `datasets/MOT20`; this folder is ignored by git.
