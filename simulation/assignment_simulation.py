import random
import statistics
import time
import json
import csv
import numpy as np
from scipy.optimize import linear_sum_assignment

random.seed(42)
np.random.seed(42)
PROFILES = {
    "orin_nx": dict(compute_ms=4.13, jitter=0.15), "orin_nano": dict(
        compute_ms=4.57, jitter=0.15)
}
LAN_LATENCY_MS = 0.3
LAN_BW_MBPS = 900
UNIFORM_GRID_FRAGMENTS = 10
ADAPTIVE_FRAGMENTS_MEAN = 8.0
FRAGMENT_SIZE_KB = (30, 80)
W_COMPUTE, W_QUEUE, W_NET = (1.0, 1.0, 1.0)
SPLIT_TENSOR_KB = 800

class Node:
    def __init__(self, name, kind, extra_latency_ms=0.0):
        self.name = name
        self.kind = kind
        self.profile = PROFILES[kind]
        self.free_at = 0.0
        self.busy_ms = 0.0
        self.tasks_done = 0
        self.bytes_in = 0.0
        self.extra_latency_ms = extra_latency_ms

    def queue_wait_estimate(self, now):
        return max(0.0, self.free_at - now)

    def service_time(self):
        mean = self.profile["compute_ms"]
        jit = self.profile["jitter"]
        return max(0.1, random.gauss(mean, mean * jit))

    def submit(self, now, size_kb):
        net_ms = LAN_LATENCY_MS + self.extra_latency_ms + size_kb * 8 / 1000 / LAN_BW_MBPS * 1000
        arrive = now + net_ms
        start = max(arrive, self.free_at)
        svc = self.service_time()
        end = start + svc
        wait = start - arrive
        self.free_at = end
        self.busy_ms += svc
        self.tasks_done += 1
        self.bytes_in += size_kb
        completion = end + LAN_LATENCY_MS
        return dict(node=self.name, arrive=arrive, start=start, wait=wait, svc=svc, end=end,
                    completion=completion, net_ms=net_ms)

def cost(node, now, size_kb):
    net_ms = LAN_LATENCY_MS + node.extra_latency_ms + size_kb * 8 / 1000 / LAN_BW_MBPS * 1000
    q_ms = node.queue_wait_estimate(now)
    c_ms = node.profile["compute_ms"]
    return W_COMPUTE * c_ms + W_QUEUE * q_ms + W_NET * net_ms

def run_scenario(policy, decomposition, n_workers, duration_s=20.0, fps=15.0):
    workers = [Node(f"worker{i + 1}", "orin_nx") for i in range(n_workers)]
    rr_idx = 0
    frame_records = []
    fragment_records = []
    n_frames = int(duration_s * fps)
    for f in range(n_frames):
        frame_t = 1000.0 * f / fps
        if decomposition == "uniform":
            k = UNIFORM_GRID_FRAGMENTS
        else:
            k = max(1, int(round(random.gauss(ADAPTIVE_FRAGMENTS_MEAN, 1.0))))
        completions = []
        for _ in range(k):
            size_kb = random.uniform(*FRAGMENT_SIZE_KB)
            if policy == "round_robin":
                node = workers[rr_idx % len(workers)]
                rr_idx += 1
            else:
                node = min(workers, key=lambda n: cost(n, frame_t, size_kb))
            rec = node.submit(frame_t, size_kb)
            rec["frame"] = f
            fragment_records.append(rec)
            completions.append(rec["completion"])
        frame_latency_ms = max(completions) - frame_t if completions else None
        frame_records.append(dict(frame=f, k=k, latency_ms=frame_latency_ms))
    lat = [r["latency_ms"] for r in frame_records if r["latency_ms"] is not None]
    util = {w.name: 100.0 * w.busy_ms / (duration_s * 1000) for w in workers}
    total_bytes_kb = sum((w.bytes_in for w in workers))
    return dict(
        policy=policy, decomposition=decomposition, n_workers=n_workers,
        mean_latency_ms=statistics.mean(lat), p50_ms=statistics.median(lat), p95_ms=np.percentile(
            lat, 95), p99_ms=np.percentile(lat, 99), mean_fragments_per_frame=statistics.mean(
                (r["k"] for r in frame_records)), utilization_pct=util,
        total_network_kb=total_bytes_kb, achieved_fps=len(frame_records) / duration_s)

def run_centralized_baseline(duration_s=20.0, fps=15.0):
    node = Node("single_nx", "orin_nx")
    n_frames = int(duration_s * fps)
    lat = []
    for f in range(n_frames):
        frame_t = 1000.0 * f / fps
        size_kb = random.uniform(150, 300)
        rec = node.submit(frame_t, size_kb)
        lat.append(rec["completion"] - frame_t)
    return dict(policy="centralized_single_node", decomposition="none", n_workers=1,
                mean_latency_ms=statistics.mean(lat), p50_ms=statistics.median(lat),
                p95_ms=np.percentile(lat, 95), p99_ms=np.percentile(
                    lat, 99), mean_fragments_per_frame=1.0, utilization_pct={
                        "single_nx": 100.0 * node.busy_ms / (duration_s * 1000)
                    }, total_network_kb=node.bytes_in, achieved_fps=n_frames / duration_s)

def run_split_inference_comparison():
    full_ms = PROFILES["orin_nx"]["compute_ms"]
    stage1_ms = full_ms * 0.5
    stage2_ms = full_ms * 0.5
    hop_ms = LAN_LATENCY_MS + SPLIT_TENSOR_KB * 8 / 1000 / LAN_BW_MBPS * 1000
    centralized_latency = full_ms
    centralized_throughput_fps = 1000.0 / full_ms
    split_latency = stage1_ms + hop_ms + stage2_ms + LAN_LATENCY_MS
    split_bottleneck = max(stage1_ms, stage2_ms + hop_ms)
    split_throughput_fps = 1000.0 / split_bottleneck
    breakeven_hop_ms = stage1_ms
    breakeven_transfer_ms = max(0.0, breakeven_hop_ms - LAN_LATENCY_MS)
    breakeven_tensor_kb = breakeven_transfer_ms * LAN_BW_MBPS * 1000 / 8 / 1000
    return dict(
        centralized_latency_ms=centralized_latency,
        centralized_throughput_fps=centralized_throughput_fps, split_latency_ms=split_latency,
        split_throughput_fps=split_throughput_fps, added_latency_pct=100 *
        (split_latency - centralized_latency) / centralized_latency, throughput_gain_pct=100 *
        (split_throughput_fps - centralized_throughput_fps) / centralized_throughput_fps,
        hop_ms=hop_ms, assumed_tensor_kb=SPLIT_TENSOR_KB, breakeven_tensor_kb=breakeven_tensor_kb)

def run_heterogeneous_contention(fps=85.0, duration_s=15.0):
    results = {}
    for policy in ("round_robin", "dynamic_cost"):
        workers = [
            Node("worker_nx1", "orin_nx"),
            Node("worker_nx2", "orin_nx"),
            Node("worker_nano", "orin_nano")
        ]
        rr_idx = 0
        n_frames = int(duration_s * fps)
        frame_lat = []
        for f in range(n_frames):
            frame_t = 1000.0 * f / fps
            k = max(1, int(round(random.gauss(ADAPTIVE_FRAGMENTS_MEAN, 1.0))))
            completions = []
            for _ in range(k):
                size_kb = random.uniform(*FRAGMENT_SIZE_KB)
                if policy == "round_robin":
                    node = workers[rr_idx % len(workers)]
                    rr_idx += 1
                else:
                    node = min(workers, key=lambda n: cost(n, frame_t, size_kb))
                rec = node.submit(frame_t, size_kb)
                completions.append(rec["completion"])
            frame_lat.append(max(completions) - frame_t)
        results[policy] = dict(
            mean_latency_ms=statistics.mean(frame_lat), p95_ms=np.percentile(frame_lat, 95),
            utilization_pct={w.name: 100.0 * w.busy_ms / (duration_s * 1000) for w in workers})
    return results

def run_link_degradation(fps=20.0, duration_s=12.0, degrade_extra_ms=35.0):
    results = {}
    for policy in ("round_robin", "dynamic_cost"):
        workers = [
            Node("worker1", "orin_nx"),
            Node("worker2", "orin_nx"),
            Node("worker3", "orin_nx")
        ]
        rr_idx = 0
        n_frames = int(duration_s * fps)
        before, after = ([], [])
        for f in range(n_frames):
            frame_t = 1000.0 * f / fps
            degraded = f > n_frames // 2
            workers[1].extra_latency_ms = degrade_extra_ms if degraded else 0.0
            k = max(1, int(round(random.gauss(ADAPTIVE_FRAGMENTS_MEAN, 1.0))))
            completions = []
            for _ in range(k):
                size_kb = random.uniform(*FRAGMENT_SIZE_KB)
                if policy == "round_robin":
                    node = workers[rr_idx % len(workers)]
                    rr_idx += 1
                else:
                    node = min(workers, key=lambda n: cost(n, frame_t, size_kb))
                rec = node.submit(frame_t, size_kb)
                completions.append(rec["completion"])
            lat = max(completions) - frame_t
            (after if degraded else before).append(lat)
        results[policy] = dict(
            before_mean_ms=statistics.mean(before), after_mean_ms=statistics.mean(after),
            degraded_node_share_pct=100.0 * workers[1].tasks_done / sum((w.tasks_done
                                                                         for w in workers)))
    return results

def measure_assignment_complexity(task_counts, n_nodes=4, repeats=5):
    results = []
    for n_tasks in task_counts:
        greedy_times = []
        hungarian_times = []
        for _ in range(repeats):
            cost_matrix = np.random.uniform(1, 10, size=(n_tasks, n_nodes))
            t0 = time.perf_counter()
            for row in cost_matrix:
                _ = int(np.argmin(row))
            greedy_times.append((time.perf_counter() - t0) * 1000)
            square = np.tile(cost_matrix, (1, n_tasks // n_nodes + 1))[:, :n_tasks]
            t0 = time.perf_counter()
            linear_sum_assignment(square)
            hungarian_times.append((time.perf_counter() - t0) * 1000)
        results.append(
            dict(n_tasks=n_tasks, greedy_ms=statistics.mean(greedy_times),
                 hungarian_ms=statistics.mean(hungarian_times)))
    return results

if __name__ == "__main__":
    out = {}
    out["centralized"] = run_centralized_baseline()
    out["uniform_round_robin"] = run_scenario("round_robin", "uniform", 3)
    out["uniform_dynamic"] = run_scenario("dynamic_cost", "uniform", 3)
    out["adaptive_round_robin"] = run_scenario("round_robin", "adaptive", 3)
    out["adaptive_dynamic"] = run_scenario("dynamic_cost", "adaptive", 3)
    out["scalability"] = [run_scenario("dynamic_cost", "adaptive", n) for n in (1, 2, 3)]
    out["split_inference"] = run_split_inference_comparison()
    out["heterogeneous_contention"] = run_heterogeneous_contention()
    out["link_degradation"] = run_link_degradation()
    out["assignment_complexity"] = measure_assignment_complexity([10, 25, 50, 100, 200, 400, 800],
                                                                 n_nodes=4)
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
