from copy import deepcopy
from datetime import datetime
from glob import glob
import json
import multiprocessing as mp
import os
from shutil import copyfile
import sys
import time

import requests

import db

PROMETHEUS_READINGS_DIR = "/prometheus_readings"

prometheus_columns = [
    "cpu_utilization",
    "cpu_memory_total_bytes",
    "cpu_memory_used_bytes",
    "gpu_memory_total_bytes",
    "gpu_memory_used_bytes",
    "gpu_utilization",
]


class TritonMonitor:
    def __init__(
        self,
        hostname,
        server_type,
        port=8002,
        poll_interval_ms=100,
        file_stable_seconds=0.4,
    ):
        self.hostname = hostname
        self.type = server_type
        self.port = port
        self.poll_interval_ms = poll_interval_ms
        self.file_stable_seconds = file_stable_seconds
        self.stop_signal = mp.Value("H", 0)
        print("Monitor created!", file=sys.stderr)

    def get_system_metrics(self) -> dict:
        url = f"http://{self.hostname}:{self.port}/metrics"
        try:
            response = requests.get(url, timeout=5000)
            response.raise_for_status()
        except Exception:
            return {}

        data = {
            "cpu_utilization": 0.0,
            "cpu_memory_total_bytes": 0.0,
            "cpu_memory_used_bytes": 0.0,
            "gpu_memory_total_bytes": 0.0,
            "gpu_memory_used_bytes": 0.0,
            "gpu_utilization": 0.0,
        }

        try:
            json_resp = json.loads(response.text)
            if "cpu_usage_percent" in json_resp:
                cpu_raw = json_resp["cpu_usage_percent"]
                data["cpu_utilization"] = float(cpu_raw) / 100
            if "gpu_utilization_percent" in json_resp:
                gpu_raw = json_resp["gpu_utilization_percent"]
                data["gpu_utilization"] = float(gpu_raw) / 100
            if "ram_total_bytes" in json_resp:
                data["cpu_memory_total_bytes"] = float(json_resp["ram_total_bytes"])
            if "ram_used_bytes" in json_resp:
                data["cpu_memory_used_bytes"] = float(json_resp["ram_used_bytes"])
            if "vram_total_mb" in json_resp:
                val_mb = float(json_resp["vram_total_mb"])
                data["gpu_memory_total_bytes"] = val_mb * 1024 * 1024
            if "vram_used_mb" in json_resp:
                val_mb = float(json_resp["vram_used_mb"])
                data["gpu_memory_used_bytes"] = val_mb * 1024 * 1024
        except json.JSONDecodeError:
            gpu_util_values = []

            for line in response.text.splitlines():
                if line.startswith("#") or not line.strip():
                    continue

                key_part, value_part = line.rsplit(" ", 1)

                try:
                    value = float(value_part)
                except ValueError:
                    continue

                if "cpu_utilization" in key_part:
                    data["cpu_utilization"] = value
                elif "cpu_memory_total_bytes" in key_part:
                    data["cpu_memory_total_bytes"] = value
                elif "cpu_memory_used_bytes" in key_part:
                    data["cpu_memory_used_bytes"] = value
                elif "gpu_memory_total_bytes" in key_part:
                    data["gpu_memory_total_bytes"] += value
                elif "gpu_memory_used_bytes" in key_part:
                    data["gpu_memory_used_bytes"] += value
                elif "gpu_utilization" in key_part:
                    gpu_util_values.append(value)

            if gpu_util_values:
                data["gpu_utilization"] = sum(gpu_util_values) / len(gpu_util_values)

        return data


class VLLMMonitor:
    def __init__(
        self,
        hostname,
        server_type,
        port=8002,
        poll_interval_ms=100,
        file_stable_seconds=0.4,
    ):
        self.hostname = hostname
        self.type = server_type
        self.port = port
        self.poll_interval_ms = poll_interval_ms
        self.file_stable_seconds = file_stable_seconds
        self.stop_signal = mp.Value("H", 0)
        print(
            "VLLMMonitor created for!",
            self.hostname,
            self.type,
            self.port,
            file=sys.stderr,
        )

    def get_system_metrics(self) -> dict:
        url = f"http://{self.hostname}:{self.port}/metrics"
        try:
            response = requests.get(url, timeout=5000)
            response.raise_for_status()
        except requests.RequestException:
            return {}

        data = {
            "cpu_utilization": 0.0,
            "cpu_memory_total_bytes": 0.0,
            "cpu_memory_used_bytes": 0.0,
            "gpu_memory_total_bytes": 0.0,
            "gpu_memory_used_bytes": 0.0,
            "gpu_utilization": 0.0,
        }

        try:
            json_resp = json.loads(response.text)
            cpu_raw = json_resp.get("cpu_usage_percent", "0")
            data["cpu_utilization"] = str(float(cpu_raw) / 100)
            gpu_raw = json_resp.get("gpu_utilization_percent", "0")
            data["gpu_utilization"] = str(float(gpu_raw) / 100)
            data["cpu_memory_total_bytes"] = json_resp.get("ram_total_bytes", None)
            data["cpu_memory_used_bytes"] = json_resp.get("ram_used_bytes", "0")
            val_mb = float(json_resp.get("vram_total_mb", "0"))
            data["gpu_memory_total_bytes"] = str(val_mb * 1024 * 1024)
            val_mb = float(json_resp.get("vram_used_mb", "0"))
            data["gpu_memory_used_bytes"] = str(val_mb * 1024 * 1024)
        except json.JSONDecodeError as err:
            raise ValueError(f"Failed to decode JSON from {url}: {err}")

        return data


class ClusterMetricsMonitor:
    def __init__(
        self,
        triton_hosts,
        vllm_hosts,
        flask_hosts,
        metrics_port=8002,
        poll_interval_ms=3000,
    ):
        print("Starting clusters monitor", file=sys.stderr)
        self.poll_interval_ms = poll_interval_ms
        self.stop_signal = mp.Value("H", 0)
        self.monitors = {}
        for info in triton_hosts:
            host = info["hostname"]
            tp = info["servertype"]
            host_full_name = f"{host}_{tp}_{metrics_port}"
            self.monitors[host_full_name] = TritonMonitor(host, tp, metrics_port)
            print("New host:", host_full_name, file=sys.stderr)
        for info in vllm_hosts:
            host = info["hostname"]
            tp = info["servertype"]
            host_full_name = f"{host}_{tp}_{metrics_port}"
            self.monitors[host_full_name] = VLLMMonitor(host, tp, metrics_port)
            print("New host:", host_full_name, file=sys.stderr)
        for info in flask_hosts:
            host = info["hostname"]
            tp = info["servertype"]
            host_full_name = f"{host}_{tp}_8010"
            self.monitors[host_full_name] = VLLMMonitor(host, tp, port=8010)
            print("New host:", host_full_name, file=sys.stderr)

    def get_metrics(self):
        readings = {}
        for host, monitor in self.monitors.items():
            metrics = monitor.get_system_metrics()
            metrics["inference_type"] = monitor.type
            if type(monitor) == TritonMonitor:
                metrics["server_type"] = "triton"
            elif type(monitor) == VLLMMonitor:
                if monitor.port == 8010:
                    metrics["server_type"] = "flask"
                else:
                    metrics["server_type"] = "vllm"
            else:
                metrics["server_type"] = "other"
            readings[host] = metrics
        return readings

    def monitor_clusters(self, batch_time=24):
        metrics_batch = []
        last_save = time.time()

        monitor_columns = [
            "readings_time",
            "hostname",
            "server_type",
            "inference_type",
            "metrics_dict",
        ]
        sql_insert_cmd = (
            "INSERT INTO metrics ("
            + ", ".join(monitor_columns)
            + ") VALUES ("
            + ", ".join(["%s" for _ in monitor_columns])
            + ")"
        )

        while self.stop_signal.value == 0:
            now = time.time()
            now_dt = datetime.fromtimestamp(now)
            current_readings = self.get_metrics()
            for host_full_name, metrics in current_readings.items():
                if not metrics:
                    continue
                non_null_values = [
                    v
                    for v in metrics.values()
                    if v not in ["", "None", None, "[]", []]
                ]
                if len(non_null_values) == 0:
                    continue
                host = host_full_name.split("_")[0]
                row = {
                    "readings_time": now_dt,
                    "hostname": host,
                    "server_type": metrics["server_type"],
                    "inference_type": metrics["inference_type"],
                }
                row["metrics_dict"] = json.dumps(
                    {c: str(metrics.get(c, None)) for c in prometheus_columns},
                    ensure_ascii=False,
                    indent=0,
                )
                if '"None"' not in row["metrics_dict"]:
                    metrics_batch.append(row)

            if time.time() - last_save >= batch_time:
                if len(metrics_batch) > 0:
                    insert_tuples = [
                        tuple([m[c] for c in monitor_columns])
                        for m in metrics_batch
                    ]
                    try:
                        with db.db_transaction() as db_conn:
                            with db_conn.cursor() as cursor:
                                cursor.executemany(sql_insert_cmd, insert_tuples)
                        print(
                            "Monitor: Saving",
                            len(insert_tuples),
                            "readings",
                            file=sys.stderr,
                        )
                        metrics_batch = []
                        last_save = time.time()
                    except Exception as err:
                        print(
                            f"[CLUSTERS_MONITOR_DB] Erro ao salvar métricas no MariaDB: {err}",
                            file=sys.stderr,
                        )
                else:
                    last_save = time.time()

            operations_time = time.time() - now
            remaining_time = self.poll_interval_ms - operations_time * 1000
            if remaining_time > 0:
                time.sleep(remaining_time / 1000.0)

    def stop(self):
        self.stop_signal.value = 1


def start_clusters_monitor(triton_hosts, vllm_hosts, flask_hosts, metrics_port):
    monitor = ClusterMetricsMonitor(
        triton_hosts, vllm_hosts, flask_hosts, metrics_port=metrics_port
    )
    stop_signal = monitor.stop_signal

    monitor_process = mp.Process(target=monitor.monitor_clusters)
    monitor_process.start()
    print("Metrics Monitor started!", file=sys.stderr)

    return monitor, monitor_process, stop_signal


def read_all_prometheus_readings():
    readings = []
    for filename in glob(os.path.join(PROMETHEUS_READINGS_DIR, "*.tsv")):
        with open(filename, "r", encoding="utf-8") as f:
            readings.append(f.read())
    tsv_lines = []
    for reading in readings:
        lines = reading.split("\n")
        for rawline in lines:
            if not rawline.strip():
                continue
            parts = rawline.split("\t")
            line_with_cols = {
                prometheus_columns[i]: val
                for i, val in enumerate(parts)
                if i < len(prometheus_columns)
            }
            tsv_lines.append(line_with_cols)
    return tsv_lines