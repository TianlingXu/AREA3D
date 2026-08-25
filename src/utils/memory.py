try:
    import psutil
    import os as os_module

    PSUTIL_AVAILABLE = True
except ImportError:
    try:
        import resource
    except ImportError:
        resource = None
    PSUTIL_AVAILABLE = False

import time


class MemoryProfiler:
    """Track CPU and GPU memory usage per module."""

    def __init__(self):
        self.memory_snapshots = []
        self.process = None
        self.gpu_available = False
        self.gpu_device_count = 0

        if PSUTIL_AVAILABLE:
            self.process = psutil.Process(os_module.getpid())

        try:
            import torch

            if torch.cuda.is_available():
                self.gpu_available = True
                self.gpu_device_count = torch.cuda.device_count()
        except ImportError:
            pass

    def get_cpu_memory_mb(self):
        if PSUTIL_AVAILABLE and self.process is not None:
            try:
                mem_info = self.process.memory_info()
                return mem_info.rss / (1024 * 1024)
            except Exception:
                return 0.0
        if resource is not None:
            try:
                usage = resource.getrusage(resource.RUSAGE_SELF)
                return usage.ru_maxrss / 1024.0
            except Exception:
                return 0.0
        return 0.0

    def get_gpu_memory_mb(self):
        gpu_mem = {}
        if not self.gpu_available:
            return gpu_mem

        try:
            import torch

            for device_id in range(self.gpu_device_count):
                try:
                    allocated = torch.cuda.memory_allocated(device_id) / (1024 * 1024)
                    cached = torch.cuda.memory_reserved(device_id) / (1024 * 1024)
                    gpu_mem[device_id] = {
                        "allocated": allocated,
                        "cached": cached,
                        "total": cached,
                    }
                except Exception:
                    gpu_mem[device_id] = {"allocated": 0.0, "cached": 0.0, "total": 0.0}
        except Exception:
            pass

        return gpu_mem

    def snapshot(self, module_name):
        cpu_mb = self.get_cpu_memory_mb()
        gpu_mem = self.get_gpu_memory_mb()
        self.memory_snapshots.append((module_name, time.time(), cpu_mb, gpu_mem))
        return cpu_mb, gpu_mem

    def get_summary(self):
        if not self.memory_snapshots:
            return {}

        cpu_memories = [mem for _, _, mem, _ in self.memory_snapshots]

        gpu_totals = []
        for _, _, _, gpu_mem in self.memory_snapshots:
            total_gpu = sum(gpu_info.get("total", 0.0) for gpu_info in gpu_mem.values())
            gpu_totals.append(total_gpu)

        summary = {
            "cpu": {
                "min": min(cpu_memories) if cpu_memories else 0,
                "max": max(cpu_memories) if cpu_memories else 0,
                "avg": sum(cpu_memories) / len(cpu_memories) if cpu_memories else 0,
                "initial": self.memory_snapshots[0][2] if self.memory_snapshots else 0,
                "final": self.memory_snapshots[-1][2] if self.memory_snapshots else 0,
                "peak": max(cpu_memories) if cpu_memories else 0,
            }
        }

        if gpu_totals:
            summary["gpu"] = {
                "min": min(gpu_totals),
                "max": max(gpu_totals),
                "avg": sum(gpu_totals) / len(gpu_totals),
                "initial": gpu_totals[0] if gpu_totals else 0,
                "final": gpu_totals[-1] if gpu_totals else 0,
                "peak": max(gpu_totals),
            }

            if self.gpu_device_count > 0:
                summary["gpu_devices"] = {}
                for device_id in range(self.gpu_device_count):
                    device_totals = []
                    for _, _, _, gpu_mem in self.memory_snapshots:
                        if device_id in gpu_mem:
                            device_totals.append(gpu_mem[device_id].get("total", 0.0))
                        else:
                            device_totals.append(0.0)

                    if device_totals:
                        summary["gpu_devices"][device_id] = {
                            "min": min(device_totals),
                            "max": max(device_totals),
                            "avg": sum(device_totals) / len(device_totals),
                            "initial": device_totals[0],
                            "final": device_totals[-1],
                            "peak": max(device_totals),
                        }

        return summary

    def print_summary(self):
        if not self.memory_snapshots:
            print("\n[Memory] no snapshots recorded")
            return

        summary = self.get_summary()

        print("\n" + "=" * 80)
        print("Memory Report (CPU + GPU)")
        print("=" * 80)

        cpu_summary = summary.get("cpu", {})
        print("\n[CPU Memory]")
        print(f"  initial:  {cpu_summary.get('initial', 0):.2f} MB")
        print(f"  final:    {cpu_summary.get('final', 0):.2f} MB")
        print(f"  peak:     {cpu_summary.get('peak', 0):.2f} MB")
        print(f"  growth:   {cpu_summary.get('final', 0) - cpu_summary.get('initial', 0):.2f} MB")
        print(f"  average:  {cpu_summary.get('avg', 0):.2f} MB")
        print(f"  min:      {cpu_summary.get('min', 0):.2f} MB")
        print(f"  max:      {cpu_summary.get('max', 0):.2f} MB")

        if "gpu" in summary:
            gpu_summary = summary["gpu"]
            print("\n[GPU Memory — total across devices]")
            print(f"  initial:  {gpu_summary.get('initial', 0):.2f} MB")
            print(f"  final:    {gpu_summary.get('final', 0):.2f} MB")
            print(f"  peak:     {gpu_summary.get('peak', 0):.2f} MB")
            print(f"  growth:   {gpu_summary.get('final', 0) - gpu_summary.get('initial', 0):.2f} MB")
            print(f"  average:  {gpu_summary.get('avg', 0):.2f} MB")

            if "gpu_devices" in summary and self.gpu_device_count > 0:
                print("\n[Per-GPU Memory]")
                for device_id in range(self.gpu_device_count):
                    if device_id in summary["gpu_devices"]:
                        device_summary = summary["gpu_devices"][device_id]
                        print(f"  GPU {device_id}:")
                        print(f"    initial: {device_summary.get('initial', 0):.2f} MB")
                        print(f"    final:   {device_summary.get('final', 0):.2f} MB")
                        print(f"    peak:    {device_summary.get('peak', 0):.2f} MB")

        print("\nMemory snapshots by module:")
        header = f"{'Module':<40} {'CPU (MB)':<15}"
        if self.gpu_available:
            for device_id in range(self.gpu_device_count):
                header += f" {'GPU' + str(device_id) + ' (MB)':<15}"
        header += f" {'CPU Δ (MB)':<15}"
        print(header)
        print("-" * (40 + 15 * (2 + self.gpu_device_count + 1)))

        prev_cpu = cpu_summary.get("initial", 0)
        prev_gpu = {}
        if "gpu_devices" in summary:
            for device_id in range(self.gpu_device_count):
                if device_id in summary["gpu_devices"]:
                    prev_gpu[device_id] = summary["gpu_devices"][device_id].get("initial", 0)

        for module_name, timestamp, cpu_mb, gpu_mem in self.memory_snapshots:
            cpu_change = cpu_mb - prev_cpu
            cpu_change_str = f"{cpu_change:+.2f}" if cpu_change != 0 else "0.00"

            row = f"{module_name:<40} {cpu_mb:<15.2f}"
            if self.gpu_available:
                for device_id in range(self.gpu_device_count):
                    gpu_mb = gpu_mem.get(device_id, {}).get("total", 0.0) if device_id in gpu_mem else 0.0
                    row += f" {gpu_mb:<15.2f}"
            row += f" {cpu_change_str:<15}"

            print(row)
            prev_cpu = cpu_mb
            if self.gpu_available:
                for device_id in range(self.gpu_device_count):
                    if device_id in gpu_mem:
                        prev_gpu[device_id] = gpu_mem[device_id].get("total", 0.0)

        print("=" * 80)
