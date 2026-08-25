import csv
import json
import os


def save_time_stats_csv(out_path: str, time_summary: dict, total_time: float) -> None:
    """Write per-module timing statistics to a CSV file (UTF-8 BOM for Excel)."""
    with open(out_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Module Name', 'Total Time (s)', 'Count',
            'Avg Time (s)', 'Min Time (s)', 'Max Time (s)', 'Percentage (%)',
        ])
        if total_time is not None:
            writer.writerow([
                'TOTAL', f'{total_time:.4f}', '1',
                f'{total_time:.4f}', f'{total_time:.4f}', f'{total_time:.4f}', '100.00',
            ])
            writer.writerow([])

        for module_name, stats in sorted(time_summary.items(), key=lambda x: x[1]['total'], reverse=True):
            pct = (stats['total'] / total_time * 100) if total_time and total_time > 0 else 0.0
            writer.writerow([
                module_name,
                f'{stats["total"]:.4f}',
                str(stats['count']),
                f'{stats["avg"]:.4f}',
                f'{stats["min"]:.4f}',
                f'{stats["max"]:.4f}',
                f'{pct:.2f}',
            ])
    print(f"[INFO] Time statistics saved to: {out_path}")


def save_memory_stats_csv(out_path: str, memory_summary: dict,
                          memory_snapshots: list, memory_profiler) -> None:
    """Write memory profiling statistics to a CSV file (UTF-8 BOM for Excel)."""

    def _write_mem_block(writer, title, summary):
        writer.writerow([title])
        writer.writerow(['Metric', 'Value (MB)'])
        writer.writerow(['Initial Memory',  f'{summary.get("initial", 0):.2f}'])
        writer.writerow(['Final Memory',    f'{summary.get("final",   0):.2f}'])
        writer.writerow(['Peak Memory',     f'{summary.get("peak",    0):.2f}'])
        writer.writerow(['Memory Growth',   f'{summary.get("final", 0) - summary.get("initial", 0):.2f}'])
        writer.writerow(['Average Memory',  f'{summary.get("avg",     0):.2f}'])
        writer.writerow(['Min Memory',      f'{summary.get("min",     0):.2f}'])
        writer.writerow(['Max Memory',      f'{summary.get("max",     0):.2f}'])
        writer.writerow([])

    with open(out_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)

        cpu_summary = memory_summary.get('cpu', {})
        _write_mem_block(writer, 'CPU Memory Statistics', cpu_summary)

        if 'gpu' in memory_summary:
            _write_mem_block(writer, 'GPU Memory Statistics (Total)', memory_summary['gpu'])
            if 'gpu_devices' in memory_summary and memory_profiler.gpu_device_count > 0:
                for device_id in range(memory_profiler.gpu_device_count):
                    if device_id in memory_summary['gpu_devices']:
                        _write_mem_block(
                            writer,
                            f'GPU {device_id} Memory Statistics',
                            memory_summary['gpu_devices'][device_id],
                        )

        # Snapshot rows
        header = ['Module Name', 'Timestamp', 'CPU Memory (MB)', 'CPU Change (MB)']
        if memory_profiler.gpu_available:
            for device_id in range(memory_profiler.gpu_device_count):
                header += [f'GPU{device_id} Memory (MB)', f'GPU{device_id} Change (MB)']
        writer.writerow(header)

        prev_cpu = cpu_summary.get('initial', 0)
        prev_gpu = {}
        if 'gpu_devices' in memory_summary:
            for device_id in range(memory_profiler.gpu_device_count):
                if device_id in memory_summary['gpu_devices']:
                    prev_gpu[device_id] = memory_summary['gpu_devices'][device_id].get('initial', 0)

        for module_name, timestamp, cpu_mb, gpu_mem in memory_snapshots:
            cpu_change = cpu_mb - prev_cpu
            row = [module_name, f'{timestamp:.4f}', f'{cpu_mb:.2f}', f'{cpu_change:+.2f}']
            if memory_profiler.gpu_available:
                for device_id in range(memory_profiler.gpu_device_count):
                    gpu_mb = gpu_mem.get(device_id, {}).get('total', 0.0) if device_id in gpu_mem else 0.0
                    row += [f'{gpu_mb:.2f}', f'{gpu_mem.get(device_id, {}).get("total", 0.0) - prev_gpu.get(device_id, 0.0):+.2f}']
                    prev_gpu[device_id] = gpu_mb
            writer.writerow(row)
            prev_cpu = cpu_mb

    print(f"[INFO] Memory statistics saved to: {out_path}")


def save_performance_json(out_path: str, timer, memory_profiler) -> None:
    """Save a full performance snapshot as JSON (backup / post-analysis)."""
    stats_data = {
        'time_summary': timer.get_summary(),
        'total_time': timer.get_total_time(),
        'memory_summary': memory_profiler.get_summary(),
        'memory_snapshots': [
            {
                'module': name,
                'timestamp': ts,
                'cpu_memory_mb': cpu_mb,
                'gpu_memory_mb': {
                    device_id: gpu_info.get('total', 0.0)
                    for device_id, gpu_info in gpu_mem.items()
                } if gpu_mem else {},
            }
            for name, ts, cpu_mb, gpu_mem in memory_profiler.memory_snapshots
        ],
        'gpu_info': {
            'available': memory_profiler.gpu_available,
            'device_count': memory_profiler.gpu_device_count,
        },
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(stats_data, f, indent=2, ensure_ascii=False)
    print(f"[INFO] JSON backup saved to: {out_path}")


def save_performance_report(out_dir: str, timer, memory_profiler) -> None:
    """Save timing CSV, memory CSV, and JSON performance report to *out_dir*."""
    save_time_stats_csv(
        os.path.join(out_dir, "performance_time_stats.csv"),
        timer.get_summary(),
        timer.get_total_time(),
    )
    save_memory_stats_csv(
        os.path.join(out_dir, "performance_memory_stats.csv"),
        memory_profiler.get_summary(),
        memory_profiler.memory_snapshots,
        memory_profiler,
    )
    save_performance_json(
        os.path.join(out_dir, "performance_stats.json"),
        timer,
        memory_profiler,
    )
