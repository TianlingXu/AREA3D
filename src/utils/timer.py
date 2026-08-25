import time


class Timer:
    """Track wall-clock time per module."""

    def __init__(self):
        self.timings = {}
        self.starts = {}
        self.total_start = None
        self.total_end = None

    def start_total(self):
        self.total_start = time.time()

    def end_total(self):
        self.total_end = time.time()

    def start(self, module_name):
        self.starts[module_name] = time.time()

    def end(self, module_name):
        if module_name not in self.starts:
            print(f"[Timer] warning: module '{module_name}' was never started")
            return

        elapsed = time.time() - self.starts[module_name]
        if module_name not in self.timings:
            self.timings[module_name] = []
        self.timings[module_name].append(elapsed)
        del self.starts[module_name]
        return elapsed

    def add(self, module_name, elapsed_time):
        if module_name not in self.timings:
            self.timings[module_name] = []
        self.timings[module_name].append(elapsed_time)

    def get_total_time(self):
        if self.total_start is None or self.total_end is None:
            return None
        return self.total_end - self.total_start

    def get_summary(self):
        summary = {}
        for module_name, times in self.timings.items():
            summary[module_name] = {
                "total": sum(times),
                "count": len(times),
                "avg": sum(times) / len(times) if times else 0,
                "min": min(times) if times else 0,
                "max": max(times) if times else 0,
            }
        return summary

    def print_summary(self):
        total_time = self.get_total_time()
        summary = self.get_summary()

        print("\n" + "=" * 80)
        print("Timing Report (Wall-clock)")
        print("=" * 80)

        if total_time is not None:
            print(f"\nTotal elapsed: {total_time:.2f} s ({total_time / 60:.2f} min)")

        if summary:
            print("\nPer-module timing:")
            print(
                f"{'Module':<40} {'Total (s)':<15} {'Count':<10} "
                f"{'Avg (s)':<15} {'Min (s)':<15} {'Max (s)':<15}"
            )
            print("-" * 110)

            sorted_modules = sorted(summary.items(), key=lambda x: x[1]["total"], reverse=True)

            for module_name, stats in sorted_modules:
                print(
                    f"{module_name:<40} {stats['total']:<15.2f} {stats['count']:<10} "
                    f"{stats['avg']:<15.4f} {stats['min']:<15.4f} {stats['max']:<15.4f}"
                )

            if total_time is not None and total_time > 0:
                print("\nTime share by module:")
                print(f"{'Module':<40} {'Share (%)':<15} {'Cumulative (%)':<15}")
                print("-" * 70)
                cumulative = 0.0
                for module_name, stats in sorted_modules:
                    percentage = (stats["total"] / total_time) * 100
                    cumulative += percentage
                    print(f"{module_name:<40} {percentage:<15.2f} {cumulative:<15.2f}")

        print("=" * 80)
