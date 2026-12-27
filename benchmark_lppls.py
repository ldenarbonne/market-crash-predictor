"""Small rolling LPPLS benchmark"""
from statistics import median
from time import perf_counter, process_time
import tracemalloc

import numpy as np
import pandas as pd

from crashlab.lppls import rolling_confidence


def measure(label, run, check):
    """Check a warm-up, three timed runs and a separate allocation pass."""
    reference = run()
    elapsed, cpu = [], []
    for _ in range(3):
        start = perf_counter()
        tick = process_time()
        result = run()
        cpu.append(process_time() - tick)
        elapsed.append(perf_counter() - start)
        check(result, reference)
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    check(result, reference)
    print(f"{label}: wall {median(elapsed)*1000:.2f} ms, "
          f"CPU {median(cpu)*1000:.2f} ms, Python peak {peak/2**20:.2f} MiB")
    return reference


def main():
    rng = np.random.default_rng(42)
    close = pd.Series(
        100 * np.exp(rng.normal(0.001, 0.01, 180).cumsum()),
        index=pd.bdate_range("2020-01-01", periods=180),
    )
    dense = None
    for step in (5, 10):
        def run():
            return rolling_confidence(
                close, lookback=21, step=step,
                min_window=125, max_window=150, window_step=25,
            )

        frame = measure(f"step={step}", run, pd.testing.assert_frame_equal)
        expected = close.index[-21::step]
        pd.testing.assert_index_equal(frame.index, expected, check_names=False)
        if not frame["n_fits"].eq(2).all():
            raise ValueError("Expected two window fits per endpoint")
        if dense is None:
            dense = frame
        else:
            pd.testing.assert_frame_equal(frame, dense.loc[frame.index], check_freq=False)
        print(f"  {len(frame)} endpoints, {frame['n_fits'].sum()} fits")


if __name__ == "__main__":
    main()
