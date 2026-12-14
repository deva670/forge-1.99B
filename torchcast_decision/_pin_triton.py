# Copyright 2026 Torchcast AI. Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE in this folder).
"""Deterministic Triton kernel selection for the linear-attention kernels.

Triton's autotuner times every candidate configuration on first use and keeps the fastest; timing noise can pick a
different configuration on a fresh cache, which changes the bf16 summation order and so the probabilities slightly
(up to ~0.03 on long prompts; answers unchanged).  This module replaces the timing with a fixed rule: every candidate is
run once (so configurations that do not compile or fit are still skipped), and the first valid candidate in the kernel's
own list wins.  Timings are never read from or written to the on-disk cache.  The same request then gives the same
probabilities on a cold or a warm machine of the same GPU type.  Set TC_TRITON_AUTOTUNE=1 to restore Triton's timing.
"""
import os

PINNED = False
if os.environ.get("TC_TRITON_AUTOTUNE", "0") != "1":
    try:
        from triton.runtime import autotuner as _at

        _orig_bench = _at.Autotuner._bench

        def _det_bench(self, *args, config, **meta):
            idx = float(self.configs.index(config)) if config in self.configs else 1e6
            saved = self._do_bench
            self._do_bench = lambda kernel_call, quantiles: (kernel_call(), [idx, idx, idx])[1]
            try:
                return _orig_bench(self, *args, config=config, **meta)
            finally:
                self._do_bench = saved

        def _no_disk_cache(self, tuning_key, configs, bench_fn):
            bench_fn()
            return False

        _at.Autotuner._bench = _det_bench
        _at.Autotuner.check_disk_cache = _no_disk_cache
        PINNED = True
    except Exception:          # triton missing (CPU / MLX backends): nothing to pin
        PINNED = False
