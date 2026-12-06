"""Thread-pool map for API judges with retries on non-ok results."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable


def run_parallel(
    fn: Callable[[Any], dict], items: list[Any], workers: int, retries: int = 4, log_every: int = 200
) -> list[dict | None]:
    """Apply fn to items; a result counts as done when result["status"] == "ok". Failed items -> None."""

    def work(item):
        res: dict = {}
        for attempt in range(retries):
            res = fn(item)
            if res.get("status") == "ok":
                return res
            time.sleep(2 * (attempt + 1))
        print(f"FAILED after {retries} tries: {str(res.get('error', ''))[:160]}", flush=True)
        return None

    out: list[dict | None] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(work, items), 1):
            out.append(res)
            if i % log_every == 0 or i == len(items):
                ok = sum(r is not None for r in out)
                print(f"  {i}/{len(items)} ok={ok} {time.time() - t0:.0f}s", flush=True)
    return out
