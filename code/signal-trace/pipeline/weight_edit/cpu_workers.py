"""Shared workers for independent, bounded CPU work, not parallel reductions."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os


WORKERS = min(8, os.cpu_count() or 1)


@lru_cache(maxsize=1)
def pool():
    return ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix='weight-edit')
