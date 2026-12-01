"""Shared process-pool settings for the command-line computations."""

from argparse import ArgumentTypeError
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import cycle
import os


def available_cpus():
    if hasattr(os, 'process_cpu_count'):
        return os.process_cpu_count() or 1
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


WINDOWS_LIMIT = 61  # ProcessPoolExecutor's per-pool limit on Windows.
DEFAULT_WORKERS = available_cpus()


def add_workers_argument(parser):
    def worker_count(value):
        count = int(value)
        if count < 1:
            raise ArgumentTypeError('expected a positive worker count')
        return count

    parser.add_argument('--workers', type=worker_count, default=DEFAULT_WORKERS,
                        help=f'parallel worker processes (default: {DEFAULT_WORKERS}, 1 for serial)')


class WindowsProcessPools:
    def __init__(self, stack, workers):
        count = (workers + WINDOWS_LIMIT - 1) // WINDOWS_LIMIT
        size, extra = divmod(workers, count)
        pools = [stack.enter_context(ProcessPoolExecutor(size + (i < extra))) for i in range(count)]
        self.pools = cycle(pools)

    def submit(self, fn, *args):
        return next(self.pools).submit(fn, *args)

    def map(self, fn, *inputs):
        jobs = [self.submit(fn, *args) for args in zip(*inputs)]
        try:
            for job in jobs:
                yield job.result()
        finally:
            for job in jobs:
                job.cancel()


@contextmanager
def process_pool(workers, jobs=None):
    if jobs is not None:
        workers = min(workers, jobs)
    with ExitStack() as stack:
        if os.name == 'nt' and workers > WINDOWS_LIMIT:
            yield WindowsProcessPools(stack, workers)
        elif workers > 1:
            yield stack.enter_context(ProcessPoolExecutor(max_workers=workers))
        else:
            yield None


def map_jobs(pool, fn, *inputs):
    return (pool.map if pool is not None else map)(fn, *inputs)
