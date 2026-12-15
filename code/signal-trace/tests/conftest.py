"""Use the same libc feature detection as the unittest entrypoint."""
from pipeline.research_guard.offline_checks import portable_memfd

portable_memfd()
