from functools import lru_cache

from churnops.config import get_settings


@lru_cache
def settings():
    return get_settings()
