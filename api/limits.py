"""How many requests a user may send per minute.

    limiter = RateLimiter(redis_client)       # or RateLimiter() without Redis
    if not limiter.allow("sam", 120): ...     # refuse with 429

It counts each user's requests in the current clock minute ("fixed window").
With Redis the count is shared by every web server, so running three web
servers does not triple the limit. Without Redis (one server on your own
computer) the count is kept in memory.

This only stops floods (a script hammering the server). How many videos
someone makes is limited by their credits, not by a count.
"""

import threading
import time


class RateLimiter:
    def __init__(self, client=None):
        self.redis = client
        self._counts: dict[str, int] = {}  # without Redis: "user:minute" -> requests so far
        self._lock = threading.Lock()

    def allow(self, user: str, per_minute: int) -> bool:
        minute = int(time.time() // 60)
        key = f"cinemorph:rate:{user}:{minute}"
        if self.redis is not None:
            count = self.redis.incr(key)
            if count == 1:
                self.redis.expire(key, 120)  # Redis forgets old minutes by itself
            return count <= per_minute

        with self._lock:
            if len(self._counts) > 10_000:  # forget old minutes
                self._counts = {k: v for k, v in self._counts.items() if k.endswith(f":{minute}")}
            self._counts[key] = self._counts.get(key, 0) + 1
            return self._counts[key] <= per_minute
