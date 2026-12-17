"""Bounded in-process cache for frozen vision features (no MLX dependency)."""

from collections import OrderedDict
from hashlib import sha256


def vision_feature_key(pixel_values, image_grid_thw) -> bytes | None:
    """Fingerprint the actual processor output, not mutable image paths/metadata."""
    h = sha256()
    for array in (pixel_values, image_grid_thw):
        try:
            view = memoryview(array)
        except TypeError:
            return None  # Unexpected processor type: compute normally without retaining it.
        if not view.c_contiguous:
            return None  # A non-contiguous array bypasses the cache instead of making a large copy.
        h.update(f"{view.format}|{view.shape}|{view.nbytes}\n".encode("ascii"))
        h.update(view.cast("B"))
    return h.digest()


class VisionFeatureCache:
    """LRU bounded by entry count and logical tensor bytes, not process footprint."""

    def __init__(self, max_entries: int, max_bytes: int):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("vision cache limits must be nonnegative")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries = OrderedDict()
        self.clear()

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.max_bytes > 0

    def get(self, key):
        if key is None or not self.enabled:
            return None
        if key not in self._entries:
            self.misses += 1
            return None
        self.hits += 1
        self._entries.move_to_end(key)
        return self._entries[key][0]

    def put(self, key, features):
        if key is None or not self.enabled:
            return
        size = int(features.nbytes)
        previous = self._entries.pop(key, None)
        if previous is not None:
            self.logical_bytes -= previous[1]
        if size > self.max_bytes:
            self.oversize += 1
            return
        while len(self._entries) >= self.max_entries or self.logical_bytes + size > self.max_bytes:
            _, (_, old_size) = self._entries.popitem(last=False)
            self.logical_bytes -= old_size
            self.evictions += 1
        self._entries[key] = (features, size)
        self.logical_bytes += size
        self.peak_logical_bytes = max(self.peak_logical_bytes, self.logical_bytes)
        self.peak_entries = max(self.peak_entries, len(self._entries))

    def clear(self):
        """Drop all retained arrays and start a new statistics interval."""
        self._entries.clear()
        self.logical_bytes = self.peak_logical_bytes = self.peak_entries = 0
        self.hits = self.misses = self.evictions = self.oversize = 0

    def stats(self) -> dict:
        return {
            "max_entries": self.max_entries,
            "max_logical_bytes": self.max_bytes,
            "entries": len(self._entries),
            "logical_bytes": self.logical_bytes,
            "peak_entries": self.peak_entries,
            "peak_logical_bytes": self.peak_logical_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "oversize": self.oversize,
        }
