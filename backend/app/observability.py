from __future__ import annotations

import json
import logging
import math
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any

from .models import LatencySummary, MetricsSummary


LOGGER = logging.getLogger("evidence_lens")
if not LOGGER.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(handler)
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


def log_event(event: str, **fields: Any) -> None:
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    LOGGER.info(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(math.ceil(percentile * len(ordered)) - 1, 0)
    return ordered[index]


class MetricsRegistry:
    """Small process-local summary for development and portfolio observability."""

    def __init__(self, sample_limit: int = 1_000) -> None:
        self.started_at = datetime.now(timezone.utc)
        self.requests_total = 0
        self.queries_total = 0
        self.errors_total = 0
        self.fallbacks_total = 0
        self._latencies: deque[float] = deque(maxlen=sample_limit)
        self._lock = threading.Lock()

    def record_request(
        self,
        *,
        status_code: int,
        elapsed_ms: float,
        is_query: bool,
        fallback_count: int,
    ) -> None:
        with self._lock:
            self.requests_total += 1
            self.queries_total += int(is_query)
            self.errors_total += int(status_code >= 400)
            self.fallbacks_total += fallback_count
            self._latencies.append(elapsed_ms)

    def snapshot(self, embedding_provider: str) -> MetricsSummary:
        with self._lock:
            latencies = list(self._latencies)
            return MetricsSummary(
                started_at=self.started_at,
                requests_total=self.requests_total,
                queries_total=self.queries_total,
                errors_total=self.errors_total,
                fallbacks_total=self.fallbacks_total,
                latency_ms=LatencySummary(
                    p50=_percentile(latencies, 0.50),
                    p95=_percentile(latencies, 0.95),
                    maximum=max(latencies, default=0.0),
                ),
                embedding_provider=embedding_provider,
            )
