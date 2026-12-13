"""Stream the stub graph for a clear request with stream_mode='updates'."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_max_parallel_batches
from app.graph.workflow import build_graph


def main() -> None:
    graph = build_graph()
    initial_state = {"request_raw": "Data Analyst, Bangalore"}
    for update in graph.stream(
        initial_state,
        config={"max_concurrency": get_max_parallel_batches()},
        stream_mode="updates",
    ):
        for node_name, node_update in update.items():
            print(f"{node_name}: {node_update}")


if __name__ == "__main__":
    main()
