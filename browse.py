"""
browse.py — просмотр содержимого коллекции Qdrant.

Запуск:
    python browse.py            # показать все векторы (id, score-метки, тексты)
    python browse.py 5          # показать первые 5
    python browse.py --stats    # только статистика
"""

import os
import sys

from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()

COLLECTION = os.getenv("QDRANT_COLLECTION", "nemo")
QDRANT_PATH = os.getenv("QDRANT_PATH") or ":memory:"

client = QdrantClient(path=QDRANT_PATH)


def show_stats() -> None:
    info = client.get_collection(COLLECTION)
    print(f"Коллекция: {COLLECTION}")
    print(f"Всего точек: {info.points_count}")


def show_points(limit: int) -> None:
    offset = None
    shown = 0
    while shown < limit:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=min(10, limit - shown),
            offset=offset,
            with_payload=True,
        )
        if not points:
            break
        for p in points:
            text = (p.payload or {}).get("text", "<нет текста>")
            cat = (p.payload or {}).get("category", "-")
            orig = (p.payload or {}).get("_orig_id", p.id)
            print(f"ID={orig:<8} [{cat}] {text}")
            shown += 1
        if offset is None:
            break


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--stats":
        show_stats()
    else:
        n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
        show_stats()
        print("-" * 60)
        show_points(n)
