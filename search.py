"""
search.py — Пункт 3 ДЗ: поиск по смыслу в Qdrant.

Задаём несколько уникальных запросов, получаем эмбеддинг запроса через ProxyAPI
и находим top-N ближайших по смыслу фраз. Выводим ID, score и текст.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

from memory import QdrantMemory

load_dotenv()

client = OpenAI(
    base_url=os.getenv("PROXYAPI_BASE_URL", "https://api.proxyapi.ru/openai/v1"),
    api_key=os.getenv("PROXYAPI_KEY"),
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1536"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "nemo")
QDRANT_PATH = os.getenv("QDRANT_PATH") or None

TOP_K = 3

# 5 уникальных запросов — намеренно сформулированы иначе, чем фразы в базе,
# чтобы проверить поиск по СМЫСЛУ, а не по совпадению слов.
QUERIES = [
    "Какая машина стала символом контркультуры и хиппи?",
    "В каком автомобиле пассажиры могут пользоваться интернетом в дороге?",
    "У какого авто багажник расположен спереди?",
    "Какие компактные автомобили удобно парковать в городе?",
    "Какой автомобиль известен своей надёжностью и простотой обслуживания?",
]


def get_embedding(text: str) -> list[float]:
    """Вернуть вектор для текста через embedding-модель (ProxyAPI)."""
    response = client.embeddings.create(input=text, model=EMBEDDING_MODEL)
    return response.data[0].embedding


def main() -> None:
    mem = QdrantMemory(collection_name=COLLECTION, dimension=EMBEDDING_DIM, path=QDRANT_PATH)
    print(f"Коллекция '{COLLECTION}': {mem.get_stats()}\n")

    for q in QUERIES:
        print("=" * 70)
        print(f"ЗАПРОС: {q}")
        print("-" * 70)
        results = mem.search_vectors(get_embedding(q), top_k=TOP_K)
        for rank, r in enumerate(results, 1):
            text = r["metadata"].get("text", "<нет текста>")
            print(f"  {rank}. id={r['id']:<4} score={r['score']:.4f}  {text}")
        print()


if __name__ == "__main__":
    main()
