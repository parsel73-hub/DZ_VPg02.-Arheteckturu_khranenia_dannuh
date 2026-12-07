"""
test.py — тест подключения к Embedding API (ProxyAPI) и векторной базе Qdrant.

Пункт 1 домашнего задания:
  1. Создать индекс (коллекцию) в Qdrant.
  2. Подключить embedding-модель (text-embedding-3-small через ProxyAPI).
  3. Протестировать создание вектора.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

from memory import QdrantMemory

load_dotenv()

# --- Подключение к Embedding API через ProxyAPI ---------------------------
client = OpenAI(
    base_url=os.getenv("PROXYAPI_BASE_URL", "https://api.proxyapi.ru/openai/v1"),
    api_key=os.getenv("PROXYAPI_KEY"),
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1536"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "nemo")
QDRANT_PATH = os.getenv("QDRANT_PATH") or None


def get_embedding(text: str) -> list[float]:
    """Вернуть вектор (список чисел) для текста через embedding-модель."""
    response = client.embeddings.create(
        input=text,
        model=EMBEDDING_MODEL,
    )
    return response.data[0].embedding


if __name__ == "__main__":
    # 1. Подключаемся к коллекции (индексу) Qdrant, при необходимости создаём её
    mem = QdrantMemory(collection_name=COLLECTION, dimension=EMBEDDING_DIM, path=QDRANT_PATH)
    print(f"Коллекция '{COLLECTION}' готова. Статистика: {mem.get_stats()}")

    # 2-3. Тестируем создание вектора
    phrase = "Пицца Пепперони"
    embedding = get_embedding(phrase)
    print(f"Текст: {phrase!r}")
    print(f"Размерность вектора: {len(embedding)}")
    print(f"Первые 5 чисел: {embedding[:5]}")

    # Запишем тестовый вектор и найдём его же — сквозная проверка
    mem.upsert_vectors([
        {"id": "test-1", "values": embedding, "metadata": {"text": phrase, "category": "test"}}
    ])
    found = mem.search_vectors(embedding, top_k=1)
    print(f"Поиск по своему же вектору вернул: id={found[0]['id']}, score={found[0]['score']:.4f}")
    print("OK: embedding API (ProxyAPI) и Qdrant работают.")
