"""
load_data.py — Пункт 2 ДЗ: загрузка векторных данных в Qdrant.

Берём набор фраз по одной теме (автомобили), получаем для каждой эмбеддинг
через ProxyAPI и записываем векторы в коллекцию Qdrant.
"""

import os
import time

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

# Фразы на тему «автомобили» (30 фактов)
PHRASES = [
    "Nissan Juke имеет необычный дизайн с разделённой оптикой на передней части кузова.",
    "Volkswagen Beetle, известный как «Жук», стал символом эпохи хиппи в 1960-х годах.",
    "Nissan Juke предлагает систему полного привода для уверенного вождения на бездорожье.",
    "Volkswagen Beetle выпускался с задним расположением двигателя в классической версии.",
    "У Nissan Juke в салоне есть точка доступа Wi-Fi для пассажиров.",
    "Volkswagen Beetle имеет округлые формы кузова, напоминающие жука.",
    "Nissan Juke оснащён компактным турбодвигателем с хорошей топливной экономичностью.",
    "Volkswagen Beetle в новом поколении получил передний привод и двигатель спереди.",
    "Nissan Juke — это компактный кроссовер, популярный в Европе.",
    "Volkswagen Beetle выпускался с 1938 по 2003 год в классическом варианте.",
    "Nissan Juke имеет высокую посадку водителя и хороший обзор.",
    "Volkswagen Beetle оснащался как механической, так и автоматической коробкой передач.",
    "Nissan Juke предлагает спортивный режим вождения для динамичной езды.",
    "Volkswagen Beetle известен своей надёжностью и простотой обслуживания.",
    "У Nissan Juke необычная форма задних фонарей в стиле бумеранга.",
    "Volkswagen Beetle стал одним из самых массовых автомобилей в истории.",
    "Nissan Juke оснащён мультимедийной системой с сенсорным экраном.",
    "Volkswagen Beetle имеет багажник спереди, так как двигатель сзади.",
    "Nissan Juke получил систему контроля слепых зон для безопасности.",
    "Volkswagen Beetle в версии Cabriolet имеет мягкую складывающуюся крышу.",
    "Nissan Juke предлагает панорамную крышу с электроприводом.",
    "Volkswagen Beetle участвовал в автоспорте и ралли-рейдах.",
    "Nissan Juke оснащён светодиодными фарами для лучшей видимости.",
    "Volkswagen Beetle имеет характерный округлый капот и крылья.",
    "Nissan Juke получил улучшенную шумоизоляцию салона.",
    "Volkswagen Beetle в России был популярен как первый автомобиль.",
    "Nissan Juke имеет компактные размеры, удобные для городской парковки.",
    "Volkswagen Beetle славится своей культовой коллекционной ценностью.",
    "Nissan Juke предлагает систему автоматического экстренного торможения.",
    "Volkswagen Beetle имеет узнаваемый силуэт, который не спутать с другими авто.",
]


def get_embedding(text: str) -> list[float]:
    """Вернуть вектор для текста через embedding-модель (ProxyAPI)."""
    response = client.embeddings.create(input=text, model=EMBEDDING_MODEL)
    return response.data[0].embedding


def main() -> None:
    mem = QdrantMemory(collection_name=COLLECTION, dimension=EMBEDDING_DIM, path=QDRANT_PATH)
    print(f"Коллекция '{COLLECTION}'. До загрузки: {mem.get_stats()}")

    vectors = []
    for i, phrase in enumerate(PHRASES):
        try:
            embedding = get_embedding(phrase)
        except Exception as e:
            print(f"[{i}] ошибка эмбеддинга: {e}")
            continue
        vectors.append({
            "id": i,
            "values": embedding,
            "metadata": {"text": phrase, "category": "auto"},
        })
        print(f"[{i}] ok: {phrase[:50]}...")
        time.sleep(0.3)  # пауза, чтобы не ловить 429

    mem.upsert_vectors(vectors)
    print(f"\nЗагружено векторов: {len(vectors)}")
    print(f"После загрузки: {mem.get_stats()}")


if __name__ == "__main__":
    main()
