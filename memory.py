"""
Клиент для работы с векторной базой данных Qdrant.

Поддерживает: подключение, запись, чтение, поиск и удаление векторов.
Работает в локальном режиме (без Docker и без VPN) через встроенный HTTP-сервер.
"""

import os
import uuid
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

load_dotenv()


def _to_point_id(raw_id: Any) -> Any:
    """
    Привести произвольный ID к допустимому для Qdrant виду.

    Qdrant принимает только UUID или целые числа. Порядковые номера и
    произвольные строки превращаем в детерминированный UUID (стабильный:
    один и тот же исходный ID всегда даёт тот же UUID).
    """
    if isinstance(raw_id, int):
        return raw_id
    try:
        uuid.UUID(str(raw_id))
        return str(raw_id)
    except (ValueError, AttributeError):
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, str(raw_id)))


class QdrantMemory:
    """
    Клиент для хранения и поиска эмбеддингов в Qdrant.

    Args:
        collection_name (str): Название коллекции (аналог индекса Pinecone).
        dimension (int): Размерность векторов эмбеддингов.
        path (str | None): Путь к локальному хранилищу. Если None — in-memory режим.

    Examples:
        >>> client = QdrantMemory(collection_name="nemo", dimension=1536)
        >>> client.upsert_vectors([{"id": "1", "values": [0.1]*1536, "metadata": {"text": "hello"}}])
        >>> results = client.search_vectors([0.1]*1536, top_k=5)
    """

    def __init__(
        self,
        collection_name: str,
        dimension: int,
        path: Optional[str] = None,
    ):
        self.collection_name = collection_name
        self.dimension = dimension
        self.path = path
        # Локальный режим: встроенный HTTP-сервер (без Docker, без VPN)
        if path:
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Создаёт коллекцию, если её ещё нет."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={"vector": VectorParams(size=self.dimension, distance=Distance.COSINE)},
            )

    # ------------------------------------------------------------------
    # Запись
    # ------------------------------------------------------------------

    def upsert_vectors(self, vectors: List[Dict[str, Any]]) -> int:
        """
        Записать или обновить векторы.

        Args:
            vectors: список словарей {id, values, metadata}.

        Returns:
            Количество успешно обработанных векторов.
        """
        points = [
            PointStruct(
                id=_to_point_id(v["id"]),
                vector={"vector": v["values"]},
                payload={**v.get("metadata", {}), "_orig_id": str(v["id"])},
            )
            for v in vectors
        ]
        op = self.client.upsert(collection_name=self.collection_name, points=points)
        return op.status

    # ------------------------------------------------------------------
    # Чтение
    # ------------------------------------------------------------------

    def fetch(self, point_id: Any) -> Optional[Dict[str, Any]]:
        """Получить один вектор по ID."""
        results = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[_to_point_id(point_id)],
            with_payload=True,
            with_vectors=["vector"],
        )
        return results[0].model_dump() if results else None

    # ------------------------------------------------------------------
    # Поиск
    # ------------------------------------------------------------------

    def search_vectors(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Найти top_k ближайших векторов по косинусному сходству.

        Args:
            query_vector:  вектор-запрос.
            top_k:         количество результатов.
            filter_dict:   фильтр по метаданным.

        Returns:
            Список результатов {id, score, metadata, vector}.
        """
        query_filter = None
        if filter_dict:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filter_dict.items()
            ]
            query_filter = Filter(must=conditions)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using="vector",
            query_filter=query_filter,
            limit=top_k,
        )
        hits = response.points
        return [
            {
                "id": h.payload.get("_orig_id", h.id),
                "score": h.score,
                "metadata": h.payload,
                "vector": h.vector,
            }
            for h in hits
        ]

    # ------------------------------------------------------------------
    # Удаление
    # ------------------------------------------------------------------

    def delete_vector(self, point_id: Any) -> bool:
        """Удалить один вектор по ID."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=[_to_point_id(point_id)],
        )
        return True

    def clear_index(self) -> None:
        """Удалить все векторы из коллекции."""
        points, _ = self.client.scroll(collection_name=self.collection_name, limit=10000)
        if points:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=[p.id for p in points],
            )

    def get_stats(self) -> Dict[str, Any]:
        """Статистика коллекции."""
        info = self.client.get_collection(self.collection_name)
        return {
            "points_count": info.points_count,
            "vectors_count": getattr(info, "vectors_count", None),
            "indexed_vectors_count": getattr(info, "indexed_vectors_count", None),
        }
