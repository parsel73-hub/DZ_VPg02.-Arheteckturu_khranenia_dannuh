# VPg02. Архитектуры хранения данных

Домашнее задание к уроку «Архитектуры хранения данных» (Модуль 8. Работа с памятью LLM).

Вместо Pinecone используется **Qdrant** (в РФ Pinecone недоступен без VPN).
Qdrant работает локально, без Docker и без VPN.
Эмбеддинги получаем через **ProxyAPI** (OpenAI-совместимый API).

## Стек

- Python 3.12
- `qdrant-client` — локальная векторная БД
- `openai` + ProxyAPI — генерация эмбеддингов (`text-embedding-3-small`, 1536 измерений)
- `python-dotenv` — ключи в `.env`

## Структура проекта

| Файл | Назначение |
|---|---|
| `test.py` | Тест создания вектора и записи в Qdrant (пункт 1 ДЗ) |
| `memory.py` | Клиент Qdrant: запись, чтение, поиск, удаление векторов |
| `.env` | Ключ ProxyAPI и настройки (не попадает в git) |
| `.env.example` | Шаблон настроек |
| `requirements.txt` | Зависимости |
| `qdrant_storage/` | Локальное хранилище Qdrant (создаётся автоматически) |

## Установка

```powershell
# 1. Создать и активировать виртуальное окружение
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Установить зависимости
# (pypi.org напрямую может быть недоступен - используем зеркало)
pip install -r requirements.txt --index-url https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

# 3. Настроить ключи
# Скопировать .env.example в .env и вписать свой ключ с https://proxyapi.ru
Copy-Item .env.example .env
notepad .env
```

Пример `.env`:

```env
PROXYAPI_KEY=sk-ваш_ключ
PROXYAPI_BASE_URL=https://api.proxyapi.ru/openai/v1
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536
QDRANT_COLLECTION=nemo
QDRANT_PATH=./qdrant_storage
```

## Как тестировать создание вектора (пункт 1 ДЗ)

### Шаг 1. Активировать окружение

```powershell
.\venv\Scripts\Activate.ps1
```

### Шаг 2. Запустить тест

```powershell
python test.py
```

### Шаг 3. Проверить вывод

Ожидаемый результат:

```text
Коллекция 'nemo' готова. Статистика: {'points_count': 1, ...}
Текст: 'Пицца Пепперони'
Размерность вектора: 1536
Первые 5 чисел: [-0.0136, -0.0430, -0.0288, 0.0093, 0.0482]
Поиск по своему же вектору вернул: id=test-1, score=1.0000
OK: embedding API (ProxyAPI) и Qdrant работают.
```

Что проверяет `test.py`:

1. **Индекс создан** — коллекция `nemo` существует (создаётся автоматически при первом запуске).
2. **Embedding-модель подключена** — запрос `text-embedding-3-small` через ProxyAPI вернул вектор.
3. **Вектор создан** — размерность 1536 числа.
4. **Сквозная проверка** — вектор записан в Qdrant и найден поиском по себе (`score=1.0` — полное совпадение).

### Шаг 4. (опционально) Проверить свой текст

Открыть `test.py`, поменять фразу и перезапустить:

```python
phrase = "Любой ваш текст"
```

### Возможные ошибки

| Ошибка | Причина | Решение |
|---|---|---|
| `RateLimitError: 429` | Лимит/баланс ProxyAPI | Создать новый ключ или пополнить баланс в личном кабинете |
| `PROXYAPI_KEY` пустой | Не создан `.env` | `Copy-Item .env.example .env` и вписать ключ |
| `ImportError: sys.meta_path is None` в конце | Известный баг `qdrant_client` при завершении Python | Игнорировать — данные сохранены, всё работает |

## Статус домашнего задания

- [x] 1. Pinecone-проект (Qdrant): индекс создан, embedding-модель подключена, создание вектора протестировано
- [ ] 2. Загрузить не менее 20 фраз
- [ ] 3. Поиск по смыслу: 3–5 запросов
- [ ] 4. Оформить результат
