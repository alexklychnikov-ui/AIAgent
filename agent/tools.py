import json
import os
import subprocess
from datetime import datetime
from typing import Any, Dict, Optional

import requests
from ddgs import DDGS
from langchain.tools import Tool, StructuredTool
from langchain_core.pydantic_v1 import BaseModel, Field


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEMORY_PATH = os.path.join(BASE_DIR, "agent", "memory.json")
SCHEDULE_PATH = os.path.join(BASE_DIR, "agent", "schedule.json")


def _safe_ensure_memory_file() -> None:
    os.makedirs(os.path.dirname(MEMORY_PATH), exist_ok=True)
    if not os.path.exists(MEMORY_PATH):
        with open(MEMORY_PATH, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)


def _safe_ensure_schedule_file() -> None:
    os.makedirs(os.path.dirname(SCHEDULE_PATH), exist_ok=True)
    if not os.path.exists(SCHEDULE_PATH):
        with open(SCHEDULE_PATH, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)


def append_memory_entry(user_input: str, agent_output: str, tool_usage: Optional[Dict[str, Any]] = None) -> None:
    _safe_ensure_memory_file()
    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, list):
                data = []
    except (json.JSONDecodeError, FileNotFoundError):
        data = []

    entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "user_input": user_input,
        "agent_output": agent_output,
        "tool_usage": tool_usage or {},
    }
    data.append(entry)
    with open(MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def web_search_ddg(query: str, max_results: int = 5) -> str:
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    if not results:
        return "Ничего не найдено."
    lines = []
    for r in results:
        title = r.get("title") or ""
        url = r.get("href") or r.get("url") or ""
        snippet = r.get("body") or r.get("description") or ""
        lines.append(f"- {title}\n  {url}\n  {snippet}")
    return "\n".join(lines)


def http_get(url: str, params_json: str = "") -> str:
    try:
        params = json.loads(params_json) if params_json else {}
    except json.JSONDecodeError:
        params = {}
    resp = requests.get(url, params=params, timeout=20)
    try:
        resp.raise_for_status()
    except requests.HTTPError as e:
        return f"HTTP ошибка: {e}"
    try:
        return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except ValueError:
        return resp.text


def file_read(path: str) -> str:
    abs_path = os.path.abspath(path)
    if not abs_path.startswith(BASE_DIR):
        return "Ошибка: доступ к файлам вне рабочей директории запрещён."
    if not os.path.exists(abs_path):
        return "Файл не найден."
    with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def file_write(path: str, content: str) -> str:
    abs_path = os.path.abspath(path)
    if not abs_path.startswith(BASE_DIR):
        return "Ошибка: запись файлов разрешена только внутри рабочей директории."
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Файл записан: {abs_path}"


FORBIDDEN_TERMINAL_TOKENS = [
    "rm ",
    " rm",
    "del ",
    " del",
    "rmdir",
    "format",
    "shutdown",
    "reboot",
    "mkfs",
]


def safe_terminal_run(command: str, timeout: int = 20) -> str:
    lower = command.lower()
    for token in FORBIDDEN_TERMINAL_TOKENS:
        if token in lower:
            return "Команда отклонена по соображениям безопасности."
    try:
        completed = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "Команда превысила лимит времени выполнения."
    out = completed.stdout.strip()
    err = completed.stderr.strip()
    code = completed.returncode
    result_parts = [f"Код возврата: {code}"]
    if out:
        result_parts.append("STDOUT:\n" + out)
    if err:
        result_parts.append("STDERR:\n" + err)
    return "\n\n".join(result_parts)


def geocode_city(city: str) -> Optional[Dict[str, Any]]:
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": city, "count": 1, "language": "ru", "format": "json"}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    results = data.get("results") or []
    if not results:
        return None
    return results[0]


def get_weather_for_city(city: str) -> str:
    geo = geocode_city(city)
    if not geo:
        return f"Не удалось найти координаты для города '{city}'."
    lat = geo["latitude"]
    lon = geo["longitude"]
    url = "https://api.open-meteo.com/v1/forecast"
    params = {"latitude": lat, "longitude": lon, "current_weather": "true", "timezone": "auto", "language": "ru"}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    current = data.get("current_weather") or {}
    temp = current.get("temperature")
    wind = current.get("windspeed")
    weather_code = current.get("weathercode")
    return (
        f"Погода в городе {city} (lat={lat}, lon={lon}):\n"
        f"- Температура: {temp} °C\n"
        f"- Ветер: {wind} км/ч\n"
        f"- Код условий: {weather_code}"
    )


def get_crypto_price(coin: str, currency: str) -> str:
    url = "https://api.coingecko.com/api/v3/simple/price"
    params = {"ids": coin.lower(), "vs_currencies": currency.lower()}
    resp = requests.get(url, params=params, timeout=15)
    try:
        resp.raise_for_status()
    except requests.HTTPError as e:
        return f"HTTP ошибка при запросе цены: {e}"
    data = resp.json()
    try:
        price = data[coin.lower()][currency.lower()]
    except Exception:
        return f"Не удалось найти цену для {coin} в {currency}."
    return f"Текущая цена {coin} в {currency}: {price}"


class CryptoPriceInput(BaseModel):
    coin: str = Field(
        ...,
        description="ID монеты для CoinGecko, например 'bitcoin', 'ethereum', 'solana'.",
    )
    currency: str = Field(
        ...,
        description="Целевая валюта, например 'usd', 'rub', 'eur'.",
    )


class FileWriteInput(BaseModel):
    path: str = Field(..., description="Путь к файлу (относительный к корню проекта или абсолютный).")
    content: str = Field(..., description="Содержимое, которое нужно записать в файл.")


class ScheduleCreateInput(BaseModel):
    title: str = Field(..., description="Краткое описание напоминания.")
    when: str = Field(
        ...,
        description="Когда напомнить (например, '01.11.2025 10:30' или 'завтра в 9:00').",
    )
    notes: Optional[str] = Field(
        None,
        description="Дополнительные заметки к напоминанию (необязательно).",
    )


class ScheduleListInput(BaseModel):
    show_completed: bool = Field(
        False,
        description="Показывать ли выполненные напоминания.",
    )


class ScheduleCompleteInput(BaseModel):
    id: str = Field(
        ...,
        description="Идентификатор напоминания (строка, которую вернул инструмент списка).",
    )


class FiatRateInput(BaseModel):
    base: str = Field(..., description="Базовая валюта, например 'USD', 'EUR', 'RUB'.")
    target: str = Field(..., description="Целевая валюта, например 'RUB', 'USD', 'EUR'.")


def _load_schedule() -> list[Dict[str, Any]]:
    _safe_ensure_schedule_file()
    try:
        with open(SCHEDULE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, list):
                return []
            return data
    except (json.JSONDecodeError, FileNotFoundError):
        return []


def _save_schedule(items: list[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(SCHEDULE_PATH), exist_ok=True)
    with open(SCHEDULE_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def schedule_add(title: str, when: str, notes: Optional[str] = None) -> str:
    items = _load_schedule()
    entry_id = f"{int(datetime.utcnow().timestamp())}_{len(items)}"
    entry: Dict[str, Any] = {
        "id": entry_id,
        "title": title,
        "when": when,
        "notes": notes or "",
        "created_at": datetime.utcnow().isoformat() + "Z",
        "completed": False,
        "completed_at": None,
    }
    items.append(entry)
    _save_schedule(items)
    return f"Напоминание создано (id={entry_id}): '{title}' на '{when}'."


def schedule_list(show_completed: bool = False) -> str:
    items = _load_schedule()
    if not items:
        return "У тебя пока нет ни одного напоминания."
    lines: list[str] = []
    for item in items:
        if not show_completed and item.get("completed"):
            continue
        status = "✓ выполнено" if item.get("completed") else "⏳ активно"
        line = (
            f"- id={item.get('id')}: {item.get('title')} "
            f"(когда: {item.get('when')}, статус: {status})"
        )
        notes = item.get("notes") or ""
        if notes:
            line += f"\n  Заметки: {notes}"
        lines.append(line)
    if not lines:
        return "Нет активных напоминаний."
    return "\n".join(lines)


def schedule_done(id: str) -> str:
    items = _load_schedule()
    for item in items:
        if str(item.get("id")) == str(id):
            if item.get("completed"):
                return f"Напоминание с id={id} уже отмечено выполненным."
            item["completed"] = True
            item["completed_at"] = datetime.utcnow().isoformat() + "Z"
            _save_schedule(items)
            return f"Напоминание с id={id} отмечено выполненным."
    return f"Не удалось найти напоминание с id={id}."


def get_fiat_rate(base: str, target: str) -> str:
    base_norm = base.upper().strip()
    target_norm = target.upper().strip()
    if base_norm == target_norm:
        return "Базовая и целевая валюты совпадают."
    url = "https://api.exchangerate.host/latest"
    params = {"base": base_norm, "symbols": target_norm}
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        return f"Не удалось получить курс валют: сетевая ошибка ({e})."
    try:
        data = resp.json()
    except ValueError:
        return "Не удалось разобрать ответ сервера о курсах валют."
    rates = data.get("rates") or {}
    rate = rates.get(target_norm)
    if rate is None:
        return f"Не удалось найти курс {base_norm} к {target_norm}."
    return f"Текущий курс {base_norm} к {target_norm}: {rate}"


def get_langchain_tools() -> list[Tool]:
    return [
        Tool(
            name="web_search",
            func=lambda q: web_search_ddg(q),
            description="Поиск информации в интернете через DuckDuckGo. Используй, когда нужен свежий контент или факты.",
        ),
        Tool(
            name="http_get",
            func=lambda args: http_get(args.get("url", ""), json.dumps(args.get("params") or {})),
            description="HTTP GET запрос. Ожидает словарь с ключами 'url' и необязательным 'params'.",
        ),
        Tool(
            name="file_read",
            func=file_read,
            description="Чтение файла из файловой системы. Аргумент — относительный или абсолютный путь внутри проекта.",
        ),
        StructuredTool.from_function(
            name="file_write",
            func=file_write,
            args_schema=FileWriteInput,
            description="Записать содержимое в файл. Укажи 'path' и 'content'.",
        ),
        Tool(
            name="terminal",
            func=safe_terminal_run,
            description="Запуск безопасных терминальных команд (без удаления, форматирования и т.п.). Аргумент — строка с командой.",
        ),
        Tool(
            name="weather",
            func=get_weather_for_city,
            description="Получить текущую погоду по названию города. Аргумент — строка с названием города на любом языке.",
        ),
        StructuredTool.from_function(
            name="schedule_add",
            func=schedule_add,
            args_schema=ScheduleCreateInput,
            description=(
                "Создать новое напоминание. Укажи 'title' (краткое описание), "
                "'when' (когда напомнить, строкой) и при необходимости 'notes'."
            ),
        ),
        StructuredTool.from_function(
            name="schedule_list",
            func=schedule_list,
            args_schema=ScheduleListInput,
            description=(
                "Показать список напоминаний. Можно указать флаг 'show_completed', "
                "чтобы включить выполненные напоминания."
            ),
        ),
        StructuredTool.from_function(
            name="schedule_done",
            func=schedule_done,
            args_schema=ScheduleCompleteInput,
            description="Отметить напоминание выполненным по его 'id'.",
        ),
        StructuredTool.from_function(
            name="crypto_price",
            func=get_crypto_price,
            args_schema=CryptoPriceInput,
            description=(
                "Получить цену криптовалюты. Укажи 'coin' (например, 'bitcoin') и "
                "'currency' (например, 'usd', 'rub')."
            ),
        ),
        StructuredTool.from_function(
            name="fiat_rate",
            func=get_fiat_rate,
            args_schema=FiatRateInput,
            description=(
                "Получить текущий курс обычных валют. Укажи 'base' (например, 'USD') и "
                "'target' (например, 'RUB', 'EUR')."
            ),
        ),
    ]

