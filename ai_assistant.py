"""Работа с локальным ИИ через Ollama: статус, управление памятью и генерация рецептов."""
import re
import requests

OLLAMA_URL = "http://127.0.0.1:11434"
MODEL_NAME = "qwen2.5:7b"

# Отключаем системные прокси для локальных запросов к Ollama (VPN не мешает)
local_session = requests.Session()
local_session.trust_env = False


def ollama_status():
    try:
        r = local_session.get(f"{OLLAMA_URL}/api/ps", timeout=3)
        r.raise_for_status()
        data = r.json()
        models = data.get("models", [])
        if not models:
            return False, "Модель не загружена в память"
        for m in models:
            if m.get("name", "").startswith(MODEL_NAME):
                vram = float(m.get("size_vram", 0)) / (1024 ** 3)
                return True, f"Модель {m.get('name')} активна, VRAM: {vram:.2f} ГБ"
        return False, "Модель не загружена в память"
    except Exception as e:
        return False, f"Ollama недоступна ({type(e).__name__}). Запущено ли приложение Ollama?"


def ollama_set_keep_alive(keep_alive):
    try:
        r = local_session.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": MODEL_NAME,
                "prompt": "" if keep_alive == 0 else "Ответь одним словом: ок",
                "stream": False,
                "keep_alive": keep_alive,
            },
            timeout=300,
        )
        r.raise_for_status()
        return True, ""
    except Exception as e:
        return False, str(e)


def clean_ai_text(text: str) -> str:
    """Убирает китайские/японские иероглифы и мусорные вступления."""
    m = re.search(r'(Название\s*:.*)', text, flags=re.S | re.I)
    if m:
        text = m.group(1)

    text = re.sub(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]+', ' ', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def ai_generate_recipe(ingredients, keep_loaded=False):
    system_prompt = (
        "Ты — русскоязычный шеф-повар и кулинарный ассистент. "
        "Отвечай ИСКЛЮЧИТЕЛЬНО на русском языке. "
        "Запрещено использовать китайские иероглифы, английские слова и любой другой язык. "
        "Начинай ответ сразу со слова «Название:», без вступлений и пояснений."
    )
    prompt = (
        f"Придумай один оригинальный, подробный и аппетитный рецепт из продуктов: {ingredients}.\n"
        f"Ответ строго по шаблону, без лишнего текста:\n"
        f"Название: ...\n"
        f"Описание: 1-2 предложения о блюде.\n"
        f"Время приготовления: ... минут\n"
        f"Порции: ...\n"
        f"Ингредиенты:\n"
        f"- ...\n"
        f"- ...\n"
        f"Приготовление:\n"
        f"1. ...\n"
        f"2. ...\n"
        f"3. ...\n"
        f"4. ...\n"
        f"5. ...\n"
        f"Совет шефа: ..."
    )
    keep_alive = -1 if keep_loaded else 0
    try:
        r = local_session.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": MODEL_NAME,
                "system": system_prompt,
                "prompt": prompt,
                "stream": False,
                "keep_alive": keep_alive,
                "options": {
                    "temperature": 0.25,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1,
                },
            },
            timeout=300,
        )
        r.raise_for_status()
        raw = r.json().get("response", "")
        return clean_ai_text(raw), None
    except requests.exceptions.ConnectionError:
        return None, "Не удалось подключиться к Ollama. Убедитесь, что приложение Ollama запущено."
    except Exception as e:
        return None, str(e)


def parse_ai_recipe(text, fallback_ingredients):
    title = f"ИИ-рецепт: {fallback_ingredients[:40]}"
    description = ""
    time_val = ""
    servings = ""
    ingredients = fallback_ingredients
    ingredients_list = [x.strip() for x in fallback_ingredients.split(",") if x.strip()]
    steps = ""
    tip = ""

    m = re.search(r'Название\s*:\s*(.+)', text, re.I)
    if m:
        title = m.group(1).strip()

    m = re.search(r'Описание\s*:\s*(.+)', text, re.I)
    if m:
        description = m.group(1).strip()

    m = re.search(r'Время(?:\s*приготовления)?\s*:\s*(.+)', text, re.I)
    if m:
        time_val = m.group(1).strip()

    m = re.search(r'Порции\s*:\s*(.+)', text, re.I)
    if m:
        servings = m.group(1).strip()

    m = re.search(r'Ингредиенты\s*:\s*(.+?)(?=\n\s*(?:Приготовление|Способ|Шаги|Совет)|\Z)', text, re.S | re.I)
    if m:
        raw_ing = m.group(1)
        items = [re.sub(r'^[\-\•\*\d\.\)\s]+', '', x).strip() for x in raw_ing.splitlines() if x.strip()]
        if items:
            ingredients_list = items
            ingredients = ", ".join(items)

    m = re.search(r'(?:Приготовление|Способ приготовления|Шаги)\s*:\s*(.+?)(?=\n\s*Совет|\Z)', text, re.S | re.I)
    if m:
        steps = m.group(1).strip()

    m = re.search(r'Совет(?:\s*шефа|\s*повара)?\s*:\s*(.+)', text, re.S | re.I)
    if m:
        tip = m.group(1).strip()

    if not steps:
        steps = text

    return {
        "title": title,
        "description": description,
        "time": time_val,
        "servings": servings,
        "ingredients": ingredients,
        "ingredients_list": ingredients_list,
        "steps": steps,
        "tip": tip,
        "url": "",
        "image": "",
    }