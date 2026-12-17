"""CLI-приложение: поиск рецептов, генерация ИИ и красивый экспорт в PDF."""
import io
import pickle
import random
import re
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont
from fpdf import FPDF
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path("data/recipes.pkl")
OLLAMA_URL = "http://127.0.0.1:11434"
MODEL_NAME = "qwen2.5:7b"
PDF_DIR = Path("pdf")
PDF_DIR.mkdir(exist_ok=True)

console = Console()

# Для локальных запросов к Ollama отключаем системные прокси (VPN не мешает)
local_session = requests.Session()
local_session.trust_env = False

UA_HEADERS = {"User-Agent": "RecipeFinderStudentProject/1.0 (educational use)"}


def load_data():
    if not DATA.exists():
        console.print("[bold red]Файл data/recipes.pkl не найден.[/bold red]")
        console.print("Сначала запустите: [yellow]python prepare_data.py[/yellow]")
        raise SystemExit(1)

    with open(DATA, "rb") as f:
        recipes = pickle.load(f)

    vectorizer = TfidfVectorizer(lowercase=True)
    matrix = vectorizer.fit_transform([r["ingredients"] for r in recipes])
    return recipes, vectorizer, matrix


def search(recipes, vectorizer, matrix, query, top_n=5):
    qv = vectorizer.transform([query.lower().strip()])
    sims = cosine_similarity(qv, matrix).flatten()
    top_idx = sims.argsort()[-top_n:][::-1]
    results = []
    for i in top_idx:
        if sims[i] > 0.01:
            results.append((recipes[i], float(sims[i])))
    return results


def print_results(results):
    if not results:
        console.print("[yellow]Ничего не нашлось. Попробуйте другие ингредиенты.[/yellow]\n")
        return

    table = Table(title="🍳 Что можно приготовить", show_lines=True, header_style="bold cyan")
    table.add_column("#", style="dim", width=3)
    table.add_column("Рецепт", style="bold green")
    table.add_column("Совпадение", justify="right", style="magenta")
    table.add_column("Ингредиенты", style="white")

    for i, (rec, score) in enumerate(results, 1):
        ings = rec["ingredients"]
        if len(ings) > 80:
            ings = ings[:77] + "..."
        table.add_row(str(i), escape(rec["title"]), f"{score:.0%}", escape(ings))

    console.print(table)
    console.print("[dim]Подсказка: введите [yellow]pdf <номер>[/yellow], чтобы сохранить рецепт в PDF.[/dim]\n")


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


def download_image(url):
    if not url:
        return None
    try:
        r = requests.get(url, headers=UA_HEADERS, timeout=10)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return None


def fetch_wikimedia_image(queries):
    """Бесплатный поиск картинки блюда через Wikimedia Commons API."""
    for q in queries:
        if not q or not q.strip():
            continue
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": f"{q} filetype:bitmap",
                    "gsrnamespace": 6,
                    "gsrlimit": 3,
                    "prop": "imageinfo",
                    "iiprop": "url|mime",
                    "iiurlwidth": 1000,
                    "format": "json",
                },
                headers=UA_HEADERS,
                timeout=8,
            )
            r.raise_for_status()
            pages = r.json().get("query", {}).get("pages", {})
            for p in pages.values():
                ii = p.get("imageinfo", [{}])[0]
                mime = ii.get("mime", "")
                url = ii.get("thumburl") or ii.get("url")
                if url and mime.startswith("image/") and "svg" not in mime:
                    return url
        except Exception:
            continue
    return ""


def make_cover_image(title, ingredients=""):
    """Красивая обложка с нормальным русским шрифтом (без квадратиков)."""
    w, h = 1000, 560
    img = Image.new("RGB", (w, h), (250, 236, 214))
    draw = ImageDraw.Draw(img)

    # Тёплый градиент
    for y in range(h):
        t = y / h
        r = int(253 * (1 - t) + 242 * t)
        g = int(232 * (1 - t) + 205 * t)
        b = int(200 * (1 - t) + 175 * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    # Тарелка справа
    draw.ellipse([(630, 70), (940, 380)], fill=(255, 252, 245), outline=(228, 202, 165), width=8)
    draw.ellipse([(695, 135), (875, 315)], fill=(248, 228, 196))
    draw.ellipse([(735, 175), (835, 275)], fill=(231, 126, 34))
    draw.ellipse([(755, 195), (805, 245)], fill=(255, 222, 155))
    draw.ellipse([(770, 210), (790, 230)], fill=(210, 70, 40))

    # Пар
    for sx in (755, 795, 835):
        draw.arc([(sx - 10, 85), (sx + 10, 155)], 200, 340, fill=(200, 170, 140), width=4)

    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 38)
        font_sub = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 21)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    # Перенос заголовка
    words = title.split()
    lines = []
    cur = ""
    for word in words:
        test = (cur + " " + word).strip()
        if draw.textlength(test, font=font_title) <= 500:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)

    y_text = 135
    for line in lines[:4]:
        draw.text((55, y_text), line, fill=(60, 40, 25), font=font_title)
        y_text += 46

    draw.text((55, y_text + 12), "Кулинарная карточка · Recipe Finder", fill=(120, 85, 55), font=font_sub)
    if ingredients:
        ing_line = "Из продуктов: " + ingredients
        if len(ing_line) > 42:
            ing_line = ing_line[:39] + "..."
        draw.text((55, y_text + 46), ing_line, fill=(130, 95, 65), font=font_sub)

    return img


def prepare_image(img, target_w=1000, target_h=560):
    """Обрезает картинку под 16:9, чтобы красиво легла в PDF."""
    img = img.convert("RGB")
    ratio = max(target_w / img.width, target_h / img.height)
    new_w, new_h = int(img.width * ratio), int(img.height * ratio)
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return img.crop((left, top, left + target_w, top + target_h))


def get_recipe_image(rec):
    # 1. Картинка из базы, если есть
    if rec.get("image"):
        img = download_image(rec["image"])
        if img:
            return img

    # 2. Поиск через Wikimedia Commons
    queries = []
    title = rec.get("title", "")
    if title and not title.lower().startswith("ии-рецепт"):
        queries.append(title)
    ings = rec.get("ingredients_list") or [x for x in re.split(r'[,\s]+', rec.get("ingredients", "")) if x]
    if ings:
        queries.append(" ".join(ings[:2]) + " блюдо")
        queries.append(ings[0] + " еда")
    wurl = fetch_wikimedia_image(queries)
    if wurl:
        img = download_image(wurl)
        if img:
            return img

    # 3. Красивая сгенерированная обложка
    return make_cover_image(title or "Рецепт", rec.get("ingredients", ""))


def ensure_space(pdf, need_mm):
    if pdf.get_y() + need_mm > 270:
        pdf.add_page()


def export_pdf(rec, filename=None):
    font_regular = Path("C:/Windows/Fonts/arial.ttf")
    font_bold = Path("C:/Windows/Fonts/arialbd.ttf")
    font_italic = Path("C:/Windows/Fonts/ariali.ttf")

    if not font_regular.exists():
        console.print("[red]Не найден шрифт Arial для кириллицы.[/red]")
        return

    safe_title = "".join(c for c in rec.get("title", "recipe") if c.isalnum() or c in " -_")[:40].strip() or "recipe"
    out_path = PDF_DIR / (filename or f"{safe_title}.pdf")

    pdf = FPDF()
    pdf.add_page()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.add_font("Arial", "", str(font_regular))
    if font_bold.exists():
        pdf.add_font("Arial", "B", str(font_bold))
    else:
        pdf.add_font("Arial", "B", str(font_regular))
    if font_italic.exists():
        pdf.add_font("Arial", "I", str(font_italic))
    else:
        pdf.add_font("Arial", "I", str(font_regular))

    # Верхняя цветная полоса
    pdf.set_fill_color(230, 126, 34)
    pdf.rect(0, 0, 210, 8, style="F")

    # Подпись
    pdf.set_xy(15, 12)
    pdf.set_text_color(120, 120, 120)
    pdf.set_font("Arial", "B", 9)
    pdf.cell(0, 5, "RECIPE FINDER  ·  КУЛИНАРНАЯ КАРТОЧКА", new_x="LMARGIN", new_y="NEXT")

    # Заголовок
    pdf.set_text_color(44, 62, 80)
    pdf.set_font("Arial", "B", 21)
    pdf.set_x(15)
    pdf.multi_cell(180, 9, rec.get("title", "Рецепт"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    # Мета-строка
    meta_parts = []
    if rec.get("time"):
        meta_parts.append(f"Время: {rec['time']}")
    if rec.get("servings"):
        meta_parts.append(f"Порции: {rec['servings']}")
    if meta_parts:
        pdf.set_font("Arial", "", 10)
        pdf.set_text_color(90, 90, 90)
        pdf.set_x(15)
        pdf.cell(0, 6, "   |   ".join(meta_parts), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Описание
    if rec.get("description"):
        pdf.set_font("Arial", "I", 11)
        pdf.set_text_color(70, 70, 70)
        pdf.set_x(15)
        pdf.multi_cell(180, 6.5, rec["description"], new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    # Картинка
    ensure_space(pdf, 108)
    img = prepare_image(get_recipe_image(rec))
    tmp_img = PDF_DIR / "_tmp_img.jpg"
    img.save(tmp_img, "JPEG", quality=92)
    y_img = pdf.get_y()
    pdf.image(str(tmp_img), x=15, y=y_img, w=180)
    pdf.set_y(y_img + 100.8 + 5)

    # Ингредиенты
    ing_list = rec.get("ingredients_list")
    if not ing_list:
        raw = rec.get("ingredients", "")
        if "," in raw:
            ing_list = [x.strip() for x in raw.split(",") if x.strip()]
        else:
            ing_list = [x.strip() for x in raw.split() if x.strip()]

    ensure_space(pdf, 20 + len(ing_list) * 6.5)

    pdf.set_font("Arial", "B", 13)
    pdf.set_text_color(44, 62, 80)
    pdf.set_x(15)
    pdf.cell(0, 8, "Ингредиенты", new_x="LMARGIN", new_y="NEXT")

    box_y = pdf.get_y() + 1
    box_h = 8 + len(ing_list) * 6.5
    pdf.set_fill_color(252, 244, 227)
    pdf.rect(15, box_y, 180, box_h, style="F")

    pdf.set_font("Arial", "", 11)
    pdf.set_text_color(55, 55, 55)
    pdf.set_xy(20, box_y + 4)
    for item in ing_list:
        pdf.cell(0, 6.5, f"•  {item}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(20)
    pdf.set_y(box_y + box_h + 5)

    # Приготовление
    steps_text = rec.get("steps", "").strip()
    if steps_text:
        ensure_space(pdf, 24)
        pdf.set_font("Arial", "B", 13)
        pdf.set_text_color(44, 62, 80)
        pdf.set_x(15)
        pdf.cell(0, 8, "Приготовление", new_x="LMARGIN", new_y="NEXT")

        raw_lines = [ln.strip() for ln in steps_text.splitlines() if ln.strip()]
        if len(raw_lines) == 1:
            raw_lines = re.split(r'\s*(?=\d+[\.\)]\s*)', raw_lines[0])
            raw_lines = [x.strip() for x in raw_lines if x.strip()]

        pdf.set_font("Arial", "", 11)
        pdf.set_text_color(50, 50, 50)
        for idx, line in enumerate(raw_lines, 1):
            ensure_space(pdf, 14)
            clean_line = re.sub(r'^\d+[\.\)]\s*', '', line)
            pdf.set_x(15)
            pdf.set_font("Arial", "B", 11)
            pdf.cell(8, 6.5, f"{idx}.", new_x="END", new_y="TOP")
            pdf.set_font("Arial", "", 11)
            pdf.set_x(23)
            pdf.multi_cell(172, 6.5, clean_line, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
    else:
        ensure_space(pdf, 16)
        pdf.set_font("Arial", "I", 10)
        pdf.set_text_color(100, 100, 100)
        pdf.set_x(15)
        pdf.multi_cell(180, 6, "Полный пошаговый рецепт доступен по ссылке ниже.", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    # Совет шефа
    if rec.get("tip"):
        tip_text = rec["tip"]
        ensure_space(pdf, 30)
        pdf.set_font("Arial", "B", 12)
        pdf.set_text_color(39, 110, 90)
        pdf.set_x(15)
        pdf.cell(0, 7, "Совет шефа", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Arial", "I", 10.5)
        pdf.set_text_color(60, 80, 70)
        pdf.set_x(15)
        pdf.multi_cell(180, 6, tip_text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    # Ссылка
    if rec.get("url"):
        ensure_space(pdf, 14)
        pdf.set_font("Arial", "", 10)
        pdf.set_text_color(30, 110, 180)
        pdf.set_x(15)
        pdf.cell(0, 6, "Открыть подробный рецепт:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(15)
        pdf.write(6, rec["url"], link=rec["url"])
        pdf.ln(8)

    # Футер
    pdf.set_y(-14)
    pdf.set_font("Arial", "", 8)
    pdf.set_text_color(150, 150, 150)
    pdf.set_x(15)
    pdf.cell(0, 5, "Создано в Recipe Finder · локальная модель Qwen2.5", align="C")

    pdf.output(str(out_path))

    try:
        tmp_img.unlink()
    except OSError:
        pass

    console.print(f"[bold green]PDF сохранён:[/bold green] {out_path.resolve()}")


def main():
    recipes, vectorizer, matrix = load_data()
    ai_enabled = False
    last_results = []

    def header():
        console.print(Panel.fit(
            f"[bold green]Recipe Finder[/bold green]\n"
            f"В базе: [cyan]{len(recipes)}[/cyan] рецептов.\n"
            f"ИИ ({MODEL_NAME}): см. статус по команде [yellow]ai status[/yellow]\n"
            f"[yellow]ai on[/yellow] / [yellow]ai off[/yellow] / [yellow]ai status[/yellow] — управление ИИ\n"
            f"[yellow]gen <продукты>[/yellow] — ИИ придумает подробный рецепт\n"
            f"[yellow]pdf <номер>[/yellow] — сохранить рецепт в красивый PDF\n"
            f"[yellow]r[/yellow] — случайный рецепт, [yellow]q[/yellow] — выход",
            border_style="cyan",
        ))

    header()

    while True:
        try:
            query = Prompt.ask("\n[bold cyan]Ваши ингредиенты / команда[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]До встречи![/dim]")
            break

        if not query:
            continue

        low = query.lower()
        if low in ("q", "quit", "exit", "выход"):
            console.print("[dim]До встречи![/dim]")
            break

        if low in ("ai on", "ии вкл"):
            ok, err = ollama_set_keep_alive(-1)
            if ok:
                ai_enabled = True
                console.print("[bold green]ИИ включён и загружен в VRAM.[/bold green]")
            else:
                console.print(f"[red]Не удалось включить ИИ: {err}[/red]")
            continue

        if low in ("ai off", "ии выкл"):
            ok, err = ollama_set_keep_alive(0)
            if ok:
                ai_enabled = False
                console.print("[bold yellow]ИИ выгружен из VRAM.[/bold yellow]")
            else:
                console.print(f"[red]Ошибка выгрузки: {err}[/red]")
            continue

        if low in ("ai status", "ии статус"):
            _, msg = ollama_status()
            console.print(f"[cyan]Статус ИИ:[/cyan] {msg}")
            continue

        if low.startswith(("gen ", "ии ")):
            ing = query[4:] if low.startswith("gen ") else query[3:]
            if not ing.strip():
                console.print("[yellow]Укажите продукты: gen яйца сыр макароны[/yellow]")
                continue
            console.print("[dim]ИИ придумывает подробный рецепт...[/dim]")
            text, err = ai_generate_recipe(ing.strip(), keep_loaded=ai_enabled)
            if err:
                console.print(f"[red]Ошибка ИИ: {err}[/red]")
            else:
                parsed = parse_ai_recipe(text, ing.strip())
                console.print(Panel(
                    escape(text),
                    title=f"🤖 {parsed['title']}",
                    border_style="magenta",
                ))
                last_results = [(parsed, 1.0)] + last_results
                console.print("[dim]Подсказка: введите [yellow]pdf 1[/yellow], чтобы сохранить этот рецепт в PDF.[/dim]")
            continue

        if low.startswith("pdf "):
            parts = query.split()
            if len(parts) < 2 or not parts[1].isdigit():
                console.print("[yellow]Использование: pdf 1[/yellow]")
                continue
            num = int(parts[1])
            if not last_results or num < 1 or num > len(last_results):
                console.print("[yellow]Такого номера нет. Сначала найдите рецепты.[/yellow]")
                continue
            export_pdf(last_results[num - 1][0])
            continue

        if low in ("r", "random", "рандом"):
            rec = random.choice(recipes)
            console.print(Panel(
                f"[bold green]{escape(rec['title'])}[/bold green]\n"
                f"[bold]Ингредиенты:[/bold] {escape(rec['ingredients'])}\n"
                + (f"[bold]Ссылка:[/bold] {rec['url']}\n" if rec.get("url") else "")
                + (f"[bold]Картинка:[/bold] {rec['image']}" if rec.get("image") else ""),
                title="🎲 Случайный рецепт",
                border_style="yellow",
            ))
            continue

        last_results = search(recipes, vectorizer, matrix, query)
        print_results(last_results)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[dim]Выход по Ctrl+C. До встречи![/dim]")