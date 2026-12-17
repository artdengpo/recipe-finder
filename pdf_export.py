"""Картинки для рецептов и сборка красивого PDF через fpdf2 + Pillow."""
import io
import re
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont
from fpdf import FPDF

PDF_DIR = Path("pdf")
PDF_DIR.mkdir(exist_ok=True)

UA_HEADERS = {"User-Agent": "RecipeFinderStudentProject/1.0 (educational use)"}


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
    """Красивая сгенерированная обложка с русским шрифтом."""
    w, h = 1000, 560
    img = Image.new("RGB", (w, h), (250, 236, 214))
    draw = ImageDraw.Draw(img)

    for y in range(h):
        t = y / h
        r = int(253 * (1 - t) + 242 * t)
        g = int(232 * (1 - t) + 205 * t)
        b = int(200 * (1 - t) + 175 * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    draw.ellipse([(630, 70), (940, 380)], fill=(255, 252, 245), outline=(228, 202, 165), width=8)
    draw.ellipse([(695, 135), (875, 315)], fill=(248, 228, 196))
    draw.ellipse([(735, 175), (835, 275)], fill=(231, 126, 34))
    draw.ellipse([(755, 195), (805, 245)], fill=(255, 222, 155))
    draw.ellipse([(770, 210), (790, 230)], fill=(210, 70, 40))

    for sx in (755, 795, 835):
        draw.arc([(sx - 10, 85), (sx + 10, 155)], 200, 340, fill=(200, 170, 140), width=4)

    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 38)
        font_sub = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 21)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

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
    img = img.convert("RGB")
    ratio = max(target_w / img.width, target_h / img.height)
    new_w, new_h = int(img.width * ratio), int(img.height * ratio)
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return img.crop((left, top, left + target_w, top + target_h))


def get_recipe_image(rec):
    if rec.get("image"):
        img = download_image(rec["image"])
        if img:
            return img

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

    return make_cover_image(title or "Рецепт", rec.get("ingredients", ""))


def ensure_space(pdf, need_mm):
    if pdf.get_y() + need_mm > 270:
        pdf.add_page()


def export_pdf(rec, filename=None):
    """Создаёт PDF-карточку рецепта и возвращает путь к файлу."""
    font_regular = Path("C:/Windows/Fonts/arial.ttf")
    font_bold = Path("C:/Windows/Fonts/arialbd.ttf")
    font_italic = Path("C:/Windows/Fonts/ariali.ttf")

    if not font_regular.exists():
        raise FileNotFoundError("Не найден шрифт C:/Windows/Fonts/arial.ttf для кириллицы.")

    safe_title = "".join(c for c in rec.get("title", "recipe") if c.isalnum() or c in " -_")[:40].strip() or "recipe"
    out_path = PDF_DIR / (filename or f"{safe_title}.pdf")

    pdf = FPDF()
    pdf.add_page()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.add_font("Arial", "", str(font_regular))
    pdf.add_font("Arial", "B", str(font_bold if font_bold.exists() else font_regular))
    pdf.add_font("Arial", "I", str(font_italic if font_italic.exists() else font_regular))

    pdf.set_fill_color(230, 126, 34)
    pdf.rect(0, 0, 210, 8, style="F")

    pdf.set_xy(15, 12)
    pdf.set_text_color(120, 120, 120)
    pdf.set_font("Arial", "B", 9)
    pdf.cell(0, 5, "RECIPE FINDER  ·  КУЛИНАРНАЯ КАРТОЧКА", new_x="LMARGIN", new_y="NEXT")

    pdf.set_text_color(44, 62, 80)
    pdf.set_font("Arial", "B", 21)
    pdf.set_x(15)
    pdf.multi_cell(180, 9, rec.get("title", "Рецепт"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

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

    if rec.get("description"):
        pdf.set_font("Arial", "I", 11)
        pdf.set_text_color(70, 70, 70)
        pdf.set_x(15)
        pdf.multi_cell(180, 6.5, rec["description"], new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    ensure_space(pdf, 108)
    img = prepare_image(get_recipe_image(rec))
    tmp_img = PDF_DIR / "_tmp_img.jpg"
    img.save(tmp_img, "JPEG", quality=92)
    y_img = pdf.get_y()
    pdf.image(str(tmp_img), x=15, y=y_img, w=180)
    pdf.set_y(y_img + 100.8 + 5)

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

    if rec.get("tip"):
        ensure_space(pdf, 30)
        pdf.set_font("Arial", "B", 12)
        pdf.set_text_color(39, 110, 90)
        pdf.set_x(15)
        pdf.cell(0, 7, "Совет шефа", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Arial", "I", 10.5)
        pdf.set_text_color(60, 80, 70)
        pdf.set_x(15)
        pdf.multi_cell(180, 6, rec["tip"], new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    if rec.get("url"):
        ensure_space(pdf, 14)
        pdf.set_font("Arial", "", 10)
        pdf.set_text_color(30, 110, 180)
        pdf.set_x(15)
        pdf.cell(0, 6, "Открыть подробный рецепт:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(15)
        pdf.write(6, rec["url"], link=rec["url"])
        pdf.ln(8)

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
    return out_path