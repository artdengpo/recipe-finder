"""Загружает датасет рецептов, чистит ингредиенты и сохраняет в data/recipes.pkl."""
import re
import pickle
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
OUTPUT = DATA_DIR / "recipes.pkl"

UNITS = r'\b(г|кг|мл|л|шт|ст\.?\s*л|ч\.?\s*л|ст|зуб|щеп|грамм|миллилитр|по\s+вкусу|немного)\b'

# Стартовая подборка, если датасет с HF не загрузится
SAMPLE_RECIPES = [
    {"title": "Омлет с сыром", "ingredients": "яйца, молоко, сыр, соль, масло", "url": ""},
    {"title": "Макароны с сыром", "ingredients": "макароны, сыр, масло, соль", "url": ""},
    {"title": "Жареная картошка", "ingredients": "картофель, лук, масло, соль", "url": ""},
    {"title": "Борщ", "ingredients": "свёкла, капуста, картофель, морковь, лук, мясо, томат, соль", "url": ""},
    {"title": "Салат оливье", "ingredients": "картофель, морковь, яйца, горошек, колбаса, майонез, огурец, лук", "url": ""},
    {"title": "Куриный суп", "ingredients": "курица, картофель, морковь, лук, вермишель, соль", "url": ""},
    {"title": "Блины", "ingredients": "мука, молоко, яйца, сахар, соль, масло", "url": ""},
    {"title": "Гречка с грибами", "ingredients": "гречка, грибы, лук, масло, соль", "url": ""},
    {"title": "Творожная запеканка", "ingredients": "творог, яйца, сахар, мука, сметана", "url": ""},
    {"title": "Сырники", "ingredients": "творог, яйца, мука, сахар, масло", "url": ""},
    {"title": "Паста с томатами", "ingredients": "макароны, томаты, чеснок, масло, базилик, соль", "url": ""},
    {"title": "Овощной суп", "ingredients": "картофель, морковь, лук, капуста, томат, соль", "url": ""},
    {"title": "Греческий салат", "ingredients": "огурцы, томаты, сыр фета, оливки, лук, масло", "url": ""},
    {"title": "Плов", "ingredients": "рис, мясо, морковь, лук, масло, специи", "url": ""},
    {"title": "Пицца домашняя", "ingredients": "мука, дрожжи, томат, сыр, колбаса, перец, лук", "url": ""},
    {"title": "Котлеты с пюре", "ingredients": "фарш, картофель, лук, яйца, молоко, соль", "url": ""},
    {"title": "Рис с овощами", "ingredients": "рис, морковь, лук, перец, горошек, масло", "url": ""},
    {"title": "Куриные котлеты", "ingredients": "курица, лук, яйца, мука, соль, масло", "url": ""},
    {"title": "Оладьи", "ingredients": "мука, молоко, яйца, сахар, соль, масло", "url": ""},
    {"title": "Щи", "ingredients": "капуста, картофель, морковь, лук, мясо, томат, соль", "url": ""},
]


def clean_ingredients(raw):
    if raw is None:
        return ""
    if isinstance(raw, list):
        items = raw
    else:
        items = re.split(r'[,\n;]', str(raw))
    cleaned = []
    for item in items:
        s = str(item).lower()
        s = re.sub(UNITS, ' ', s)
        s = re.sub(r'\d+', ' ', s)
        s = re.sub(r'[^\w\s]', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()
        if s:
            cleaned.append(s)
    return " ".join(cleaned)


def normalize(record):
    title = record.get("title") or record.get("name") or record.get("recipe_name") or ""
    ing = record.get("ingredients") or record.get("ingredient_list") or record.get("ingredients_text") or ""
    url = record.get("url") or record.get("source") or record.get("link") or ""
    image = record.get("image_link") or ""
    return {
        "title": str(title).strip(),
        "ingredients": clean_ingredients(ing),
        "url": str(url).strip(),
        "image": str(image).strip(),
    }


def load_from_hf():
    try:
        from datasets import load_dataset
    except ImportError:
        return None

    candidates = [
        "epishchik/RuRecipes-93k",
        "rogozinushka/povarenok-recipes",
        "ai-forever/recipes",
    ]
    for name in candidates:
        try:
            print(f"Пробую загрузить {name}...")
            ds = load_dataset(name, split="train")
            print(f"Успех: {len(ds)} записей")
            if len(ds) > 25000:
                ds = ds.select(range(25000))
            return ds
        except Exception as e:
            print(f"Не вышло ({type(e).__name__})")
    return None


def main():
    print("Загружаю данные...")
    ds = load_from_hf()
    recipes = []

    if ds is not None:
        for row in ds:
            r = normalize(row)
            if r["ingredients"] and r["title"]:
                recipes.append(r)

    if not recipes:
        print("Использую стартовую подборку рецептов (позже расширим).")
        recipes = [normalize(r) for r in SAMPLE_RECIPES]

    with open(OUTPUT, "wb") as f:
        pickle.dump(recipes, f)
    print(f"Сохранено рецептов: {len(recipes)} -> {OUTPUT}")


if __name__ == "__main__":
    main()