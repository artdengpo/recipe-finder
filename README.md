# 🍳 Recipe Finder

CLI-приложение на Python: умный подбор рецептов по ингредиентам, генерация новых блюд локальной ИИ-моделью Qwen2.5 (Ollama) и экспорт в красивый PDF.

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)
![RapidFuzz](https://img.shields.io/badge/RapidFuzz-fuzzy%20search-red?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5%3A7b-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

## 📖 О проекте

**Recipe Finder** помогает ответить на вопрос: *«Что приготовить из того, что есть в холодильнике?»*

- 🔍 **Ищет рецепты** в базе из **25 000** русскоязычных рецептов (TF-IDF + косинусное сходство).
- 🧠 **Понимает опечатки и синонимы**: «марковь» → «морковь», «картошка» → «картофель», «макарошки» → «макароны» (RapidFuzz + словарь синонимов).
- 🎯 **Выдаёт разнообразные блюда**: алгоритм MMR штрафует похожие рецепты, чтобы в топ-5 не было пяти одинаковых запеканок.
- 🤖 **Придумывает новые рецепты** локальной моделью **Qwen2.5:7b** через Ollama — без платных API и интернета.
- 📄 **Сохраняет рецепт в PDF** с картинкой, ингредиентами, шагами и советом шефа.
- ⚙️ **Управляет видеопамятью**: `ai on` / `ai off` / `ai status`.

## 🖼️ Демо
![Поиск рецептов](assets/screenshots/demo.png)

### Умный поиск: опечатки и синонимы
![Умный поиск с опечатками](assets/screenshots/demo_typo.png)

### Разнообразный топ-5 (MMR)
![Разнообразный топ-5](assets/screenshots/demo_diverse.png)

## 🗂️ Структура проекта

```text
recipe-finder/
├── assets/
│   └── screenshots/          # скриншоты для README
├── data/                     # база рецептов (создаётся автоматически)
├── pdf/                      # готовые PDF-рецепты
├── find_recipes.py           # CLI-интерфейс
├── search_engine.py          # TF-IDF, RapidFuzz, синонимы, MMR-разнообразие
├── ai_assistant.py           # Ollama: on/off/status и генерация рецептов
├── pdf_export.py             # картинки и сборка PDF (fpdf2 + Pillow)
├── prepare_data.py           # загрузка и очистка датасета
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Запуск

### 1. Клонировать репозиторий

```bash
git clone https://github.com/artdengpo/recipe-finder.git
cd recipe-finder
```

### 2. Создать окружение и установить зависимости

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Подготовить базу рецептов

```bash
python prepare_data.py
```

### 4. Установить Ollama и модель (для ИИ-генерации)

```bash
ollama pull qwen2.5:7b
```

### 5. Запустить приложение

```bash
python find_recipes.py
```

## 🎮 Команды

| Команда | Действие |
|---|---|
| `<ингредиенты>` | Поиск рецептов (например: `марковь курочка`) |
| `gen <продукты>` | ИИ придумает новый подробный рецепт |
| `ai on` / `ai off` | Загрузить / выгрузить модель из VRAM |
| `ai status` | Показать статус модели и занятую память |
| `pdf <номер>` | Сохранить рецепт в PDF (папка `pdf/`) |
| `r` | Случайный рецепт |
| `q` | Выход |

## 🛠️ Технологии

- Python 3.13
- scikit-learn (TF-IDF, cosine similarity)
- RapidFuzz (нечёткий поиск и исправление опечаток)
- MMR + Jaccard по названиям (разнообразие выдачи)
- Ollama + Qwen2.5:7b (локальная LLM)
- rich (терминальный интерфейс)
- fpdf2 + Pillow (PDF и изображения)
- Hugging Face datasets

## 📊 Данные

Датасет: [epishchik/RuRecipes-93k](https://huggingface.co/datasets/epishchik/RuRecipes-93k) — 92 144 рецепта на русском языке. В приложении используется подвыборка из 25 000 рецептов.

## 🗺️ Roadmap

- [x] Поиск по ингредиентам (TF-IDF + косинус)
- [x] Нечёткий поиск и синонимы (RapidFuzz)
- [x] Разнообразие выдачи (MMR)
- [x] Модульная архитектура (`search_engine`, `ai_assistant`, `pdf_export`)
- [x] ИИ-генерация рецептов (Qwen2.5:7b)
- [x] Экспорт в красивый PDF с картинкой
- [x] Управление VRAM (`ai on` / `ai off`)
- [ ] Избранное и список покупок
- [ ] Генерация 3 вариантов блюд за раз (`gen3`)
- [ ] Запуск двойным кликом (`.bat` / `.exe`)

## 📄 Лицензия

MIT──┘