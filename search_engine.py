"""Умный поиск рецептов: синонимы, исправление опечаток, разнообразие выдачи."""
import pickle
import re
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path("data/recipes.pkl")

# Словарь синонимов и разговорных названий -> как это записано в базе
SYNONYMS = {
    "картошка": ["картофель"],
    "картошечка": ["картофель"],
    "картоха": ["картофель"],
    "морковка": ["морковь"],
    "свеколка": ["свёкла", "свекла"],
    "помидорка": ["помидоры", "томаты", "томат"],
    "помидор": ["помидоры", "томаты", "томат"],
    "макарошки": ["макароны", "вермишель", "спагетти"],
    "паста": ["макароны", "спагетти"],
    "курятина": ["курица", "куриное", "филе"],
    "курочка": ["курица"],
    "яички": ["яйца", "яйцо"],
    "яйцо": ["яйца"],
    "творожок": ["творог"],
    "сырок": ["сыр"],
    "сметанка": ["сметана"],
    "луковица": ["лук"],
    "грибочки": ["грибы"],
    "капустка": ["капуста"],
    "молочка": ["молоко"],
    "говядинка": ["говядина"],
    "свининка": ["свинина"],
    "фаршик": ["фарш"],
    "лапша": ["вермишель", "макароны", "лапша"],
}

TITLE_STOPWORDS = {
    "с", "со", "и", "в", "во", "из", "по", "для", "на", "к", "о", "об",
    "домашний", "домашняя", "домашнее", "простой", "простая", "простое",
    "быстрый", "быстрая", "быстрое", "вкусный", "вкусная", "вкусное",
}


def load_data():
    if not DATA.exists():
        raise FileNotFoundError(
            "Файл data/recipes.pkl не найден. Сначала запустите: python prepare_data.py"
        )

    with open(DATA, "rb") as f:
        recipes = pickle.load(f)

    texts = [r["ingredients"] for r in recipes]
    vectorizer = TfidfVectorizer(lowercase=True)
    matrix = vectorizer.fit_transform(texts)

    # Частотный словарь всех слов из ингредиентов — для исправления опечаток
    word_counts = Counter()
    for text in texts:
        for w in re.findall(r"[а-яёa-z]{2,}", text.lower()):
            word_counts[w] += 1

    vocab = [w for w, _ in word_counts.most_common(15000)]
    return recipes, vectorizer, matrix, vocab


def normalize_query(query: str, vocab: list[str]) -> str:
    """Исправляет опечатки и заменяет разговорные слова на термины из базы."""
    words = re.findall(r"[а-яёa-z0-9]+", query.lower())
    if not words:
        return query.strip()

    # Для fuzzy-сопоставления учитываем и словарь базы, и ключи синонимов
    synonym_keys = list(SYNONYMS.keys())
    known_terms = list(set(vocab) | set(synonym_keys))

    expanded_tokens = []
    for word in words:
        # 1. Точное совпадение с синонимом
        if word in SYNONYMS:
            expanded_tokens.extend(SYNONYMS[word])
            continue

        # 2. Точное совпадение со словом из базы
        if word in word_counts_set(vocab):
            expanded_tokens.append(word)
            continue

        # 3. Нечёткий поиск (опечатки и падежи)
        match = process.extractOne(
            word,
            known_terms,
            scorer=fuzz.ratio,
            score_cutoff=78,
        )
        if match:
            best_term = match[0]
            if best_term in SYNONYMS:
                expanded_tokens.extend(SYNONYMS[best_term])
            else:
                expanded_tokens.append(best_term)
        else:
            expanded_tokens.append(word)

    # Убираем дубли, сохраняя порядок
    seen = set()
    result = []
    for t in expanded_tokens:
        if t not in seen:
            seen.add(t)
            result.append(t)

    return " ".join(result)


_VOCAB_CACHE = set()


def word_counts_set(vocab: list[str]) -> set:
    """Кэширует множество слов словаря, чтобы не пересоздавать его на каждом запросе."""
    global _VOCAB_CACHE
    if not _VOCAB_CACHE or len(_VOCAB_CACHE) != len(vocab):
        _VOCAB_CACHE = set(vocab)
    return _VOCAB_CACHE


def _title_tokens(title: str) -> set:
    tokens = set(re.findall(r"[а-яёa-z0-9]+", title.lower()))
    return tokens - TITLE_STOPWORDS


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def search(recipes, vectorizer, matrix, vocab, query, top_n=5, diversity=True):
    """
    Ищет рецепты с учётом синонимов, опечаток и разнообразия выдачи.
    Возвращает список (рецепт, исходное_сходство).
    """
    normalized = normalize_query(query, vocab)
    qv = vectorizer.transform([normalized])
    sims = cosine_similarity(qv, matrix).flatten()

    if not diversity:
        idx = sims.argsort()[-top_n:][::-1]
        return [
            (recipes[i], float(sims[i]))
            for i in idx
            if sims[i] > 0.01
        ]

    # Кандидаты: топ-60 по базовому сходству
    candidate_idx = [i for i in sims.argsort()[::-1] if sims[i] > 0.01][:60]
    if not candidate_idx:
        return []

    # Сходство кандидатов между собой (для MMR)
    cand_matrix = matrix[candidate_idx]
    cand_sims = cosine_similarity(cand_matrix)

    selected_positions = []
    selected_global = []
    title_sets = {i: _title_tokens(recipes[i]["title"]) for i in candidate_idx}

    for _ in range(min(top_n, len(candidate_idx))):
        best_pos = None
        best_score = -1e9

        for pos, global_idx in enumerate(candidate_idx):
            if pos in selected_positions:
                continue

            relevance = float(sims[global_idx])
            if not selected_positions:
                mmr_score = relevance
            else:
                max_similar = max(
                    cand_sims[pos][sp] for sp in selected_positions
                )
                max_title_sim = max(
                    _jaccard(title_sets[global_idx], title_sets[candidate_idx[sp]])
                    for sp in selected_positions
                )
                # 70% релевантность, 30% штраф за похожесть ингредиентов/названий
                mmr_score = 0.7 * relevance - 0.3 * float(max_similar) - 0.25 * max_title_sim

            if mmr_score > best_score:
                best_score = mmr_score
                best_pos = pos

        if best_pos is None:
            break

        global_idx = candidate_idx[best_pos]
        if float(sims[global_idx]) < 0.01 and selected_positions:
            break

        selected_positions.append(best_pos)
        selected_global.append(global_idx)

    return [(recipes[i], float(sims[i])) for i in selected_global]


def random_recipe(recipes):
    import random
    return random.choice(recipes)