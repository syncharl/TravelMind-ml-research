from .ingestion.normalize import normalize_name


def normalize_tokens(values):
    return [normalize_name(v) for v in values]


def poi_to_text(p):
    return f"{p.name}. {p.description}. Категория: {p.category}. Теги: {', '.join(p.tags)}."


def profile_to_text(p):
    return f"Город: {p.city}. Интересы: {', '.join(p.interests)}. Избегать: {', '.join(p.avoid_tags)}. Темп: {p.pace or 'balanced'}. Бюджет: {p.budget_level}. Дополнительные пожелания: {p.free_text}."
