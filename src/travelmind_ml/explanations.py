from __future__ import annotations

from .schemas import Recommendation


def deterministic_explanation(item: Recommendation) -> str:
    """MVP-safe explanation: no LLM and no invented facts."""
    reason = item.reasons[0] if item.reasons else "соответствует профилю поездки"
    return f"Рекомендуем это место: {reason}. Итоговый score={item.score:.2f}."


SYSTEM_PROMPT = """Ты формируешь только объяснение уже выбранного POI.
Не меняй порядок рекомендаций. Не добавляй факты, которых нет во входном evidence.
Если доказательств недостаточно, скажи, что причина основана только на совпадении профиля.
Верни короткий текст до 2 предложений и список использованных source_id.
"""
