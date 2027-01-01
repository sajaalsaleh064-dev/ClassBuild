"""Find and remove grounded lessons whose PDF is no longer the loaded one.

This way sources from a replaced file are never shown.
"""

from __future__ import annotations


def stale_grounded_lessons(lessons: dict, current_fingerprint) -> list[int]:
    """Numbers of grounded lessons whose fingerprint differs from the current one."""
    return sorted(
        number
        for number, content in lessons.items()
        if content.is_grounded and content.grounding.document_fingerprint != current_fingerprint
    )


def remove_stale_grounded_lessons(lessons: dict, current_fingerprint, *dependent) -> list[int]:
    """Remove stale grounded lessons plus their entries in the dependent dictionaries.

    Ordinary lessons are never removed.
    """
    stale = stale_grounded_lessons(lessons, current_fingerprint)
    for number in stale:
        lessons.pop(number, None)
        for mapping in dependent:
            mapping.pop(number, None)
    return stale
