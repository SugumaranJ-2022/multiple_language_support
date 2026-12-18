from __future__ import annotations

import re


def normalize_english_text(text: str, grammar_correction: bool = False, ensure_terminal_period: bool = True) -> str:
    """Normalize whitespace, punctuation, and sentence capitalization without altering meaning."""
    if not text:
        return ""

    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"\b([A-Za-z]+)\s+'(ll|re|ve|m|d|s|t)\b", r"\1'\2", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b([A-Za-z]+)\s+n't\b", r"\1n't", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"([.,!?;:])([A-Za-z])", r"\1 \2", cleaned)

    if grammar_correction:
        cleaned = re.sub(r"\bi\b", "I", cleaned)
        cleaned = re.sub(r"\bi'm\b", "I'm", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bi've\b", "I've", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bi'll\b", "I'll", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bi'd\b", "I'd", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"([!?.,])\1{2,}", r"\1", cleaned)

    chars = list(cleaned)
    capitalize_next = True
    for idx, ch in enumerate(chars):
        if capitalize_next and ch.isalpha():
            chars[idx] = ch.upper()
            capitalize_next = False
        elif ch in ".!?":
            capitalize_next = True
        elif not ch.isspace():
            capitalize_next = False
    cleaned = "".join(chars)

    if ensure_terminal_period and cleaned and cleaned[-1] not in ".!?":
        cleaned += "."

    return cleaned


def deduplicate_overlap(existing_text: str, new_text: str, max_overlap_words: int = 24) -> str:
    """Remove overlapping boundary words between consecutive streaming windows while keeping intentional speech."""
    existing = existing_text.strip()
    incoming = new_text.strip()
    if not existing:
        return incoming
    if not incoming:
        return ""

    existing_words = existing.split()
    incoming_words = incoming.split()
    norm_existing = [re.sub(r"[^\w]", "", w.lower()) for w in existing_words]
    norm_incoming = [re.sub(r"[^\w]", "", w.lower()) for w in incoming_words]

    # Exact duplicate of the trailing sentence
    if len(norm_incoming) >= 3 and norm_existing[-len(norm_incoming):] == norm_incoming:
        return ""

    limit = min(max_overlap_words, len(norm_existing), len(norm_incoming))
    for overlap_len in range(limit, 1, -1):
        if norm_existing[-overlap_len:] == norm_incoming[:overlap_len]:
            remainder = " ".join(incoming_words[overlap_len:]).strip()
            return remainder

    return incoming


def compute_local_agreement(prev_hypothesis: str, new_hypothesis: str) -> tuple[str, str]:
    """
    LocalAgreement-inspired prefix stabilization.
    Returns (agreed_stable_prefix, unresolved_tail).
    """
    prev_words = prev_hypothesis.strip().split()
    new_words = new_hypothesis.strip().split()
    if not prev_words or not new_words:
        return "", new_hypothesis.strip()

    norm_prev = [re.sub(r"[^\w]", "", w.lower()) for w in prev_words]
    norm_new = [re.sub(r"[^\w]", "", w.lower()) for w in new_words]

    common_len = 0
    for a, b in zip(norm_prev, norm_new):
        if a == b and a != "":
            common_len += 1
        else:
            break

    if common_len < 2:
        return "", new_hypothesis.strip()

    agreed = " ".join(new_words[:common_len]).strip()
    tail = " ".join(new_words[common_len:]).strip()
    return agreed, tail


def count_words_and_chars(text: str) -> tuple[int, int]:
    """Return (word_count, character_count) for the given text."""
    stripped = text.strip()
    if not stripped:
        return 0, 0
    return len(stripped.split()), len(stripped)
