from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class ConversationTurn:
    utterance_id: str
    speaker: str  # "A" | "B" | "auto"
    source_lang: str
    target_lang: str
    original_text: str
    translated_text: str
    timestamp: float = field(default_factory=time.time)


class ConversationMemoryStore:
    """Bounded per-session conversation memory for speaker/language continuity without answering queries."""

    def __init__(self, max_turns_per_session: int = 20, max_sessions: int = 50) -> None:
        self._max_turns = max_turns_per_session
        self._max_sessions = max_sessions
        self._sessions: dict[str, deque[ConversationTurn]] = {}
        self._lock = threading.Lock()

    def add_turn(self, session_id: str, turn: ConversationTurn) -> None:
        if not session_id:
            return
        with self._lock:
            if session_id not in self._sessions:
                if len(self._sessions) >= self._max_sessions:
                    oldest_key = next(iter(self._sessions))
                    del self._sessions[oldest_key]
                self._sessions[session_id] = deque(maxlen=self._max_turns)
            self._sessions[session_id].append(turn)

    def get_recent_turns(self, session_id: str, limit: int = 5) -> list[ConversationTurn]:
        if not session_id:
            return []
        with self._lock:
            q = self._sessions.get(session_id)
            if not q:
                return []
            return list(q)[-limit:]

    def infer_recent_language_for_speaker(self, session_id: str, speaker: str) -> str | None:
        turns = self.get_recent_turns(session_id, limit=6)
        for turn in reversed(turns):
            if turn.speaker == speaker and turn.source_lang not in ("auto", "unknown", "uncertain"):
                return turn.source_lang
        return None

    def build_stt_context_prompt(self, session_id: str, max_chars: int = 120) -> str | None:
        turns = self.get_recent_turns(session_id, limit=2)
        if not turns:
            return None
        combined = " ".join(t.original_text for t in turns if t.original_text).strip()
        if not combined:
            return None
        return combined[-max_chars:].strip()

    def reset_session(self, session_id: str) -> None:
        if not session_id:
            return
        with self._lock:
            self._sessions.pop(session_id, None)


conversation_memory = ConversationMemoryStore()
