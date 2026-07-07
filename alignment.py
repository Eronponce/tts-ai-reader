import re
import string
import threading
from difflib import SequenceMatcher

import librosa
import numpy as np
import torch

WHISPER_SAMPLE_RATE = 16000
MIN_WORDS_FOR_WHISPER = 3
MIN_DURATION_FOR_WHISPER = 0.5
TRAILING_HALLUCINATION_GAP = 0.2
TRIM_BUFFER_SECONDS = 0.2

_whisper_model = None
_using_faster_whisper = False
# O Whisper tem seu proprio lock (em vez de compartilhar o lock dos motores de
# TTS) para que a transcricao do chunk N rode em paralelo com a sintese do
# chunk N+1 na GPU.
_whisper_lock = threading.Lock()
_PUNCT_STRIP = str.maketrans("", "", string.punctuation)


def load_whisper_model():
    global _whisper_model, _using_faster_whisper
    if _whisper_model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            # faster-whisper (CTranslate2): ~4x mais rapido que o openai-whisper
            # na GPU com fp16, mesma acuracia.
            from faster_whisper import WhisperModel

            compute_type = "float16" if device == "cuda" else "int8"
            _whisper_model = WhisperModel("small", device=device, compute_type=compute_type)
            _using_faster_whisper = True
            print("[alignment] usando faster-whisper (CTranslate2)", flush=True)
        except ImportError:
            import whisper

            _whisper_model = whisper.load_model("small", device=device)
            _using_faster_whisper = False
            print("[alignment] faster-whisper indisponivel, usando openai-whisper", flush=True)
    return _whisper_model


def _transcribe_words(audio_16k: np.ndarray) -> list[tuple[str, float, float]]:
    with _whisper_lock:
        model = load_whisper_model()
        if _using_faster_whisper:
            segments, _info = model.transcribe(audio_16k, language="pt", word_timestamps=True)
            # segments e um generator: precisa ser consumido dentro do lock
            return [
                (w.word.strip(), w.start, w.end)
                for seg in segments
                for w in (seg.words or [])
            ]
        result = model.transcribe(audio_16k, language="pt", word_timestamps=True)
        return [
            (w["word"].strip(), w["start"], w["end"])
            for seg in result.get("segments", [])
            for w in seg.get("words", [])
        ]


def _normalize(word: str) -> str:
    return word.lower().translate(_PUNCT_STRIP)


def _tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _proportional_spans(source_words, duration: float) -> list[dict]:
    text_len = source_words[-1][2] if source_words else 1
    spans = []
    for word, start_char, end_char in source_words:
        spans.append(
            {
                "start_char": start_char,
                "end_char": end_char,
                "start_time": (start_char / text_len) * duration,
                "end_time": (end_char / text_len) * duration,
            }
        )
    return spans


def _interpolate(source_words, anchors: dict[int, tuple[float, float]], duration: float) -> list[dict]:
    n = len(source_words)
    spans: list[dict | None] = [None] * n

    for si, (start_time, end_time) in anchors.items():
        word, start_char, end_char = source_words[si]
        spans[si] = {
            "start_char": start_char,
            "end_char": end_char,
            "start_time": start_time,
            "end_time": end_time,
        }

    prev_anchor_idx = -1
    prev_anchor_time = 0.0
    for si in range(n):
        if spans[si] is not None:
            prev_anchor_idx = si
            prev_anchor_time = spans[si]["end_time"]
            continue

        next_anchor_idx = next((sj for sj in range(si + 1, n) if spans[sj] is not None), None)
        next_anchor_time = spans[next_anchor_idx]["start_time"] if next_anchor_idx is not None else duration

        gap_start_idx = prev_anchor_idx + 1
        gap_end_idx = (next_anchor_idx if next_anchor_idx is not None else n) - 1
        gap_word_count = gap_end_idx - gap_start_idx + 1
        position_in_gap = si - gap_start_idx

        step = (next_anchor_time - prev_anchor_time) / gap_word_count if gap_word_count > 0 else 0
        start_time = prev_anchor_time + step * position_in_gap
        end_time = prev_anchor_time + step * (position_in_gap + 1)

        word, start_char, end_char = source_words[si]
        spans[si] = {
            "start_char": start_char,
            "end_char": end_char,
            "start_time": start_time,
            "end_time": end_time,
        }

    return spans


def _trailing_trim_time(
    source_words,
    whisper_words,
    anchors: dict[int, tuple[float, float]],
    anchor_whisper_idx: dict[int, int],
    duration: float,
) -> float:
    # XTTS (and apparently others) sometimes hallucinate extra content -- often
    # literally the word "ponto" -- right after the last real word of a chunk,
    # since every chunk here ends at a sentence boundary with nothing following
    # it. Only trim when we're confident where the real content actually ends:
    # the last source word must have matched a specific whisper word, and there
    # must be leftover whisper words after it that never matched anything.
    last_source_idx = len(source_words) - 1
    if last_source_idx not in anchors:
        return duration

    last_matched_whisper_idx = anchor_whisper_idx[last_source_idx]
    if last_matched_whisper_idx >= len(whisper_words) - 1:
        return duration  # nothing left over after the last matched word

    trailing_start = whisper_words[last_matched_whisper_idx + 1][1]
    last_anchor_end = anchors[last_source_idx][1]
    if trailing_start <= last_anchor_end + TRAILING_HALLUCINATION_GAP:
        return duration  # too close to be a separate hallucinated bit, leave it

    return min(duration, last_anchor_end + TRIM_BUFFER_SECONDS)


def align_chunk(chunk_text: str, audio: np.ndarray, sample_rate: int) -> tuple[list[dict], float, float | None]:
    """Alinha o texto com o audio via Whisper.

    Retorna (word_spans, trim_time, match_ratio). match_ratio e a fracao de
    palavras do texto que o Whisper reconheceu no audio (0.0 a 1.0) -- serve de
    medida de qualidade da sintese: audio alucinado/com ruido transcreve mal.
    E None quando o chunk e curto demais para rodar o Whisper.
    """
    source_words = _tokenize_with_spans(chunk_text)
    duration = len(audio) / sample_rate

    if not source_words:
        return [], duration, None

    if len(source_words) <= MIN_WORDS_FOR_WHISPER or duration < MIN_DURATION_FOR_WHISPER:
        return _proportional_spans(source_words, duration), duration, None

    audio_16k = librosa.resample(audio, orig_sr=sample_rate, target_sr=WHISPER_SAMPLE_RATE)
    whisper_words = _transcribe_words(audio_16k)

    if not whisper_words:
        return _proportional_spans(source_words, duration), duration, 0.0

    source_norm = [_normalize(w[0]) for w in source_words]
    whisper_norm = [_normalize(w[0]) for w in whisper_words]

    matcher = SequenceMatcher(None, source_norm, whisper_norm, autojunk=False)
    anchors: dict[int, tuple[float, float]] = {}
    anchor_whisper_idx: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            si = block.a + k
            wi = block.b + k
            anchors[si] = (whisper_words[wi][1], whisper_words[wi][2])
            anchor_whisper_idx[si] = wi

    if not anchors:
        return _proportional_spans(source_words, duration), duration, 0.0

    spans = _interpolate(source_words, anchors, duration)
    trim_time = _trailing_trim_time(source_words, whisper_words, anchors, anchor_whisper_idx, duration)
    match_ratio = len(anchors) / len(source_words)
    return spans, trim_time, match_ratio
