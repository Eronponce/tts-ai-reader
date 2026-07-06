import io
import re
import threading

import numpy as np
import soundfile as sf

from alignment import align_chunk
from engines import f5tts_engine, tada_engine, xtts_engine

MAX_CHARS_PER_CHUNK = 250
TRAILING_SILENCE_SECONDS = 0.15

ENGINES = {
    "xtts": xtts_engine,
    "f5tts": f5tts_engine,
    "tada": tada_engine,
}
DEFAULT_ENGINE = "tada"

_generation_lock = threading.Lock()


def warm_up(engine_name: str = DEFAULT_ENGINE):
    ENGINES[engine_name].load_model()


def _split_sentences_with_spans(
    text: str, sep_pattern: str = r"(?<=[.!?])\s+"
) -> list[tuple[str, int, int]]:
    sep_matches = list(re.finditer(sep_pattern, text))
    starts = [0] + [m.end() for m in sep_matches]
    ends = [m.start() for m in sep_matches] + [len(text)]

    sentences = []
    for seg_start, seg_end in zip(starts, ends):
        raw = text[seg_start:seg_end]
        stripped = raw.strip()
        if not stripped:
            continue
        offset = raw.index(stripped)
        real_start = seg_start + offset
        real_end = real_start + len(stripped)
        sentences.append((stripped, real_start, real_end))
    return sentences


def split_into_chunks_with_spans(
    text: str, max_chars: int = MAX_CHARS_PER_CHUNK
) -> list[tuple[str, int, int]]:
    sentences = []
    for sentence, start, end in _split_sentences_with_spans(text):
        if len(sentence) <= max_chars:
            sentences.append((sentence, start, end))
            continue
        # Roteiros sem ponto final (regra do TEMPLATE_IA) podem ter "frases"
        # maiores que o limite de um chunk: quebra nas virgulas nesse caso.
        for sub, sub_start, sub_end in _split_sentences_with_spans(sentence, r"(?<=,)\s+"):
            sentences.append((sub, start + sub_start, start + sub_end))

    chunks: list[tuple[str, int, int]] = []
    current_start = None
    current_end = None
    current_len = 0

    for sentence, start, end in sentences:
        sentence_len = len(sentence)
        if current_start is not None and current_len + 1 + sentence_len > max_chars:
            chunks.append((text[current_start:current_end], current_start, current_end))
            current_start = None

        if current_start is None:
            current_start = start
            current_end = end
            current_len = sentence_len
        else:
            current_end = end
            current_len += 1 + sentence_len

    if current_start is not None:
        chunks.append((text[current_start:current_end], current_start, current_end))

    return chunks


def synthesize_chunk_with_alignment(
    text: str, engine_name: str = DEFAULT_ENGINE, voice: str | None = None
) -> tuple[bytes, list[dict]]:
    engine = ENGINES.get(engine_name, ENGINES[DEFAULT_ENGINE])

    # Only one GPU generation (TTS or Whisper) at a time: several worker threads
    # may exist momentarily (e.g. right after a seek), but no engine is safe for
    # concurrent calls.
    with _generation_lock:
        audio, sample_rate = engine.synthesize(text, voice=voice)
        word_spans, trim_time = align_chunk(text, audio, sample_rate)

    trim_samples = int(trim_time * sample_rate)
    if trim_samples < len(audio):
        audio = audio[:trim_samples]

    silence = np.zeros(int(sample_rate * TRAILING_SILENCE_SECONDS), dtype=np.float32)
    padded = np.concatenate([audio, silence])

    buffer = io.BytesIO()
    sf.write(buffer, padded, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue(), word_spans
