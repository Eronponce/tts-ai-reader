import io
import re
import threading

import numpy as np
import soundfile as sf

from alignment import align_chunk
from engines import f5tts_engine, tada_engine, xtts_engine

# XTTS trunca (e frequentemente corrompe com ruido/"musica") qualquer geracao
# acima do limite por idioma -- 203 chars para "pt". 180 deixa margem.
MAX_CHARS_PER_CHUNK = 180
TRAILING_SILENCE_SECONDS = 0.15

ENGINES = {
    "xtts": xtts_engine,
    "f5tts": f5tts_engine,
    "tada": tada_engine,
}
DEFAULT_ENGINE = "xtts"

# Cada motor tem seu proprio lock (nenhum aguenta chamadas concorrentes na
# mesma instancia), mas o XTTS fica de fora: ele gerencia um pool interno de
# instancias e aceita ate xtts_engine.POOL_SIZE geracoes simultaneas. O
# Whisper tem lock separado dentro de alignment.py, entao alinhar o chunk N
# roda em paralelo com a sintese do chunk N+1.
_engine_locks = {name: threading.Lock() for name in ENGINES if name != "xtts"}

# Quantos workers de geracao o servidor deve manter: um por instancia do XTTS
# mais um, para que sempre haja um chunk em alinhamento no Whisper enquanto os
# outros sintetizam.
WORKER_COUNT = xtts_engine.POOL_SIZE + 1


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


# Se o Whisper reconheceu menos que essa fracao das palavras do texto no audio
# gerado, o chunk provavelmente saiu alucinado (ruido, "musica", fala trocada):
# gera de novo e fica com a melhor tentativa. Sampling e estocastico, entao
# cada tentativa sai diferente.
MIN_MATCH_RATIO = 0.6
MAX_SYNTHESIS_ATTEMPTS = 3


def _synthesize(engine_name: str, text: str, voice: str | None):
    engine = ENGINES[engine_name]
    lock = _engine_locks.get(engine_name)
    if lock is None:
        return engine.synthesize(text, voice=voice)
    with lock:
        return engine.synthesize(text, voice=voice)


def synthesize_chunk_with_alignment(
    text: str, engine_name: str = DEFAULT_ENGINE, voice: str | None = None
) -> tuple[bytes, list[dict]]:
    if engine_name not in ENGINES:
        engine_name = DEFAULT_ENGINE

    best_ratio = -1.0
    for attempt in range(1, MAX_SYNTHESIS_ATTEMPTS + 1):
        audio, sample_rate = _synthesize(engine_name, text, voice)
        word_spans, trim_time, match_ratio = align_chunk(text, audio, sample_rate)

        if match_ratio is None or match_ratio >= MIN_MATCH_RATIO:
            break
        if match_ratio > best_ratio:
            best_ratio = match_ratio
            best = (audio, sample_rate, word_spans, trim_time)
        print(
            f"[tts] chunk suspeito: whisper reconheceu so {match_ratio:.0%} das "
            f"palavras (tentativa {attempt}/{MAX_SYNTHESIS_ATTEMPTS}): {text[:60]!r}...",
            flush=True,
        )
    else:
        # nenhuma tentativa atingiu o minimo: usa a melhor que apareceu
        audio, sample_rate, word_spans, trim_time = best

    trim_samples = int(trim_time * sample_rate)
    if trim_samples < len(audio):
        audio = audio[:trim_samples]

    silence = np.zeros(int(sample_rate * TRAILING_SILENCE_SECONDS), dtype=np.float32)
    padded = np.concatenate([audio, silence])

    buffer = io.BytesIO()
    sf.write(buffer, padded, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue(), word_spans
