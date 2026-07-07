import os
import queue
import threading

os.environ.setdefault("COQUI_TOS_AGREED", "1")

import numpy as np
import torch
from TTS.api import TTS

# Quantas copias do XTTS podem gerar em paralelo. Cada instancia ocupa ~4 GB
# de VRAM; o pool cresce sob demanda (a segunda copia so e carregada quando
# dois chunks precisam ser gerados ao mesmo tempo), entao subir esse numero
# nao custa nada ate o paralelismo real acontecer.
POOL_SIZE = max(1, int(os.environ.get("XTTS_INSTANCES", "2")))

_pool: queue.Queue = queue.Queue()
_created = 0
_create_lock = threading.Lock()
_first_instance = None


def _new_instance() -> TTS:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)


def load_model():
    """Garante a primeira instancia carregada e a retorna (uso read-only:
    lista de speakers, sample rate). A geracao em si usa o pool via _acquire."""
    global _first_instance, _created
    with _create_lock:
        if _first_instance is None:
            _first_instance = _new_instance()
            _created = 1
            _pool.put(_first_instance)
    return _first_instance


def _acquire() -> TTS:
    load_model()
    try:
        return _pool.get_nowait()
    except queue.Empty:
        pass

    global _created
    with _create_lock:
        can_create = _created < POOL_SIZE
        if can_create:
            _created += 1
    if can_create:
        try:
            return _new_instance()
        except Exception as exc:
            # Sem VRAM (ou outro erro) para mais uma copia: desiste de crescer
            # o pool e espera uma instancia existente vagar.
            with _create_lock:
                _created -= 1
            print(f"[xtts] nao consegui criar instancia extra ({exc}); esperando o pool", flush=True)

    return _pool.get()


def _release(tts: TTS):
    _pool.put(tts)


def _default_speaker(tts):
    return tts.speakers[0] if tts.speakers else None


def synthesize(text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
    tts = _acquire()
    try:
        speaker = voice if voice and voice in (tts.speakers or []) else _default_speaker(tts)
        sample_rate = tts.synthesizer.output_sample_rate

        # split_sentences=True (the default) makes coqui-tts internally re-split our
        # already-short chunk into individual sentences and synthesize each one as
        # its own separate generation, then splice them together. Every one of those
        # internal splits ends right at a period with nothing following it, which is
        # exactly the condition that makes XTTS hallucinate trailing content (often
        # literally the word "ponto") -- so it was happening at nearly every sentence
        # boundary, not just at the end of our own chunk. Synthesizing the whole
        # chunk as one continuous generation avoids that repeated exposure; our own
        # chunking already keeps chunks short, so a single generation call per chunk
        # is well within XTTS's comfortable range.
        #
        # Sampling mais conservador que o default do modelo (temperature 0.75 /
        # repetition_penalty 5.0): reduz a chance de o decoder autoregressivo
        # "viajar" e gerar ruido/musica no meio da fala.
        wav = tts.tts(
            text=text,
            speaker=speaker,
            language="pt",
            split_sentences=False,
            temperature=0.65,
            repetition_penalty=10.0,
            top_k=50,
            top_p=0.85,
        )
    finally:
        _release(tts)
    audio = np.asarray(wav, dtype=np.float32)
    return audio, sample_rate
