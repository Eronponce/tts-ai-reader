import os

os.environ.setdefault("COQUI_TOS_AGREED", "1")

import numpy as np
import torch
from TTS.api import TTS

_tts = None


def load_model():
    global _tts
    if _tts is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    return _tts


def _default_speaker(tts):
    return tts.speakers[0] if tts.speakers else None


def synthesize(text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
    tts = load_model()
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
    # chunking already keeps chunks short (~250 chars), so a single generation
    # call per chunk is well within XTTS's comfortable range.
    wav = tts.tts(text=text, speaker=speaker, language="pt", split_sentences=False)
    audio = np.asarray(wav, dtype=np.float32)
    return audio, sample_rate
