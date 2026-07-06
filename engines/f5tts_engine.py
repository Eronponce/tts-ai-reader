from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


def _patched_load(
    uri,
    frame_offset=0,
    num_frames=-1,
    normalize=True,
    channels_first=True,
    format=None,
    buffer_size=4096,
    backend=None,
):
    # F5-TTS calls torchaudio.load() internally, which since torchaudio 2.9 always
    # goes through TorchCodec -- and TorchCodec needs FFmpeg's *shared* library
    # build. This machine only has the static "full_build" FFmpeg distribution (no
    # separate DLLs for TorchCodec to link against), so loading the reference audio
    # fails. Replace it with a soundfile-based implementation instead.
    data, sr = sf.read(uri, always_2d=True, dtype="float32")
    waveform = torch.from_numpy(data.T)  # (channels, frames)
    if frame_offset or num_frames != -1:
        end = None if num_frames == -1 else frame_offset + num_frames
        waveform = waveform[:, frame_offset:end]
    return waveform, sr


torchaudio.load = _patched_load

from f5_tts.api import F5TTS  # noqa: E402  (must import after the monkeypatch above)

CHECKPOINT_REPO = "firstpixel/F5-TTS-pt-br"
CHECKPOINT_FILE = "pt-br/model_last.safetensors"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_AUDIO = PROJECT_ROOT / "f5_reference.wav"
REFERENCE_TEXT = "A vida é feita de pequenos momentos, cada um com sua própria beleza e significado."

_model = None


def _vocab_path() -> Path:
    import f5_tts

    # f5_tts is a namespace package (no __init__.py), so __file__ is None --
    # use __path__ instead.
    return Path(f5_tts.__path__[0]) / "infer" / "examples" / "vocab.txt"


def load_model():
    global _model
    if _model is None:
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(CHECKPOINT_REPO, CHECKPOINT_FILE)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # The pt-BR finetune was trained on the original F5TTS_Base architecture,
        # not the newer F5TTS_v1_Base that the F5TTS class defaults to -- loading
        # it as v1 "works" (no shape errors) but produces garbled audio.
        _model = F5TTS(
            model="F5TTS_Base",
            ckpt_file=ckpt_path,
            vocab_file=str(_vocab_path()),
            device=device,
            use_ema=True,
        )
    return _model


def synthesize(text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
    # F5-TTS usa uma unica voz de referencia; multi-vozes so no XTTS por ora.
    model = load_model()
    wav, sample_rate, _ = model.infer(
        ref_file=str(REFERENCE_AUDIO),
        ref_text=REFERENCE_TEXT,
        gen_text=text,
    )
    return np.asarray(wav, dtype=np.float32), sample_rate
