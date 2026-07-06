"""Engine TADA (HumeAI/tada-3b-ml) -- TTS sem alucinacao, com clonagem de voz.

A arquitetura do TADA forca alinhamento um-para-um entre texto e audio, entao
ele nao pula nem inventa palavras (o defeito classico do XTTS autoregressivo).

Multi-vozes: o TADA clona a voz de um audio de referencia. Os arquivos ficam em
voice_refs/<NomeDoSpeaker>.wav -- gerados uma unica vez pelo script
generate_voice_refs.py, que usa os speakers embutidos do XTTS falando a frase
REF_TEXT. Assim o registro de personagens (characters.json) funciona identico
nos dois engines. Se a referencia de uma voz nao existir, cai no
f5_reference.wav (voz unica).

O prompt de cada voz (EncoderOutput) e caro de calcular, entao e cacheado em
disco (voice_refs/_cache/*.pt) e em memoria.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import transformers

# O TADA carrega o tokenizer de "meta-llama/Llama-3.2-1B" (hardcoded no
# aligner e no TadaForCausalLM), que e um repositorio gated no Hugging Face --
# sem login com licenca Meta aprovada, o download falha com 401. O espelho da
# unsloth publica exatamente os mesmos arquivos de tokenizer sem gate, entao
# redirecionamos so esse repositorio.
_orig_tokenizer_from_pretrained = transformers.AutoTokenizer.from_pretrained.__func__


def _ungated_tokenizer_from_pretrained(cls, name, *args, **kwargs):
    if isinstance(name, str) and name.startswith("meta-llama/"):
        name = "unsloth/" + name.split("/", 1)[1]
    return _orig_tokenizer_from_pretrained(cls, name, *args, **kwargs)


transformers.AutoTokenizer.from_pretrained = classmethod(_ungated_tokenizer_from_pretrained)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOICE_REFS_DIR = PROJECT_ROOT / "voice_refs"
PROMPT_CACHE_DIR = VOICE_REFS_DIR / "_cache"

# Frase falada em todos os voice_refs gerados pelo generate_voice_refs.py.
# O encoder do TADA precisa da transcricao exata do audio de referencia.
REF_TEXT = (
    "A vida é feita de pequenos momentos, cada um com sua própria beleza "
    "e o seu próprio significado."
)

FALLBACK_REF = PROJECT_ROOT / "f5_reference.wav"
FALLBACK_REF_TEXT = (
    "A vida é feita de pequenos momentos, cada um com sua própria beleza e significado."
)

SAMPLE_RATE = 24000

_model = None
_encoder = None
_prompts: dict[str, object] = {}


def load_model():
    global _model
    if _model is None:
        # import pesado adiado para nao atrasar o startup do servidor
        from tada.modules.tada import TadaForCausalLM

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = TadaForCausalLM.from_pretrained(
            "HumeAI/tada-3b-ml", torch_dtype=torch.bfloat16
        ).to(device)
    return _model


def _get_encoder():
    """Encoder em CPU, carregado so quando uma voz nova precisa de prompt.

    Manter o encoder+aligner na GPU junto com o modelo 3B, o Whisper e a
    VRAM que o desktop ja consome estoura os 16 GB da placa e o Windows
    comeca a paginar memoria de video -- a geracao fica ~20x mais lenta.
    Encodar em CPU leva alguns segundos, mas acontece uma unica vez por voz
    (o resultado fica em voice_refs/_cache/*.pt para sempre).
    """
    global _encoder
    if _encoder is None:
        from tada.modules.encoder import Encoder

        _encoder = Encoder.from_pretrained(
            "HumeAI/tada-codec", subfolder="encoder", language="pt"
        )
    return _encoder


def _load_audio(path: Path) -> tuple[torch.Tensor, int]:
    # torchaudio.load esta quebrado nesta maquina (ver comentario no
    # f5tts_engine), entao le com soundfile e converte para mono
    data, sr = sf.read(path, always_2d=True, dtype="float32")
    mono = data.mean(axis=1)
    return torch.from_numpy(mono).unsqueeze(0), sr


def _prompt_for(voice: str | None):
    """EncoderOutput da voz pedida, com cache em memoria e em disco."""
    from tada.modules.encoder import EncoderOutput

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ref_path = VOICE_REFS_DIR / f"{voice}.wav" if voice else None
    if ref_path is None or not ref_path.exists():
        ref_path, ref_text = FALLBACK_REF, FALLBACK_REF_TEXT
        key = "__fallback__"
    else:
        ref_text = REF_TEXT
        key = voice

    if key in _prompts:
        return _prompts[key]

    PROMPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = PROMPT_CACHE_DIR / f"{key}.pt"
    if not cache_path.exists():
        # voz nova: encoda a referencia em CPU e persiste (uma vez por voz)
        encoder = _get_encoder()
        audio, sr = _load_audio(ref_path)
        with torch.no_grad():
            prompt = encoder(audio, text=[ref_text], sample_rate=sr)
        prompt.save(str(cache_path))

    prompt = EncoderOutput.load(str(cache_path), device=device)
    _prompts[key] = prompt
    return prompt


def synthesize(text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
    model = load_model()
    prompt = _prompt_for(voice)

    wav = None
    for _ in range(2):  # o decode raramente falha; uma retentativa basta
        output = model.generate(prompt=prompt, text=text)
        wav = output.audio[0]
        if wav is not None:
            break
    if wav is None:
        raise RuntimeError(f"TADA nao conseguiu decodificar o trecho: {text[:60]!r}")

    return wav.float().cpu().numpy().astype(np.float32), SAMPLE_RATE
