"""Gera os audios de referencia usados pelo engine TADA para clonar vozes.

Cada speaker embutido do XTTS-v2 fala a frase REF_TEXT uma vez; o wav vai para
voice_refs/<NomeDoSpeaker>.wav. O TADA entao clona essas vozes com a fidelidade
dele (sem pular palavras), mantendo o mesmo banco de vozes e o mesmo
characters.json dos dois engines.

Uso:
    python generate_voice_refs.py                # todas as 58 vozes (~5 min)
    python generate_voice_refs.py "Damien Black" "Brenda Stern"   # so algumas
    python generate_voice_refs.py --registry     # so as vozes do characters.json
"""

import json
import sys
from pathlib import Path

import soundfile as sf

from engines.tada_engine import REF_TEXT, VOICE_REFS_DIR
from engines.xtts_engine import load_model

PROJECT_ROOT = Path(__file__).resolve().parent


def registry_voices() -> list[str]:
    path = PROJECT_ROOT / "characters.json"
    if not path.exists():
        return []
    registry = json.loads(path.read_text(encoding="utf-8"))
    return sorted({e["voice"] for e in registry.values() if e.get("voice")})


def main():
    args = sys.argv[1:]
    tts = load_model()
    all_speakers = list(tts.speakers or [])

    if args == ["--registry"]:
        wanted = [v for v in registry_voices() if v in all_speakers]
    elif args:
        unknown = [a for a in args if a not in all_speakers]
        if unknown:
            sys.exit(f"Vozes desconhecidas: {unknown}\nDisponiveis: {all_speakers}")
        wanted = args
    else:
        wanted = all_speakers

    VOICE_REFS_DIR.mkdir(parents=True, exist_ok=True)
    sample_rate = tts.synthesizer.output_sample_rate

    for i, speaker in enumerate(wanted, 1):
        out_path = VOICE_REFS_DIR / f"{speaker}.wav"
        if out_path.exists():
            print(f"[{i}/{len(wanted)}] {speaker}: ja existe, pulando")
            continue
        wav = tts.tts(text=REF_TEXT, speaker=speaker, language="pt", split_sentences=False)
        sf.write(out_path, wav, sample_rate)
        print(f"[{i}/{len(wanted)}] {speaker}: ok")

    print(f"\nReferencias em {VOICE_REFS_DIR}")


if __name__ == "__main__":
    main()
