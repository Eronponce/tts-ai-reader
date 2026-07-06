"""Registro persistente de personagens e parser do formato de roteiro multi-vozes.

Formato aceito (gerado pela IA de texto a partir do TEMPLATE_IA.md):

    [PERSONAGENS]
    Natsuki: homem
    Han: mulher

    [ROTEIRO]
    Narrador: O sol nascia sobre a vila.
    Natsuki: Eu nao vou desistir!

Cada personagem recebe uma voz embutida do XTTS-v2 de forma deterministica
(hash do nome -> indice na pool do genero), evitando vozes ja usadas por outros
personagens enquanto houver vozes livres. A atribuicao fica salva em
characters.json -- para trocar a voz de alguem, basta editar o "voice" la.
"""

import hashlib
import json
import re
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
REGISTRY_PATH = PROJECT_ROOT / "characters.json"

NARRATOR_NAME = "Narrador"
NARRATOR_DEFAULT_VOICE = "Damien Black"

# Speakers embutidos do XTTS-v2 (58 no total), separados por genero de ouvido/
# classificacao da comunidade. Nomes conferidos contra o speakers_xtts.pth
# baixado nesta maquina.
FEMALE_POOL = [
    "Claribel Dervla", "Daisy Studious", "Gracie Wise", "Tammie Ema",
    "Alison Dietlinde", "Ana Florence", "Annmarie Nele", "Asya Anara",
    "Brenda Stern", "Gitta Nikolina", "Henriette Usha", "Sofia Hellen",
    "Tammy Grit", "Tanja Adelina", "Vjollca Johnnie", "Nova Hogarth",
    "Maja Ruoho", "Uta Obando", "Lidiya Szekeres", "Chandra MacFarland",
    "Szofi Granger", "Camilla Holmström", "Lilya Stainthorpe",
    "Zofija Kendrick", "Narelle Moon", "Barbora MacLean",
    "Alexandra Hisakawa", "Alma María", "Rosemary Okafor", "Suad Qasim",
]
MALE_POOL = [
    "Andrew Chipper", "Badr Odhiambo", "Dionisio Schuyler", "Royston Min",
    "Viktor Eka", "Abrahan Mack", "Adde Michal", "Baldur Sanjin",
    "Craig Gutsy", "Damien Black", "Gilberto Mathias", "Ilkin Urbano",
    "Kazuhiko Atallah", "Ludvig Milivoj", "Torcull Diarmuid",
    "Viktor Menelaos", "Zacharie Aimilios", "Ige Behringer",
    "Filip Traverse", "Damjan Chapman", "Wulf Carlevaro", "Aaron Dreschner",
    "Kumar Dahl", "Eugenio Mataracı", "Ferran Simen", "Xavier Hayasaka",
    "Luis Moray", "Marcos Rudaski",
]

GENDER_WORDS = {
    "homem": "male", "masculino": "male", "m": "male", "male": "male",
    "mulher": "female", "feminino": "female", "f": "female", "female": "female",
}

_MALE_LABEL_HINTS = {
    "homem", "senhor", "garoto", "menino", "rapaz", "velho", "rei",
    "príncipe", "principe", "pai", "avô", "tio", "irmão", "irmao", "soldado",
}
_FEMALE_LABEL_HINTS = {
    "mulher", "senhora", "garota", "menina", "moça", "moca", "velha",
    "rainha", "princesa", "mãe", "mae", "avó", "tia", "irmã", "irma",
}

_SECTION_RE = re.compile(r"^\s*\[(PERSONAGENS|ROTEIRO)\]\s*$", re.IGNORECASE)
_LINE_RE = re.compile(r"^([^:\n]{1,60}?):\s*(\S.*)$")
_NAME_CONNECTORS = {"de", "da", "do", "das", "dos", "e"}

_registry_lock = threading.Lock()


def _load_registry() -> dict:
    if REGISTRY_PATH.exists():
        try:
            return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_registry(registry: dict):
    REGISTRY_PATH.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _pool_for(gender: str) -> list[str]:
    if gender == "male":
        return MALE_POOL
    if gender == "female":
        return FEMALE_POOL
    # genero desconhecido: intercala as pools para nao enviesar
    mixed = []
    for m, f in zip(MALE_POOL, FEMALE_POOL):
        mixed.extend([m, f])
    return mixed


def voice_for(name: str, gender: str | None = None) -> str:
    """Voz fixa e reprodutivel para um personagem.

    Se ja existe no registro, reutiliza (inclusive overrides manuais feitos
    no characters.json). Se nao, deriva do hash do nome dentro da pool do
    genero, pulando vozes ja ocupadas enquanto houver livres, e persiste.
    """
    with _registry_lock:
        registry = _load_registry()
        entry = registry.get(name)
        if entry and entry.get("voice"):
            return entry["voice"]

        if name == NARRATOR_NAME:
            voice = NARRATOR_DEFAULT_VOICE
        else:
            pool = _pool_for(gender or "unknown")
            used = {e.get("voice") for e in registry.values()}
            if name != NARRATOR_NAME:
                used.add(NARRATOR_DEFAULT_VOICE)  # narrador mantem voz exclusiva
            idx = int(hashlib.md5(name.encode("utf-8")).hexdigest(), 16) % len(pool)
            voice = next(
                (
                    pool[(idx + i) % len(pool)]
                    for i in range(len(pool))
                    if pool[(idx + i) % len(pool)] not in used
                ),
                pool[idx],  # pool esgotada: aceita compartilhar
            )

        registry[name] = {"gender": gender or "unknown", "voice": voice}
        _save_registry(registry)
        return voice


def _gender_from_label(name: str) -> str | None:
    """Deduz o genero de rotulos como "Homem Misterioso" ou "Garota Um"
    quando o personagem nao foi declarado em [PERSONAGENS]."""
    words = {w.lower() for w in name.split()}
    if words & _MALE_LABEL_HINTS:
        return "male"
    if words & _FEMALE_LABEL_HINTS:
        return "female"
    return None


def _looks_like_name(candidate: str) -> bool:
    words = candidate.split()
    if not 1 <= len(words) <= 4:
        return False
    for i, word in enumerate(words):
        if i > 0 and word.lower() in _NAME_CONNECTORS:
            continue
        if not word[0].isupper():
            return False
    return True


def parse_script(text: str) -> tuple[str, list[dict]] | None:
    """Interpreta o formato de roteiro multi-vozes.

    Retorna None quando o texto nao esta no formato (modo texto puro segue o
    fluxo antigo). Caso contrario, retorna (full_text, segments), onde
    full_text e o texto exibido na tela ("Nome: fala" por paragrafo) e cada
    segment aponta o trecho falado dentro dele:

        {"speaker": str, "voice": str, "text": str, "start_char": int}

    start_char e a posicao da fala no full_text ja SEM o prefixo "Nome: ",
    porque so a fala e sintetizada/alinhada -- o prefixo fica visivel mas
    nunca e narrado nem recebe highlight.
    """
    # sem os marcadores [PERSONAGENS]/[ROTEIRO] e texto puro: fluxo antigo
    if not re.search(r"^\s*\[(PERSONAGENS|ROTEIRO)\]\s*$", text, re.IGNORECASE | re.MULTILINE):
        return None

    genders: dict[str, str] = {}
    raw_segments: list[list[str]] = []  # [speaker, texto acumulado]
    section = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        header = _SECTION_RE.match(line)
        if header:
            section = header.group(1).upper()
            continue

        if section == "PERSONAGENS":
            decl = _LINE_RE.match(line)
            if decl and decl.group(2).strip().lower() in GENDER_WORDS:
                genders[decl.group(1).strip()] = GENDER_WORDS[decl.group(2).strip().lower()]
                continue
            # linha que nao e declaracao: a IA provavelmente omitiu o
            # [ROTEIRO] -- cai para o tratamento de roteiro
            section = "ROTEIRO"

        match = _LINE_RE.match(line)
        speaker = match.group(1).strip() if match else None
        known = speaker is not None and (
            speaker == NARRATOR_NAME
            or speaker in genders
            or any(seg[0] == speaker for seg in raw_segments)
        )
        if match and (known or _looks_like_name(speaker)):
            raw_segments.append([speaker, match.group(2).strip()])
        elif raw_segments:
            # continuacao da fala anterior (linha sem prefixo valido)
            raw_segments[-1][1] += " " + line
        else:
            raw_segments.append([NARRATOR_NAME, line])

    if not raw_segments:
        return None

    # narrador recebe voz primeiro para garantir exclusividade da voz dele
    voices: dict[str, str] = {NARRATOR_NAME: voice_for(NARRATOR_NAME)}
    for speaker, _ in raw_segments:
        if speaker not in voices:
            voices[speaker] = voice_for(speaker, genders.get(speaker) or _gender_from_label(speaker))

    segments: list[dict] = []
    parts: list[str] = []
    offset = 0
    for speaker, speech in raw_segments:
        display = f"{speaker}: {speech}"
        segments.append(
            {
                "speaker": speaker,
                "voice": voices[speaker],
                "text": speech,
                "start_char": offset + len(speaker) + 2,
            }
        )
        parts.append(display)
        offset += len(display) + 2  # separador "\n\n"

    return "\n\n".join(parts), segments
