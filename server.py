import base64
import io
import re
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from characters import parse_script
from tts_engine import (
    DEFAULT_ENGINE,
    ENGINES,
    WORKER_COUNT,
    split_into_chunks_with_spans,
    synthesize_chunk_with_alignment,
    warm_up,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    warm_up()
    yield


app = FastAPI(lifespan=lifespan)

state_lock = threading.Lock()
narration_state: dict | None = None

HEARTBEAT_TIMEOUT_SECONDS = 15


class SplitRequest(BaseModel):
    text: str
    engine: str = "xtts"


class SeekRequest(BaseModel):
    char_offset: int


class HeartbeatRequest(BaseModel):
    chunk_index: int


def split_paragraphs(text: str) -> list[str]:
    text = text.strip()
    if re.search(r"\n\s*\n", text):
        raw_paragraphs = re.split(r"\n\s*\n+", text)
    else:
        raw_paragraphs = text.split("\n")
    return [p.strip() for p in raw_paragraphs if p.strip()]


def _should_pause(state: dict) -> bool:
    if state["stopped"]:
        return True
    if time.time() - state["last_heartbeat"] > HEARTBEAT_TIMEOUT_SECONDS:
        # No client has checked in for a while -- either the tab was closed and
        # missed sending the explicit stop signal, or it's been backgrounded/
        # asleep long enough that generating further ahead is pointless for now.
        # Generation resumes automatically when heartbeats come back.
        return True
    # While the tab is open, keep generating all the way to the end of the
    # text (no lookahead cap): the user prefers the whole chapter pre-rendered
    # over saving GPU time.
    return False


def _claim_next_locked(state: dict) -> int | None:
    # Avanca o cursor pulando chunks ja prontos ou em andamento e reivindica o
    # proximo pendente. Chamado sempre com state_lock em maos.
    chunks = state["chunks"]
    i = state["cursor_index"]
    while i < len(chunks) and chunks[i]["status"] in ("done", "generating"):
        i += 1
    state["cursor_index"] = i
    if i < len(chunks):
        chunks[i]["status"] = "generating"
        state["cursor_index"] = i + 1
        return i

    # Frente de geracao esgotada: volta e preenche chunks que ficaram para
    # tras (pulados por um seek para frente), para o capitulo inteiro ficar
    # pronto e o download do audio completo ser possivel.
    for j, chunk in enumerate(chunks):
        if chunk["status"] == "not_started":
            chunk["status"] = "generating"
            return j
    return None


def _ensure_workers_locked(state: dict):
    # Mantem ate WORKER_COUNT workers vivos, sem exceder o numero de chunks
    # pendentes. Chamado sempre com state_lock em maos.
    pending = sum(1 for c in state["chunks"] if c["status"] == "not_started")
    target = min(WORKER_COUNT, pending)
    while state["active_workers"] < target:
        state["active_workers"] += 1
        threading.Thread(target=_generation_worker, args=(state,), daemon=True).start()


def _generation_worker(state: dict):
    # Varios workers rodam em paralelo: cada um reivindica um chunk por vez e
    # o paralelismo real acontece dentro de tts_engine (pool de instancias do
    # XTTS + lock separado do Whisper).
    try:
        while True:
            with state_lock:
                if state is not narration_state or state["stopped"]:
                    return

                if _should_pause(state):
                    index = None
                else:
                    index = _claim_next_locked(state)
                    if index is None:
                        return
                    chunk = state["chunks"][index]
                    text = chunk["text"]
                    chunk_start = chunk["start_char"]
                    chunk_voice = chunk.get("voice")

            if index is None:
                time.sleep(0.5)
                continue

            try:
                audio_bytes, word_spans = synthesize_chunk_with_alignment(
                    text, engine_name=state["engine"], voice=chunk_voice
                )
            except Exception as exc:
                print(f"[worker] erro gerando chunk {index}: {exc}", flush=True)
                with state_lock:
                    if state is narration_state and state["chunks"][index]["status"] == "generating":
                        state["chunks"][index]["status"] = "not_started"
                        state["cursor_index"] = min(state["cursor_index"], index)
                time.sleep(1.0)
                continue

            for span in word_spans:
                span["start_char"] += chunk_start
                span["end_char"] += chunk_start

            with state_lock:
                chunk_ref = state["chunks"][index]
                chunk_ref["audio_bytes"] = audio_bytes
                chunk_ref["word_spans"] = word_spans
                chunk_ref["status"] = "done"
    finally:
        with state_lock:
            state["active_workers"] -= 1


@app.post("/api/split")
def split_text(req: SplitRequest):
    global narration_state

    engine = req.engine if req.engine in ENGINES else DEFAULT_ENGINE
    print(f"[split] motor selecionado: {engine}", flush=True)

    parsed = parse_script(req.text)
    if parsed is not None:
        # Modo roteiro multi-vozes: cada segmento tem sua propria voz e o
        # chunking nunca cruza a fronteira entre falas de personagens.
        full_text, segments = parsed
        chunk_spans = [
            (chunk_text, seg["start_char"] + start, seg["start_char"] + end, seg["voice"])
            for seg in segments
            for chunk_text, start, end in split_into_chunks_with_spans(seg["text"])
        ]
    else:
        paragraphs = split_paragraphs(req.text)
        full_text = "\n\n".join(paragraphs)
        chunk_spans = [
            (chunk_text, start, end, None)
            for chunk_text, start, end in split_into_chunks_with_spans(full_text)
        ]

    new_state = {
        "chunks": [
            {
                "start_char": start,
                "end_char": end,
                "text": chunk_text,
                "voice": voice,
                "status": "not_started",
                "audio_bytes": None,
                "word_spans": None,
            }
            for chunk_text, start, end, voice in chunk_spans
        ],
        "cursor_index": 0,
        "engine": engine,
        "playback_index": 0,
        "last_heartbeat": time.time(),
        "stopped": False,
        "active_workers": 0,
    }

    with state_lock:
        narration_state = new_state
        _ensure_workers_locked(new_state)

    return {"full_text": full_text, "engine": engine}


@app.post("/api/seek")
def seek(req: SeekRequest):
    with state_lock:
        state = narration_state
        if state is None or not state["chunks"]:
            raise HTTPException(400, "Nenhum texto processado ainda")

        state["last_heartbeat"] = time.time()
        state["stopped"] = False

        # Primeiro chunk que ainda nao terminou nesse offset: cobre tanto o
        # clique dentro de um chunk quanto o clique em texto nao narrado (por
        # exemplo o prefixo "Nome:" no modo roteiro), que pula para a proxima
        # fala em vez de cair no fim do texto.
        target = next(
            (i for i, chunk in enumerate(state["chunks"]) if req.char_offset < chunk["end_char"]),
            len(state["chunks"]) - 1,
        )

        state["playback_index"] = target

        chunk = state["chunks"][target]
        if chunk["status"] == "done":
            return {"chunk_index": target, "ready": True}

        # Redireciona a frente de geracao para o alvo. Chunks ja em andamento
        # em outros workers seguem ate o fim e sao aproveitados (nao da para
        # cancelar a geracao na GPU de qualquer forma).
        if chunk["status"] == "not_started":
            state["cursor_index"] = target
        _ensure_workers_locked(state)

    return {"chunk_index": target, "ready": False}


@app.get("/api/progress")
def progress():
    with state_lock:
        state = narration_state
        if state is None:
            return {"total": 0, "done": 0}
        done = sum(1 for c in state["chunks"] if c["status"] == "done")
        return {"total": len(state["chunks"]), "done": done}


@app.post("/api/heartbeat")
def heartbeat(req: HeartbeatRequest):
    with state_lock:
        state = narration_state
        if state is None:
            return {"ok": False}
        state["last_heartbeat"] = time.time()
        state["playback_index"] = req.chunk_index
        if state["stopped"]:
            return {"ok": False}
    return {"ok": True}


@app.post("/api/stop")
def stop():
    with state_lock:
        state = narration_state
        if state is not None:
            state["stopped"] = True
    return {"ok": True}


@app.get("/api/download")
def download_full_audio(format: str = "mp3"):
    if format not in ("mp3", "wav"):
        raise HTTPException(400, "Formato deve ser 'mp3' ou 'wav'")

    with state_lock:
        state = narration_state
        if state is None or not state["chunks"]:
            raise HTTPException(404, "Nenhum texto processado ainda")
        done = sum(1 for c in state["chunks"] if c["status"] == "done")
        total = len(state["chunks"])
        if done < total:
            raise HTTPException(409, f"Áudio ainda incompleto ({done}/{total} trechos prontos)")
        # audio_bytes é imutável depois que o chunk fica "done", então dá para
        # decodificar fora do lock sem risco.
        audio_parts = [c["audio_bytes"] for c in state["chunks"]]

    segments = []
    sample_rate = None
    for part in audio_parts:
        data, sr = sf.read(io.BytesIO(part), dtype="float32")
        if sample_rate is None:
            sample_rate = sr
        elif sr != sample_rate:
            # Não deve acontecer (uma sessão usa uma engine só), mas se alguma
            # voz vier com sample rate diferente, reamostra para o da sessão.
            resampled_len = int(len(data) * sample_rate / sr)
            data = np.interp(
                np.linspace(0, len(data) - 1, resampled_len),
                np.arange(len(data)),
                data,
            ).astype(np.float32)
        segments.append(data)

    buffer = io.BytesIO()
    if format == "mp3":
        sf.write(buffer, np.concatenate(segments), sample_rate, format="MP3")
        media_type = "audio/mpeg"
    else:
        sf.write(buffer, np.concatenate(segments), sample_rate, format="WAV", subtype="PCM_16")
        media_type = "audio/wav"
    return Response(
        content=buffer.getvalue(),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="narracao_completa.{format}"'},
    )


@app.get("/api/chunk/{index}/status")
def chunk_status(index: int):
    with state_lock:
        state = narration_state
        if state is None:
            raise HTTPException(404, "No session")
        if index < 0 or index >= len(state["chunks"]):
            # Not an error: this is the normal way the frontend discovers it has
            # reached the end of the text while prefetching the next chunk.
            return {"exists": False, "ready": False}
        return {"exists": True, "ready": state["chunks"][index]["status"] == "done"}


@app.get("/api/chunk/{index}")
def get_chunk(index: int):
    with state_lock:
        state = narration_state
        if state is None or index < 0 or index >= len(state["chunks"]):
            raise HTTPException(404, "Chunk not found")
        chunk = state["chunks"][index]
        if chunk["status"] != "done":
            raise HTTPException(409, "Chunk not ready yet")
        audio_b64 = base64.b64encode(chunk["audio_bytes"]).decode("ascii")
        word_spans = chunk["word_spans"]

    return {"audio_b64": audio_b64, "word_spans": word_spans}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
