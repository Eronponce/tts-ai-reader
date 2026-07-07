const textInput = document.getElementById("text-input");
const processBtn = document.getElementById("process-btn");
const inputSection = document.getElementById("input-section");
const readingSection = document.getElementById("reading-section");
const textContainer = document.getElementById("text-container");
const backBtn = document.getElementById("back-btn");
const progressFill = document.getElementById("progress-fill");
const speedControls = document.getElementById("speed-controls");
const loadingOverlay = document.getElementById("loading-overlay");
const pauseBtn = document.getElementById("pause-btn");
const downloadBtn = document.getElementById("download-btn");
const engineSelect = document.getElementById("engine-select");

// Two <audio> elements, ping-ponged: while one plays, the other preloads the
// next chunk so the handoff on "ended" is (near-)instant. Native <audio> with
// preservesPitch gives us speed changes without the "chipmunk" pitch shift that
// Web Audio API's AudioBufferSourceNode.playbackRate has no way to avoid.
let activeAudio = new Audio();
let standbyAudio = new Audio();
activeAudio.preservesPitch = true;
standbyAudio.preservesPitch = true;

let currentWordSpans = null;
let currentChunkIndex = 0;
let hasStartedPlayback = false;
let playbackToken = 0;
let currentSpeed = 1;
let isFirstPlaybackOfSession = true;
let activeWordEl = null;
let highlightRAF = null;
let heartbeatInterval = null;
let hintPrefix = "";
const chunkCache = new Map();

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Tells the server "I'm still here, currently around this chunk" every few
// seconds. The backend uses this both to know when to stop background
// generation (tab closed/backgrounded too long) and to cap how far ahead of
// actual playback it's willing to generate.
function startHeartbeat() {
  stopHeartbeat();
  heartbeatInterval = setInterval(async () => {
    fetch("/api/heartbeat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chunk_index: currentChunkIndex }),
    }).catch(() => {});

    try {
      const res = await fetch("/api/progress");
      const p = await res.json();
      if (p.total > 0 && hintPrefix) {
        const status = p.done >= p.total ? "capítulo completo" : `gerando áudio ${p.done}/${p.total}`;
        document.querySelector("#reading-section .hint").textContent =
          `${hintPrefix} — ${status} — clique em qualquer palavra para ouvir a partir dali.`;
      }
      downloadBtn.disabled = !(p.total > 0 && p.done >= p.total);
    } catch (e) {}
  }, 3000);
}

function stopHeartbeat() {
  if (heartbeatInterval) {
    clearInterval(heartbeatInterval);
    heartbeatInterval = null;
  }
}

function stopServerGeneration() {
  navigator.sendBeacon("/api/stop");
}

window.addEventListener("pagehide", stopServerGeneration);

function waitForLoadedMetadata(audio) {
  return new Promise((resolve) => {
    if (audio.readyState >= 1) resolve();
    else audio.addEventListener("loadedmetadata", resolve, { once: true });
  });
}

processBtn.addEventListener("click", async () => {
  const text = textInput.value.trim();
  if (!text) return;

  const res = await fetch("/api/split", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, engine: engineSelect.value }),
  });
  const data = await res.json();

  stopPlayback();
  playbackToken += 1;
  isFirstPlaybackOfSession = true;
  chunkCache.clear();
  downloadBtn.disabled = true;
  renderText(data.full_text);

  if (data.engine) {
    const engineNames = { tada: "TADA", xtts: "XTTS-v2", f5tts: "F5-TTS" };
    hintPrefix = `Motor: ${engineNames[data.engine] || data.engine}`;
    document.querySelector("#reading-section .hint").textContent =
      `${hintPrefix} — clique em qualquer palavra para começar a narração a partir dali.`;
  }

  inputSection.classList.add("hidden");
  readingSection.classList.remove("hidden");
  startHeartbeat();
});

backBtn.addEventListener("click", () => {
  stopPlayback();
  playbackToken += 1;
  stopHeartbeat();
  stopServerGeneration();
  readingSection.classList.add("hidden");
  inputSection.classList.remove("hidden");
});

function renderText(fullText) {
  textContainer.innerHTML = "";

  const wordRe = /\S+/g;
  let lastIndex = 0;
  let match;
  while ((match = wordRe.exec(fullText)) !== null) {
    const start = match.index;
    if (start > lastIndex) {
      textContainer.appendChild(document.createTextNode(fullText.slice(lastIndex, start)));
    }
    const span = document.createElement("span");
    span.className = "word";
    span.textContent = match[0];
    span.dataset.start = start;
    span.addEventListener("click", () => onWordClick(span, start));
    textContainer.appendChild(span);
    lastIndex = start + match[0].length;
  }
  if (lastIndex < fullText.length) {
    textContainer.appendChild(document.createTextNode(fullText.slice(lastIndex)));
  }
}

async function onWordClick(wordEl, charOffset) {
  const myToken = ++playbackToken;
  stopPlayback();

  const showFullOverlay = isFirstPlaybackOfSession;
  if (showFullOverlay) {
    loadingOverlay.classList.remove("hidden");
  } else {
    wordEl.classList.add("loading");
  }

  const finishLoadingUI = () => {
    loadingOverlay.classList.add("hidden");
    wordEl.classList.remove("loading");
  };

  try {
    const seekRes = await fetch("/api/seek", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ char_offset: charOffset }),
    });
    if (myToken !== playbackToken) return;
    const seekData = await seekRes.json();

    const ready = await waitUntilReady(seekData.chunk_index, myToken);
    if (myToken !== playbackToken || !ready) return;

    const { url, wordSpans } = await getChunk(seekData.chunk_index);
    if (myToken !== playbackToken) return;

    const matched = wordSpans.find((s) => s.start_char <= charOffset && charOffset < s.end_char);
    const offset = matched ? matched.start_time : 0;

    isFirstPlaybackOfSession = false;
    await playChunk(seekData.chunk_index, url, wordSpans, offset, myToken);
  } finally {
    finishLoadingUI();
  }
}

async function waitUntilReady(chunkIndex, myToken) {
  while (true) {
    if (myToken !== playbackToken) return false;
    const res = await fetch(`/api/chunk/${chunkIndex}/status`);
    if (!res.ok) return false;
    const data = await res.json();
    if (data.exists === false) return false;
    if (data.ready) return true;
    await sleep(300);
  }
}

async function getChunk(chunkIndex) {
  if (chunkCache.has(chunkIndex)) return chunkCache.get(chunkIndex);
  const res = await fetch(`/api/chunk/${chunkIndex}`);
  if (!res.ok) throw new Error(`chunk ${chunkIndex} not available`);
  const data = await res.json();
  const bytes = Uint8Array.from(atob(data.audio_b64), (c) => c.charCodeAt(0));
  const blob = new Blob([bytes], { type: "audio/wav" });
  const url = URL.createObjectURL(blob);
  const entry = { url, wordSpans: data.word_spans };
  chunkCache.set(chunkIndex, entry);
  return entry;
}

async function prepareNextChunk(chunkIndex, myToken) {
  const ready = await waitUntilReady(chunkIndex, myToken);
  if (!ready || myToken !== playbackToken) return null;
  try {
    const data = await getChunk(chunkIndex);
    // Preload into the element that's currently on standby, so the handoff in
    // onended just has to swap pointers and call play().
    standbyAudio.src = data.url;
    standbyAudio.playbackRate = currentSpeed;
    await waitForLoadedMetadata(standbyAudio);
    if (myToken !== playbackToken) return null;
    return data;
  } catch (e) {
    return null;
  }
}

async function playChunk(chunkIndex, url, wordSpans, offset, myToken) {
  if (myToken !== playbackToken) return;

  const alreadyLoaded = activeAudio.src === url && activeAudio.readyState >= 1;

  activeAudio.onended = null;
  currentWordSpans = wordSpans;
  currentChunkIndex = chunkIndex;
  hasStartedPlayback = true;

  if (!alreadyLoaded) {
    activeAudio.pause();
    activeAudio.src = url;
    activeAudio.playbackRate = currentSpeed;
    await waitForLoadedMetadata(activeAudio);
    if (myToken !== playbackToken) return;
  } else {
    activeAudio.playbackRate = currentSpeed;
  }

  activeAudio.currentTime = offset;

  const nextChunkPromise = prepareNextChunk(chunkIndex + 1, myToken);

  activeAudio.onended = async () => {
    if (myToken !== playbackToken) return;
    const next = await nextChunkPromise;
    if (myToken !== playbackToken) return;
    if (next) {
      [activeAudio, standbyAudio] = [standbyAudio, activeAudio];
      playChunk(chunkIndex + 1, next.url, next.wordSpans, 0, myToken);
    } else {
      stopPlayback();
    }
  };

  await activeAudio.play();
  if (myToken !== playbackToken) return;

  updatePauseButton();
  startHighlightLoop();
}

function togglePause() {
  if (!hasStartedPlayback) return;
  if (activeAudio.paused) {
    activeAudio.play();
  } else {
    activeAudio.pause();
  }
  updatePauseButton();
}

function updatePauseButton() {
  pauseBtn.disabled = !hasStartedPlayback;
  pauseBtn.textContent = hasStartedPlayback && !activeAudio.paused ? "⏸ Pausar" : "▶ Continuar";
}

pauseBtn.addEventListener("click", togglePause);

// O download é servido pelo backend com Content-Disposition: attachment, então
// navegar para a URL baixa o arquivo sem sair da página.
downloadBtn.addEventListener("click", () => {
  window.location.href = "/api/download?format=mp3";
});

function stopPlayback() {
  activeAudio.onended = null;
  activeAudio.pause();
  standbyAudio.onended = null;
  standbyAudio.pause();

  if (highlightRAF) {
    cancelAnimationFrame(highlightRAF);
    highlightRAF = null;
  }
  clearActiveWordHighlight();
  currentWordSpans = null;
  hasStartedPlayback = false;
  progressFill.style.width = "0%";
  updatePauseButton();
}

function startHighlightLoop() {
  if (highlightRAF) cancelAnimationFrame(highlightRAF);

  function tick() {
    if (!currentWordSpans) return;

    const position = activeAudio.currentTime;
    const duration = activeAudio.duration || 0;
    const pct = duration > 0 ? Math.min(100, Math.max(0, (position / duration) * 100)) : 0;
    progressFill.style.width = `${pct}%`;

    const span = currentWordSpans.find((s) => s.start_time <= position && position < s.end_time);
    highlightWordAt(span ? span.start_char : null);

    highlightRAF = requestAnimationFrame(tick);
  }
  tick();
}

function highlightWordAt(startChar) {
  if (activeWordEl && parseInt(activeWordEl.dataset.start, 10) === startChar) return;
  clearActiveWordHighlight();
  if (startChar === null || startChar === undefined) return;
  const el = textContainer.querySelector(`.word[data-start="${startChar}"]`);
  if (el) {
    el.classList.add("playing");
    activeWordEl = el;
  }
}

function clearActiveWordHighlight() {
  if (activeWordEl) {
    activeWordEl.classList.remove("playing");
    activeWordEl = null;
  }
}

speedControls.querySelectorAll("button[data-speed]").forEach((btn) => {
  btn.addEventListener("click", () => {
    currentSpeed = parseFloat(btn.dataset.speed);
    activeAudio.playbackRate = currentSpeed;
    standbyAudio.playbackRate = currentSpeed;

    speedControls.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
  });
});
