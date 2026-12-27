// Cue: the page. Logic that can be tested lives in core.js.
import {
  addPhrase, centerCrop, describePlace, phraseKind, phraseProbs, recordTap, suggest, toTensorData,
} from "./core.js";

// Where the model lives. Local copy first; set MODEL_URL to a hosted copy when deployed.
const MODEL_URL = "model/scene_int8.onnx";
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const STORAGE_KEY = "cue.v1";
const SCAN_EVERY_MS = 1500;
const SMOOTHING = 0.5; // how much each new camera frame moves the estimate

const $ = (id) => document.getElementById(id);
const el = {
  video: $("video"), photo: $("photo"), viewportEmpty: $("viewport-empty"),
  scene: $("scene"), status: $("status"), cameraBtn: $("camera-btn"), cameraLabel: $("camera-label"),
  photoInput: $("photo-input"), guessLine: $("guess-line"),
  message: $("message"), messageText: $("message-text"), repeatBtn: $("repeat-btn"),
  form: $("type-form"), input: $("type-input"), sayBtn: $("say-btn"), saveBtn: $("save-btn"),
  board: $("board"), boardEmpty: $("board-empty"), resetBtn: $("reset-btn"),
};

const state = {
  data: null,
  counts: [],          // per phrase: soft counts per scene (null = never tapped)
  custom: [],          // the user's own phrases
  sceneProbs: null,    // latest estimate of P(scene | photo)
  shownScene: null,    // scene the board was last arranged for
  session: null,
  modelPromise: null,
  stream: null,
  timer: null,
  lastSaid: "",
};

// ---------------------------------------------------------------- storage

function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    return { counts: saved.counts || {}, custom: saved.custom || [] };
  } catch {
    return { counts: {}, custom: [] };
  }
}

function save() {
  const counts = {};
  state.counts.forEach((row, i) => { if (row) counts[state.data.phrases[i]] = row; });
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ counts, custom: state.custom }));
  } catch { /* private mode or full: learning just won't persist */ }
}

// ---------------------------------------------------------------- board

function boardSize() {
  return window.matchMedia("(min-width: 640px)").matches ? 9 : 6;
}

function currentSceneProbs() {
  // Before any photo: every place equally likely, so the most common phrases show.
  const n = state.data.scenes.length;
  return state.sceneProbs || new Array(n).fill(1 / n);
}

function renderBoard() {
  const { phrases } = state.data;
  const scores = phraseProbs(currentSceneProbs(), state.data.phrase_given_scene, state.counts);
  const typed = el.input.value;
  const picks = suggest(phrases, scores, typed, boardSize());

  el.board.replaceChildren(...picks.map((i) => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.className = `tile kind-${phraseKind(phrases[i])}`;
    if (state.custom.includes(phrases[i])) b.classList.add("is-mine");
    b.textContent = phrases[i];
    b.addEventListener("click", () => sayPhrase(i));
    li.append(b);
    return li;
  }));

  const typedClean = typed.trim();
  el.boardEmpty.hidden = picks.length > 0 || !typedClean;
  el.sayBtn.disabled = !typedClean;
  const known = phrases.some((p) => p.toLowerCase() === typedClean.toLowerCase());
  el.saveBtn.hidden = !typedClean || known;
}

// ---------------------------------------------------------------- speaking

function speak(text) {
  state.lastSaid = text;
  el.message.classList.remove("is-empty", "is-speaking");
  void el.message.offsetWidth; // restart the animation
  el.message.classList.add("is-speaking");
  el.messageText.textContent = text;
  el.repeatBtn.hidden = false;
  if ("speechSynthesis" in window) {
    speechSynthesis.cancel();
    speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  }
}

function sayPhrase(i) {
  speak(state.data.phrases[i]);
  recordTap(state.counts, i, currentSceneProbs());
  save();
  // The board doesn't reshuffle under your finger: AAC users rely on tiles
  // staying put. New order shows up when the place changes or you type.
  if (el.input.value) {
    el.input.value = "";
    renderBoard();
  }
}

function saveTyped() {
  const text = el.input.value.trim();
  if (!text) return;
  const i = addPhrase(state.data, state.counts, text);
  if (!state.custom.includes(state.data.phrases[i])) state.custom.push(state.data.phrases[i]);
  recordTap(state.counts, i, currentSceneProbs());
  save();
  el.input.value = "";
  el.status.textContent = `Saved "${state.data.phrases[i]}".`;
  renderBoard();
}

// ---------------------------------------------------------------- the model

async function fetchWithProgress(url) {
  const cache = "caches" in window ? await caches.open("cue-model") : null;
  const hit = cache && (await cache.match(url));
  if (hit) return new Uint8Array(await hit.arrayBuffer());

  const res = await fetch(url);
  if (!res.ok) throw new Error(`model not found at ${url} (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    if (total) el.status.textContent = `Downloading the place model, ${Math.round((got / total) * 100)}%. Only needed once.`;
  }
  const bytes = new Uint8Array(got);
  let off = 0;
  for (const p of parts) { bytes.set(p, off); off += p.length; }
  if (cache) await cache.put(url, new Response(bytes)).catch(() => {});
  return bytes;
}

// One shared download, however many times this is called.
function loadModel() {
  if (!state.modelPromise) {
    state.modelPromise = (async () => {
      el.status.textContent = "Getting the place model ready…";
      ort.env.wasm.wasmPaths = ORT_DIST;
      const bytes = await fetchWithProgress(MODEL_URL);
      state.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      el.status.textContent = "";
      return state.session;
    })();
    state.modelPromise.catch(() => { state.modelPromise = null; }); // allow a retry
  }
  return state.modelPromise;
}

const frame = document.createElement("canvas");

async function classify(source, w, h, fresh) {
  const size = state.data.image_size;
  frame.width = size;
  frame.height = size;
  const ctx = frame.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  const { dx, dy, dw, dh } = centerCrop(w, h, size);
  ctx.drawImage(source, dx, dy, dw, dh);
  const pixels = ctx.getImageData(0, 0, size, size).data;
  const input = new ort.Tensor("float32",
    toTensorData(pixels, size, state.data.image_mean, state.data.image_std), [1, 3, size, size]);
  const out = await state.session.run({ pixel_values: input });
  const probs = Array.from(out.scene_probs.data);

  // Camera frames are averaged so the place doesn't flicker; a new photo replaces it.
  if (!fresh && state.sceneProbs) {
    state.sceneProbs = state.sceneProbs.map((p, j) => (1 - SMOOTHING) * p + SMOOTHING * probs[j]);
  } else {
    state.sceneProbs = probs;
  }
  showScene();
}

function showScene() {
  const d = describePlace(state.sceneProbs, state.data.scenes, state.data.settings);
  const sure = d.settingProb >= 0.5;
  el.scene.textContent = d.label[0].toUpperCase() + d.label.slice(1);
  el.scene.setAttribute("aria-label", `${sure ? "Looks like" : "Maybe"} ${d.settingText}: ${d.label}`);
  el.scene.hidden = false;
  el.scene.classList.toggle("is-unsure", !sure);
  const also = d.alternative ? ` Could also be ${withArticle(d.alternative)}.` : "";
  el.guessLine.textContent = `${Math.round(d.settingProb * 100)}% sure it's ${d.settingText}.${also}`;
  el.guessLine.hidden = false;
  document.body.dataset.setting = d.setting;
  if (d.scene !== state.shownScene) {
    state.shownScene = d.scene;
    renderBoard();
  }
}

function withArticle(label) {
  return `${/^[aeiou]/i.test(label) ? "an" : "a"} ${label}`;
}

// ---------------------------------------------------------------- camera and photos

function showSource(which) {
  el.video.hidden = which !== "video";
  el.photo.hidden = which !== "photo";
  el.viewportEmpty.hidden = which !== null;
}

function stopCamera() {
  clearInterval(state.timer);
  state.timer = null;
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  el.cameraLabel.textContent = "Use camera";
}

async function startCamera() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 640 } }, audio: false,
    });
  } catch {
    el.status.textContent = "Cue can't use the camera. Allow camera access in your browser settings, or choose a photo instead.";
    return;
  }
  el.video.srcObject = state.stream;
  await el.video.play();
  showSource("video");
  el.cameraLabel.textContent = "Stop camera";
  try { await loadModel(); } catch (e) { return modelFailed(e); }

  let first = true;
  const scan = async () => {
    if (document.hidden || !el.video.videoWidth) return;
    await classify(el.video, el.video.videoWidth, el.video.videoHeight, first);
    first = false;
  };
  await scan();
  state.timer = setInterval(scan, SCAN_EVERY_MS);
}

async function usePhoto(file) {
  stopCamera();
  const url = URL.createObjectURL(file);
  el.photo.src = url;
  await el.photo.decode().catch(() => {});
  showSource("photo");
  try { await loadModel(); } catch (e) { return modelFailed(e); }
  await classify(el.photo, el.photo.naturalWidth, el.photo.naturalHeight, true);
}

function modelFailed(err) {
  console.error(err);
  el.status.textContent = "The place model didn't load, so phrases aren't matched to places yet. Check your connection and reload.";
}

// ---------------------------------------------------------------- start

async function init() {
  const res = await fetch("app_data.json");
  state.data = await res.json();

  const saved = load();
  state.counts = state.data.phrases.map(() => null);
  for (const text of saved.custom) {
    addPhrase(state.data, state.counts, text);
    state.custom.push(text);
  }
  state.data.phrases.forEach((p, i) => { if (saved.counts[p]) state.counts[i] = saved.counts[p]; });

  el.message.classList.add("is-empty");
  renderBoard();

  el.cameraBtn.addEventListener("click", () => (state.stream ? stopCamera() : startCamera()));
  el.photoInput.addEventListener("change", () => {
    const f = el.photoInput.files[0];
    if (f) usePhoto(f);
    el.photoInput.value = "";
  });
  el.input.addEventListener("input", renderBoard);
  el.form.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = el.input.value.trim();
    if (!text) return;
    const picks = suggest(state.data.phrases,
      phraseProbs(currentSceneProbs(), state.data.phrase_given_scene, state.counts), text, 1);
    const exact = picks.length && state.data.phrases[picks[0]].toLowerCase() === text.toLowerCase();
    if (exact) sayPhrase(picks[0]);
    else speak(text);
  });
  el.saveBtn.addEventListener("click", saveTyped);
  el.repeatBtn.addEventListener("click", () => state.lastSaid && speak(state.lastSaid));
  el.resetBtn.addEventListener("click", () => {
    if (!confirm("Forget your saved phrases and what Cue has learned about you?")) return;
    localStorage.removeItem(STORAGE_KEY);
    location.reload();
  });
  window.matchMedia("(min-width: 640px)").addEventListener("change", renderBoard);
  document.addEventListener("visibilitychange", () => { if (document.hidden) speechSynthesis?.cancel(); });

  // Start downloading the model in the background so the first photo is quick.
  loadModel().catch(modelFailed);
}

init();
