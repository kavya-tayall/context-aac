// Core logic for Cue, with no browser APIs so it can be tested in Node.
// Mirrors the Python code: aac_eval.py (ranking) and personalize.py (learning).

// ---------------------------------------------------------------- images

// Photo pixels (RGBA, already resized and cropped to size x size) -> model input.
// Same normalization CLIP was trained with (see finetune_clip.py).
export function toTensorData(rgba, size, mean, std) {
  const n = size * size;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      out[c * n + i] = (rgba[i * 4 + c] / 255 - mean[c]) / std[c];
    }
  }
  return out;
}

// Where to draw a w x h image so its short side is `size` and it's centered:
// the same "resize then center crop" as the Python preprocessing.
export function centerCrop(w, h, size) {
  const scale = size / Math.min(w, h);
  const dw = w * scale;
  const dh = h * scale;
  return { dx: (size - dw) / 2, dy: (size - dh) / 2, dw, dh };
}

// ---------------------------------------------------------------- scenes

const SCENE_LABELS = {
  kindergarden_classroom: "kindergarten classroom",
  "general_store/indoor": "general store",
  "subway_station/platform": "subway platform",
  "bus_station/indoor": "bus station",
  "library/indoor": "library",
  "gymnasium/indoor": "gym",
  "swimming_pool/indoor": "pool",
  "basketball_court/indoor": "basketball court",
  bus_interior: "bus",
  train_interior: "train",
  fastfood_restaurant: "fast food place",
  restaurant_patio: "restaurant patio",
  hospital_room: "hospital room",
  television_room: "TV room",
};

export function sceneLabel(scene) {
  return SCENE_LABELS[scene] ?? scene.split("/")[0].replaceAll("_", " ");
}

function article(word) {
  return /^[aeiou]/i.test(word) ? "an" : "a";
}

// "Looks like a coffee shop" when confident, "Maybe a coffee shop?" when not.
export function describeScene(sceneProbs, scenes) {
  let best = 0;
  for (let j = 1; j < sceneProbs.length; j++) if (sceneProbs[j] > sceneProbs[best]) best = j;
  const label = sceneLabel(scenes[best]);
  const p = sceneProbs[best];
  const text = p >= 0.5 ? `Looks like ${article(label)} ${label}` : `Maybe ${article(label)} ${label}?`;
  return { scene: scenes[best], label, probability: p, text };
}

// ---------------------------------------------------------------- phrases

// P(phrase | photo) = sum_s P(s | photo) * P_user(phrase | s)
// P_user(phrase | s) = (count[phrase][s] + strength * base[phrase][s]) / (total[s] + strength)
// With no history this is exactly the model from the README.
export function phraseProbs(sceneProbs, base, counts, strength = 10) {
  const nPhr = base.length;
  const nSc = sceneProbs.length;
  const totals = new Float64Array(nSc);
  for (let i = 0; i < nPhr; i++) {
    const row = counts[i];
    if (row) for (let j = 0; j < nSc; j++) totals[j] += row[j];
  }
  const out = new Float64Array(nPhr);
  for (let i = 0; i < nPhr; i++) {
    const row = counts[i];
    let p = 0;
    for (let j = 0; j < nSc; j++) {
      const c = row ? row[j] : 0;
      p += sceneProbs[j] * (c + strength * base[i][j]) / (totals[j] + strength);
    }
    out[i] = p;
  }
  return out;
}

// One tap: add P(scene | photo) to this phrase's counts.
export function recordTap(counts, phraseIdx, sceneProbs) {
  if (!counts[phraseIdx]) counts[phraseIdx] = new Array(sceneProbs.length).fill(0);
  const row = counts[phraseIdx];
  for (let j = 0; j < sceneProbs.length; j++) row[j] += sceneProbs[j];
}

// Top-k phrases that start with what's been typed, best first (same rule as aac_eval.py).
export function suggest(phrases, scores, typed, k) {
  const prefix = typed.trimStart().toLowerCase();
  const idx = [];
  for (let i = 0; i < phrases.length; i++) {
    if (phrases[i].toLowerCase().startsWith(prefix)) idx.push(i);
  }
  idx.sort((a, b) => scores[b] - scores[a] || phrases[a].localeCompare(phrases[b]));
  return idx.slice(0, k);
}

// A user's own phrase: no prior anywhere (tiny value so it can still be typed),
// learned entirely from their taps.
export function addPhrase(data, counts, text) {
  const clean = text.trim();
  if (!clean) return -1;
  const existing = data.phrases.findIndex((p) => p.toLowerCase() === clean.toLowerCase());
  if (existing >= 0) return existing;
  data.phrases.push(clean);
  data.phrase_given_scene.push(new Array(data.scenes.length).fill(1e-6));
  counts.push(null);
  return data.phrases.length - 1;
}

// ---------------------------------------------------------------- tile colors

// AAC boards color-code words by type (the Fitzgerald Key). Cue does the same
// for whole phrases, using simple rules on the text.
export function phraseKind(text) {
  const t = text.trim().toLowerCase();
  if (/^(thank|good (morning|night|game)|hi\b|hello|bye|i love|look at|that was fun)/.test(t)) return "social";
  if (/^(can i|can you|can we|can my|could|may i|please|push me|i want|i would like|i need|wait for)/.test(t)) return "ask";
  if (t.endsWith("?")) return "question";
  return "me";
}

export const KIND_LABELS = {
  ask: "Asking for something",
  question: "Questions",
  me: "About me",
  social: "Social",
};

// ---------------------------------------------------------------- place summary

const SETTING_PHRASES = {
  restaurant: "somewhere to eat",
  classroom: "a school or library",
  home: "a home",
  doctor: "a clinic or hospital",
  store: "a store",
  park: "somewhere outdoors",
  transit: "a bus, train or airport",
  gym: "a gym or pool",
};

// Same idea as the phrase ranking: add up probabilities, don't trust one guess.
// First pick the most likely setting (sum of its scenes), then the best scene
// inside it. So a colorful restaurant that looks a bit like a kindergarten
// still reads as a restaurant, matching the phrases shown.
export function describePlace(sceneProbs, scenes, settings) {
  let best = null;
  for (const [setting, members] of Object.entries(settings)) {
    let p = 0;
    let top = -1;
    for (const s of members) {
      const j = scenes.indexOf(s);
      p += sceneProbs[j];
      if (top < 0 || sceneProbs[j] > sceneProbs[top]) top = j;
    }
    if (!best || p > best.settingProb) best = { setting, settingProb: p, sceneIdx: top };
  }
  // Strongest guess from a different setting, if it's worth mentioning.
  let alt = -1;
  for (let j = 0; j < scenes.length; j++) {
    if (settings[best.setting].includes(scenes[j])) continue;
    if (alt < 0 || sceneProbs[j] > sceneProbs[alt]) alt = j;
  }
  return {
    setting: best.setting,
    settingProb: best.settingProb,
    settingText: SETTING_PHRASES[best.setting] ?? best.setting,
    scene: scenes[best.sceneIdx],
    label: sceneLabel(scenes[best.sceneIdx]),
    alternative: alt >= 0 && sceneProbs[alt] >= 0.1 ? sceneLabel(scenes[alt]) : null,
  };
}
