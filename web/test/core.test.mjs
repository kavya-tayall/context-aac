import { test } from "node:test";
import assert from "node:assert/strict";
import {
  addPhrase, centerCrop, describeScene, phraseProbs, recordTap, sceneLabel, suggest, toTensorData,
} from "../core.js";

test("normalizes pixels channel-first like CLIP", () => {
  // 2x2 image: red, green, blue, white
  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
  const t = toTensorData(rgba, 2, [0, 0, 0], [1, 1, 1]);
  assert.deepEqual(Array.from(t), [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1]); // R plane, G plane, B plane
  const n = toTensorData(new Uint8ClampedArray([255, 255, 255, 255]), 1, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
  assert.deepEqual(Array.from(n), [1, 1, 1]);
});

test("center crop fills the square", () => {
  const c = centerCrop(400, 200, 224);
  for (const [k, v] of Object.entries({ dx: -112, dy: 0, dw: 448, dh: 224 })) {
    assert.ok(Math.abs(c[k] - v) < 1e-9, k);
  }
});

test("scene labels and descriptions read naturally", () => {
  assert.equal(sceneLabel("library/indoor"), "library");
  assert.equal(sceneLabel("coffee_shop"), "coffee shop");
  assert.equal(describeScene([0.1, 0.9], ["bus_interior", "airport_terminal"]).text,
    "Looks like an airport terminal");
  assert.equal(describeScene([0.4, 0.35, 0.25], ["park", "beach", "playground"]).text,
    "Maybe a park?");
});

test("with no history, phrase probs = sum_s P(s) * base", () => {
  const base = [[0.75, 0.0], [0.25, 1.0]];
  const p = phraseProbs([0.5, 0.5], base, [null, null]);
  assert.ok(Math.abs(p[0] - 0.375) < 1e-12 && Math.abs(p[1] - 0.625) < 1e-12);
});

test("taps teach it a user's favorite", () => {
  const base = [[0.75, 0.0], [0.25, 1.0]];
  const counts = [null, null];
  const here = [1, 0];
  for (let i = 0; i < 30; i++) recordTap(counts, 1, here);
  const p = phraseProbs(here, base, counts);
  assert.ok(p[1] > p[0]);
});

test("suggest filters by what was typed and sorts by score", () => {
  const phrases = ["Can I see the menu?", "Can we go?", "I am cold."];
  assert.deepEqual(suggest(phrases, [0.1, 0.5, 0.9], "can", 5), [1, 0]);
  assert.deepEqual(suggest(phrases, [0.1, 0.5, 0.9], "", 2), [2, 1]);
});

test("custom phrases are added once and learned from taps", () => {
  const data = { phrases: ["Hi."], scenes: ["a", "b"], phrase_given_scene: [[1, 1]] };
  const counts = [null];
  const i = addPhrase(data, counts, "  Can I get oat milk? ");
  assert.equal(i, 1);
  assert.equal(addPhrase(data, counts, "can i get oat milk?"), 1);
  for (let t = 0; t < 10; t++) recordTap(counts, i, [1, 0]);
  const p = phraseProbs([1, 0], data.phrase_given_scene, counts);
  assert.ok(p[1] > 0.3);
});

import { phraseKind } from "../core.js";

test("phrases get AAC color groups", () => {
  assert.equal(phraseKind("Can I get a coffee?"), "ask");
  assert.equal(phraseKind("Where is the bathroom?"), "question");
  assert.equal(phraseKind("I am cold."), "me");
  assert.equal(phraseKind("Thank you."), "social");
  assert.equal(phraseKind("I need a break."), "ask");
});

import { describePlace } from "../core.js";

test("place summary trusts the setting total over one shaky scene guess", () => {
  const scenes = ["kindergarden_classroom", "classroom", "fastfood_restaurant", "restaurant", "cafeteria"];
  const settings = { classroom: ["kindergarden_classroom", "classroom"], restaurant: ["fastfood_restaurant", "restaurant", "cafeteria"] };
  const d = describePlace([0.18, 0.05, 0.17, 0.16, 0.14], scenes, settings);  // like the Mexican restaurant photo
  assert.equal(d.setting, "restaurant");
  assert.equal(d.label, "fast food place");
  assert.ok(Math.abs(d.settingProb - 0.47) < 1e-9);
  assert.equal(d.alternative, "kindergarten classroom");
});
