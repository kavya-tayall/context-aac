# Context-Aware AAC (working title)

An AAC tool that looks at the user's surroundings through the camera and suggests whole phrases that fit the setting. The model runs fully in the browser (WebGPU), so it works offline and keeps photos private.

## Goal
Cut the taps needed to say common things by suggesting the right phrase before the user types it.

## Scope (v1)
4 settings: **restaurant, classroom, home, doctor's office**

## Plan
| Week | Milestone |
|---|---|
| 1–2 | Build dataset (images + phrases), hold out test set, CLIP baseline |
| 3–4 | Fine-tune small vision-language model (e.g. SmolVLM) with LoRA, compare to baseline |
| 5 | Export to ONNX, quantize, run in browser with Transformers.js + WebGPU |
| 6 | UI, deploy on Vercel, README results, demo video, small user test |

## Data
- **Images:** Places365 scene categories mapped to the 4 settings (see `data/scene_mapping.json`). Real photos only in the test set.
- **Phrases:** `data/phrases.csv`, written by hand (LLM drafts allowed, always human-edited).

## Metrics
- **Setting accuracy:** does the model recognize the setting?
- **Top-5 phrase hit rate:** is the phrase the user wanted among the top 5 suggestions?
- **Keystroke savings rate (KSR):** % of taps saved vs. typing letter by letter. This is the standard AAC metric.
- **Latency + model size:** time to first suggestion in the browser, MB downloaded.

## Success for v1
- Fine-tuned model beats the CLIP baseline on top-5 hit rate and KSR
- Runs in browser under ~1 s per suggestion on a laptop
- Public demo link + results table in this README

## Results
_(fill in as you go)_

| Model | Setting acc. | Top-5 hit | KSR | Latency | Size |
|---|---|---|---|---|---|
| CLIP baseline | | | | | |
| Fine-tuned VLM | | | | | |

## Run it (Google Colab, GPU runtime)
```bash
# upload this folder to Colab (or clone your GitHub repo), then:
pip install -r requirements.txt
pytest -q                                   # eval logic tests
python prepare_data.py --root /content/places   # ~500 MB download
python baseline_clip.py                     # prints baseline results table
```
Paste the printed table into Results above.

## Files
- `aac_eval.py`: scoring (top-5 hit, keystroke savings, setting accuracy). Every model is judged by this.
- `prepare_data.py`: downloads Places365, keeps the 4 settings, fixed train/test split.
- `baseline_clip.py`: no-camera and CLIP zero-shot baselines.
- `data/phrases.csv`: phrase lists. Edit these!
- `data/scene_mapping.json`: which Places365 scenes count as which setting.
