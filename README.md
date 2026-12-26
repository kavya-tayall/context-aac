# context-aac

AAC apps make you type or dig through menus to say anything. This one looks at where you are through the camera and puts phrases that make sense up front, so at a coffee shop "can I get a coffee?" is already there. It also learns what *you* usually say, and it runs in the browser so photos never leave the device.

## where it's at

- [x] dataset: 43 scenes in 8 settings, 156 phrases weighted by how likely they are in each scene
- [x] evaluation that simulates an AAC user typing
- [x] baselines
- [x] fine-tuned CLIP
- [x] personalization
- [x] export for the browser (int8, 89 MB)
- [ ] web app + demo

## results

Test set: 1,300 photos from Places365 that the model never trains on.

**Metrics**
- **setting acc**: got the general setting right (restaurant, transit, ...)
- **top-5 hit**: the phrase you want is in the first 5 suggestions *before typing anything*
- **keystroke savings (KSR)**: % of taps saved vs typing every letter. The standard AAC metric.

### camera model

| model | setting acc | top-5 hit | KSR |
|---|---|---|---|
| no camera (most common phrases) | 18.9% | 13.3% | 76.6% |
| CLIP zero-shot | 86.0% | 27.8% | 84.8% |
| **fine-tuned CLIP (mine)** | **91.0%** | **29.9%** | **85.7%** |
| oracle (told the true scene) | 100% | 34.2% | 86.8% |

The oracle is the ceiling for any model that only knows the place: there are ~20 sensible phrases per place and only 5 slots. Fine-tuning closed about half the gap to it on KSR.

Exact-scene accuracy (43 scenes) went from 65.7% zero-shot to **76.3%** after fine-tuning. A 4× bigger CLIP (ViT-L/14) gets 65.4% zero-shot, no better than the small one, so the training data mattered more than model size.

### personalization

The app counts what each user says in each place and slowly trusts that over the defaults. Tested on 50 simulated users with their own habits, 200 taps each:

| top-5 hit | taps 1–20 | 21–50 | 51–100 | 101–200 |
|---|---|---|---|---|
| no personalization | 26.7% | 27.7% | 30.2% | 30.0% |
| **personalized** | 32.1% | 42.3% | 48.3% | **51.6%** |
| oracle (true scene) | 30.7% | 33.7% | 33.6% | 33.7% |

After ~20 taps it beats the oracle, since knowing the person matters more than knowing the place. KSR reaches **88.4%** (oracle: 86.8%).

### phrases it never saw

20% of phrases were hidden during training. A second version of the model ranks phrases from their text, so it can handle new ones:

| | top-5 hit on hidden phrases |
|---|---|
| CLIP zero-shot | 33.6% |
| **fine-tuned** | **54.5%** |

### running in the browser

| version | size | speed (1 CPU thread) | scene acc | KSR |
|---|---|---|---|---|
| fp32 | 352 MB | 103 ms | 76.3% | 85.7% |
| fp16 | 176 MB | 114 ms | 76.3% | 85.7% |
| **int8 (used in the app)** | **89 MB** | **75 ms** | 75.8% | 85.6% |

### things that didn't work

- **training longer on the small dataset**: validation accuracy peaked at epoch 5 and then dropped (overfitting). Adding 43k more training photos fixed it.
- **blending the two models**: validation picked 100% scene model, so blending added nothing.
- **a bigger CLIP**: no better zero-shot, so distilling it into the small model wasn't worth it.

### limitations

- Photos are from Places365, not from real AAC users' phones.
- Phrase weights and simulated users are hand-designed, not measured from real usage.

## how it works

1. **camera → scene**: fine-tuned CLIP (ViT-B/32) gives the probability of each of 43 scenes.
2. **scene → phrases**: P(phrase | photo) = Σ P(scene | photo) × P(phrase | scene)
3. **personalization**: each tap adds to that user's counts for the likely scenes, which gradually replace the defaults.

## data

Photos are from [Places365](http://places2.csail.mit.edu/). Phrases and weights are in `data/phrases.csv`, and `data/scene_mapping.json` says which scenes belong to which setting.

## running it

Needs a GPU, so I use Colab.

```
pip install -r requirements.txt
pytest -q
python prepare_data.py --root /content/places
python add_train_data.py --root /content/places --per-scene 1000
python baseline_clip.py
python finetune_clip.py --epochs 8 --layers 8
python personalize.py
python export_onnx.py
```
