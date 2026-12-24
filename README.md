# context-aac

AAC apps make you type or dig through menus to say anything. This one looks at where you are through the camera and puts phrases that make sense up front, so at a restaurant "can I see the menu?" is already there.

The model runs in the browser, so it works offline and photos never leave the device. (still working on that part)

## where it's at

- [x] dataset + train/test split
- [x] baselines
- [ ] more settings (4 → 8)
- [ ] fine-tune CLIP
- [ ] run it in the browser
- [ ] web app + demo

## results so far

674 test photos across 4 settings (restaurant, classroom, home, doctor's office).

| model | setting acc | top-5 hit | keystroke savings |
|---|---|---|---|
| no camera | 39.3% | 7.7% | 77.0% |
| CLIP zero-shot | 79.1% | 19.1% | 83.7% |
| fine-tuned | – | – | – |

The camera more than doubles how often the right phrase shows up before you type anything. Knowing the setting alone tops out around 25% though (about 20 phrases per setting, 5 shown), so beating that needs more than just the scene.

Keystroke savings looks high for everything because there are only 82 phrases right now. The difference between rows matters more than the raw number.

## data

Photos are from [Places365](http://places2.csail.mit.edu/). Phrases are in `data/phrases.csv`, and `data/scene_mapping.json` says which scene types count as which setting.

## running it

Needs a GPU, so I use Colab.

```
pip install -r requirements.txt
pytest -q
python prepare_data.py --root /content/places
python baseline_clip.py
```
