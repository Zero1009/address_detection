# Thai Address Detection (NER)

Detects Thai addresses in free text (single label `ADDR`, BIO token
classification) so they can be censored/redacted before storage or display.
Primary use case: scrubbing addresses out of text chunks headed into a
vector DB, but it works on any Thai text.

Model: `airesearch/wangchanberta-base-att-spm-uncased` fine-tuned with a
token classification head (`O`, `B-ADDR`, `I-ADDR`).

## Project layout

```
config/config.yaml          Paths, hyperparameters, label list, seeds
src/thai_addr/               Library code (see module docstrings)
scripts/                      Data download / dataset build / hand-labeling CLIs
tests/                        Offline unit tests (no network, no GPU, no model download)
data/                         (gitignored) geo data, synthetic data, real data
out/                          (gitignored) trained model + eval reports
```

Everything under `src/thai_addr/` that deals with data (generator, negatives,
geo_data, dataset, tokenize_align, censor) imports **no** heavy ML
dependency at module level -- torch/transformers are imported lazily inside
functions in `model.py`, `train.py`, `evaluate.py`, and `infer.py`. This
means the data-generation pipeline and unit tests run without torch or
transformers installed.

## Setup

Use a dedicated virtualenv (do **not** install into a shared/global conda base
— torch pins `numpy<2` and that will clash with other global packages).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# 1. CUDA-enabled torch for your GPU FIRST (e.g. RTX 3070 Ti / CUDA 12.x):
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2. Everything else (versions are pinned for a reason — see gotchas):
pip install -r requirements.txt
```

Verify the GPU is visible:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Windows gotchas (verified on Win11 + Python 3.12)

These are baked into `requirements.txt`; listed here so nobody "fixes" them:

- **`sentencepiece==0.2.0`** — version `0.2.1` **segfaults** (access violation)
  in `SentencePieceProcessor.Load()` on Windows/py3.12. Do not bump without
  testing tokenizer load. (`0.1.99` has no py3.12 wheel.)
- **`protobuf`** is required so transformers can convert the WangchanBERTa
  slow SentencePiece tokenizer → fast `CamembertTokenizerFast`. The fast
  tokenizer is what provides `return_offsets_mapping`, which the whole BIO
  span-alignment depends on.
- **`accelerate>=0.26`** — required by the HF `Trainer`.
- Training uses a plain `torch.utils.data.Dataset` (not `datasets.Dataset`)
  on purpose: `pyarrow` segfaults alongside torch on this stack.
- Set **`$env:PYTHONUTF8="1"`** for any command that prints Thai, and
  **`$env:PYTHONPATH="src"`** when running `python -m thai_addr.*` from the
  repo root.

## Full pipeline (operator-run, requires network + GPU for training)

```powershell
$env:PYTHONUTF8="1"; $env:PYTHONPATH="src"

# 1. Download Thai administrative geography data (+ stub ThaiNER dir)
python scripts/download_data.py

# 2. Generate the synthetic dataset (positives + hard/plain negatives)
python scripts/build_dataset.py

# 3. (Optional) Hand-label real chunks placed in data/real/raw/*.txt
python scripts/label_realdata.py

# 4. Train (fp16, GPU recommended) — ~7.5 min on RTX 3070 Ti, ~3.5 GB VRAM
python -m thai_addr.train

# 5. Evaluate
python -m thai_addr.evaluate --split synthetic_test
python -m thai_addr.evaluate --split real_gold

# 6. Run tests
pytest -q
```

## Results (reference run)

Fine-tuned 4 epochs on 25,600 synthetic examples (16k positive / 9.5k
negative), val 3,200, test 3,200. ~7.5 min on an RTX 3070 Ti (fp16, batch 16,
peak ~3.5 GB VRAM).

| Split / probe | Metric | Score |
| --- | --- | --- |
| Validation (token-level BIO, seqeval) | F1 | **0.995** |
| Synthetic test (exact char-span match) | P / R / F1 | **0.991** |
| Synthetic test (chunk-level) | over-censor / under-censor | **0 / 0** |
| Hand-written out-of-template probe (15 cases) | chunk accuracy | **14/15** |

The out-of-template probe confirms real generalization (not template
memorization): full/partial addresses, condo/building forms, mixed
Thai–English addresses, and addresses embedded mid-paragraph are all detected
and censored correctly; travel-to-province mentions, phone numbers, dates,
prices, and landmark references are correctly ignored. Address scores cluster
at 0.99–1.0 and non-addresses at 0.00–0.15, so the decision is robust to
threshold choice. For censoring (a missed address is worse than an
over-censor) a threshold around **0.3–0.4** is recommended; tune it on a real
gold set. **Still to do: evaluate + tune threshold on real vectorDB chunks
(`--split real_gold`).**

All of the above can also be invoked through the unified CLI:

```powershell
python -m thai_addr.cli download-data
python -m thai_addr.cli build-dataset
python -m thai_addr.cli train
python -m thai_addr.cli evaluate --split synthetic_test
python -m thai_addr.cli censor --text "จัดส่งไปที่ 99/1 ถนนสุขุมวิท กรุงเทพฯ 10110 ครับ"
```

## Real data

Place raw text chunks (one file per chunk, or use `--per-line`) as UTF-8
`.txt` files in `data/real/raw/`. Run `scripts/label_realdata.py` to
interactively mark ADDR character spans; labeled output is written to
`data/real/gold/<name>.jsonl` in the same `{"text", "spans"}` schema used by
the synthetic data. `thai_addr.evaluate --split real_gold` reads every
`*.jsonl` file under `data/real/gold/`.

## Library usage

```python
from thai_addr.infer import AddressDetector

detector = AddressDetector.from_pretrained("out/model")

result = detector.predict("ติดต่อได้ที่ 99/1 หมู่ 5 ตำบลบางแก้ว อำเภอบางพลี จังหวัดสมุทรปราการ 10540")
# {"has_address": True, "score": 0.98, "spans": [{"start": 12, "end": 78, "text": "..."}]}

censored = detector.censor("ที่อยู่คือ 123 ถนนสุขุมวิท กรุงเทพ 10110 ครับ")
# "ที่อยู่คือ [ADDRESS] ครับ"

results = detector.predict_batch(["text 1", "text 2"])
```

`AddressDetector.predict` automatically slides a window over long text
(configurable `max_len` / `infer.window_stride` in `config/config.yaml`) and
merges overlapping address spans found across windows.

## Testing

```powershell
pytest -q
```

Tests are fully offline: no network calls, no GPU, no transformer model
download. A tiny in-memory `GeoData` fixture (see `tests/conftest.py`)
stands in for real downloaded geography data, and tokenizer-dependent logic
is tested through the pure `_align_offsets` / `labels_to_spans` functions
using hand-crafted offset tuples instead of a real tokenizer.

## Notes for the operator

- `scripts/download_data.py` fetches real geography JSON over the network
  (provinces/districts/subdistricts with postal codes) from the
  `thailand-geography-data/thailand-geography-json` GitHub repo. ThaiNER is
  not auto-downloaded (large/gated); drop a `data/thainer/negatives.jsonl`
  file (`{"text": "..."}` per line) if you want extra plain negatives --
  the pipeline works fine without it.
- Training requires a real GPU-enabled torch install; `config/config.yaml`
  assumes fp16 on CUDA (falls back to fp32 automatically if CUDA isn't
  available).
- `data/` and `out/` are gitignored; nothing large is committed.
