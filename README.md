<h1 align="center">GIFGen-Bench</h1>
<p align="center">
  <strong>Can Image Models Animate on Cue?</strong><br>
  205 tasks · 7 pools · 19 dimensions
</p>
<p align="center">
  <a href="https://arxiv.org/pdf/2612.44940" title="arXiv:2612.44940"><img align="middle" src="https://img.shields.io/badge/arXiv-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv:2612.44940" height="27"></a>&nbsp;
  <a href="https://huggingface.co/datasets/Met4physics/GIFGen-Bench"><img align="middle" src="https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-md.svg" alt="GIFGen-Bench on Hugging Face" height="27"></a>
</p>
<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#submissions">Submissions</a> ·
  <a href="#evaluation">Evaluation</a>
</p>

![A smiling raspberry jelly wobbles on a plate. The six panels light up in sync with the looping GIF, one every 200 ms.](assets/general_030/preview.gif)

**GIFGen-Bench** evaluates motion, storyboarding, visual fidelity and long sequences in generated GIFs. Prompts specify 6 to 24 frames, display timing and playback. Use the evaluator to score GIFs from any generator.

| Set | Tasks | Flag |
| :--- | ---: | :--- |
| Bundled | **200** | `--subset bundled` |
| Text only | **145** | `--subset text` |
| Full | **205** | Default (no `--subset`) |

The full set covers 145 text prompts, 30 still images and 30 GIF edits. Five still images require external files.

## Quick start

Run these commands from the repository root on Linux with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the [benchmark](https://huggingface.co/datasets/Met4physics/GIFGen-Bench) into `data/`.

```bash
python -m pip install huggingface_hub
hf download Met4physics/GIFGen-Bench --repo-type dataset --local-dir data
```

For all 205 tasks, download the [five Pexels photos](https://huggingface.co/datasets/Met4physics/GIFGen-Bench#external-photographs) separately.

## Submissions

Each row in `data/cases.jsonl` provides a prompt and, where applicable, an `input_path`. For GIF edits, supply the reference GIF. If the model accepts only still images, use the frame sheet at `source_sheet_path`.

Save each result under its exact case ID.

```text
submissions/
└── general_030/
    ├── animation.gif
    ├── sprite_sheet.png
    └── crop.json
```

For a native GIF, supply just `animation.gif`. Cropping metrics S3 and H4 do not apply. For a sprite sheet, include all three files. The [example crop record](assets/general_030/crop.json) shows the grid size, crop boxes, timing and file digests.

## Evaluation

### Prepare requests offline

Prepare a request for the six-frame example shown above.

```bash
python -m benchmarks prepare --data data --submissions assets \
  --case general_030 --output reports/example --export-images
```

To prepare the 200 bundled tasks, run the command below. You can also repeat `--case ID` to select individual tasks. Keep the same selection and output directory across evaluation stages.

```bash
python -m benchmarks prepare --data data --submissions submissions \
  --subset bundled --output reports/bundled
```

The evaluator checks reference hashes and writes `applicability.json`. Each applicable task gets a prompt, JSON schema and attachment manifest under `judges/<case_id>/`.

### Score with Astra

`judge` sends prompts and images to Astra through the authenticated Codex CLI. The [default judge](benchmarks/slots.py) uses `gpt-6.2-astra` with `xhigh` reasoning effort. Usage charges may apply.

M5 uses the FP32 `bimvfi.onnx` export linked in [BiM-VFI issue 6](https://github.com/KAIST-VICLab/BiM-VFI/issues/6). Save the file as `models/bimvfi.onnx`.

```bash
python -m benchmarks judge --data data --submissions submissions \
  --subset bundled --output reports/bundled --bim-model models/bimvfi.onnx
```

### Score with another judge

Use the files prepared with `--export-images`. Send each prompt and its ordered images to your chosen judge, then save the response conforming to `schema.json` as `judges/<case_id>/answer.json` under the report directory. To score the single-task example offline, run the following command.

```bash
python -m benchmarks reduce --data data --submissions assets \
  --case general_030 --output reports/example --bim-model models/bimvfi.onnx
```

Both `judge` and `reduce` write `scores.json` to the report directory. Overall averages the available primary metric means. R3 and H2–H5 describe subsets and do not count again toward Overall.
