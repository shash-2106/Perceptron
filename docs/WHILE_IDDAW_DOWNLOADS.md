# Work to do while IDD-AW downloads

## 1. Apply this patch

Copy the patch folders (`src`, `scripts`, `tests`) into the repository root and allow the files to merge/replace when prompted. It corrects the dataset split path, makes OpenCV rain/snow transforms reproducible from the scenario seed, and stores inherited labels as review-required candidate annotations.

## 2. Run tests without IDD-AW

From the repository root, with `.venv` active:

```powershell
python -m pytest tests/test_generation.py tests/test_generation_paths.py -q
```

Then run the dataset-free smoke test:

```powershell
python -m scripts.smoke_test_generation --transformation fog
python -m scripts.smoke_test_generation --transformation rain
python -m scripts.smoke_test_generation --transformation low_light
```

These smoke-test fixtures are artificial images created only to validate the software path. They are NOT IDD-AW samples and must never be used for YOLO evaluation or training.

## 3. Check dataset/checkpoint after conversion

```powershell
python -m scripts.check_dataset
```

The processed dataset should follow `configs/domain2_idd.yaml`: `data/processed/idd_aw/images/train`, `images/val`, `labels/train`, and `labels/val`.

## 4. Convert IDD-AW after downloading

First inspect the extracted archive layout. The converter expects `train` and `val` directories under the raw root, with `*_rgb.png` images and their paired `gtSeg/<sequence>/<frame>_mask.json` files. Do not assume the archive layout; inspect it before choosing `--raw_dir`.

Then run (only after confirming the extracted structure):

```powershell
python -m src.perception.convert_idd_aw --raw_dir data/raw/IDDAW --output_dir data/processed/idd_aw --copy
```

`--copy` avoids Windows symlink permission issues. It uses more disk space; without it, the converter attempts symlinks and falls back to copying if Windows denies them.

## 5. Important scientific safeguards

- OpenCV transforms preserve image dimensions, but labels inherited from the source are only candidate labels and require visual review.
- Cosmos text-to-image outputs are unannotated. Do not add them to supervised YOLO training until independently annotated and verified.
- Keep the original validation split unchanged. Stress-testing transformed validation images is a separate experiment; do not train on them.
- Do not use the PCB checkpoint for driving inference.
- The LangGraph campaign still needs the configured decision LLM and the teammate-owned verification adapter. This patch does not pretend those external services are connected.

## 6. Optional visual Reasoner adapter

The patch includes `src/reasoning/cosmos_reasoner.py`, an optional adapter for a deployed OpenAI-compatible multimodal chat-completions endpoint. It deliberately does not hard-code a hosted NVIDIA URL because the correct endpoint/model ID depends on the selected deployment. Add `COSMOS_REASONER_ENDPOINT`, `COSMOS_REASONER_MODEL`, and `COSMOS_REASONER_API_KEY` to your existing `.env` only after you have the exact values from NVIDIA. Do not replace your current `.env` or commit it. The adapter returns advisory scene analysis and explicitly marks it as **not ground truth**. It is not wired into the campaign verifier; the teammate-owned verification contract remains authoritative.

Local adapter contract test (does not call NVIDIA):

```powershell
python -m pytest tests/test_reasoner_adapter.py -q
```
