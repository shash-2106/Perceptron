# Core Generator

The Core Generator is a standalone campaign component that samples images from a configured dataset split and calls the existing `ProceduralScenarioGenerator`. It does not invoke model inference or depend on the LangGraph agent or dashboard.

## Architecture

- `CampaignConfig` validates campaign options, domains, objectives, seed, severity, and transformation names.
- `CoreGenerator` indexes readable source images, deterministically samples unused source-image/transformation pairs, and calls the existing procedural engine.
- `IterationResult`, `GeneratedSample`, and `GenerationFailure` provide typed results that can be converted to JSON for later graph use.
- Campaign configuration and history are persisted as atomically replaced JSON files.

## Configuration

`CampaignConfig` accepts:

| Field | Default | Description |
|---|---|---|
| `campaign_id` | Generated unique ID | Safe campaign-specific directory name |
| `domain` | `driving` | `driving` or `pcb` |
| `objective` | `improve_robustness` | `improve_robustness` or `discover_failures` |
| `max_iterations` | `10` | Positive iteration limit |
| `dataset_config` | `configs/domain2_idd.yaml` | Dataset YAML |
| `dataset_split` | `train` | Key in the dataset YAML |
| `transformations` | Driving: `fog`, `rain`, `low_light`; PCB: `lighting_variations`, `reflections`, `blur` | Domain-supported transformation names |
| `images_per_iteration` | `1` | Requested source images per transformation |
| `seed` | `42` | Integer seed in the NumPy-supported range |
| `output_dir` | `artifacts/campaigns` | Parent directory for campaign artifacts |
| `severity` | `0.5` | Engine-supported intensity, from `0.1` to `1.0` |

Relative dataset image paths are resolved from the dataset root in the YAML. For this repository, relative dataset roots follow its existing project-root convention.

## Supported transformations

Names below correspond to the existing `ProceduralScenarioGenerator` API, not the separate OpenCV fallback functions:

- Driving: `fog`, `rain`, `glare`, `low_light`, `occlusion`
- PCB: `lighting_variations`, `reflections`, `blur`, `occlusion`

Readable image files are sampled from the configured split. Corrupt image files are excluded and reported. If fewer unused valid source images are available than requested, the available images are processed and the shortfall is recorded as a failure. A source-image/transformation pair is attempted at most once per campaign, including failed attempts.

## Output structure

```text
artifacts/campaigns/<campaign_id>/
  generated/
    iteration_001/
      fog/
        driving/
          fog_sev0.5/
            <source>_fog_sev0.5.png
  metadata/
    campaign_config.json
    generation_history.json
```

The procedural engine adds its domain and severity folders below each iteration/transformation folder. No generated image is placed under the source dataset directory.

## Metadata

Successful samples contain campaign ID, iteration, domain, objective, absolute source and generated image paths, transformation, engine transformation parameters, per-sample seed, campaign seed, status, and timestamp. Failed attempts appear in the iteration's `errors` list and history `attempts`; they are not represented as successful samples.

Each history iteration includes selected sources, requested transformations, successful output metadata, errors, success/failure counts, seed, execution timestamps, and duration. Existing history is loaded and extended; malformed history or a reused campaign ID with a different configuration raises an error rather than overwriting campaign data. JSON files are written using a temporary file and atomic replacement.

## Reproducibility

With the same campaign configuration, seed, iteration, dataset inventory, and campaign history, image selection and the seeds passed to the procedural engine are reproducible. Stochastic engine transforms use those derived per-sample seeds. Pixel-identical image files across different OpenCV/library versions are not guaranteed.

## CLI

Run a small driving smoke test from the repository root:

```powershell
python -m scripts.run_core_generator --config configs/domain2_idd.yaml --dataset-split train --domain driving --objective improve_robustness --max-iterations 1 --images-per-iteration 1 --transforms fog rain --seed 42 --output-dir artifacts/campaigns
```

The CLI also accepts `--campaign-id`, `--severity`, and `--dataset-config` (an alias for `--config`). It prints the campaign ID, iteration, transformation, generated-image and failure counts, and campaign artifact path. Existing iterations in the same campaign are skipped when the CLI is resumed.

## Testing

Run unit and integration tests from the repository root:

```powershell
python -m pytest -q
```

Pytest is configured to collect the repository's `tests/` suite rather than similarly named standalone scripts that require external credentials or launch training. Tests create temporary image datasets; they do not require or modify IDD-AW images.

## Known limitations

- The transformations are image-space approximations and do not guarantee physical weather realism.
- The engine preserves image dimensions, but generated images are not evaluated by a perception model in this phase.
- The generator uses JSON files rather than a database; atomic replacement prevents partial files but does not coordinate concurrent writers to the same campaign.
- A campaign's configuration is immutable once its campaign directory has been created. Use a new campaign ID to change settings.
