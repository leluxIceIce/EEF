# Quick Start Guide: AutoML Spectral Image Generation

## Simple 3-Step Usage

### Step 1: Run the script
```bash
.venv/bin/python spectral_to_images.py
```

### Step 2: Answer the prompts
```
🌊 AutoML-Guided Spectral-to-Image Generator
================================================================

📁 STEP 1: Select input data
Enter path to spectral CSV file: /path/to/your/data.csv
✅ Loaded: data.csv (0.0 MB)

⚙️  STEP 2: Configuration
Default output directory: /path/to/output
Default grid size: 32×32
Default AutoML iterations: 100
Default random seed: 42
AutoML search: Enabled

Customize settings? (y/n, default=n): n

📋 SUMMARY
Input:          /path/to/data.csv
Output:         /path/to/output
Grid size:      32×32
AutoML search:  ✅ Enabled (100 iterations)

Proceed? (y/n): y
```

### Step 3: Wait for generation
```
🚀 Starting image generation...
  Processing sample 0/603
  Processing sample 50/603
  ... (progress updates) ...

✅ SUCCESS! Image generation complete!
📁 Images:   /path/to/output/spectral_images
📊 Metadata: /path/to/output/spectral_images_metadata.csv
```

## What Happens

1. **AutoML Search** (~30 sec)
   - Tests 100+ feature combinations
   - Finds optimal ecological feature pipelines
   - Assigns each to a unique gradient visualization

2. **Image Generation** (~40 sec)
   - Creates 5 variants per sample
   - For 603 samples = 3,015 total images
   - Saves PNG files + metadata CSV

3. **Output Files**
   - `spectral_images/` — 32×32 RGB PNG images
   - `spectral_images_metadata.csv` — Image lookup table
   - `visualization_*.png` — Sample grids for inspection
   - `automl_results.csv` — Top-10 best pipelines found

## Customize (Optional)

If you want to customize settings, answer `y` to the customization prompt:

```
Customize settings? (y/n, default=n): y

Output directory (default: ...): /custom/output/path
Image grid size (default: 32): 64
AutoML max iterations (default: 100): 50
Skip AutoML search? (y/n, default=n): n
```

## Example: Real Usage

```bash
$ .venv/bin/python spectral_to_images.py

🌊 AutoML-Guided Spectral-to-Image Generator
═══════════════════════════════════════════════

📁 STEP 1: Select input data
─────────────────────────────
Enter path to spectral CSV file: /Users/lelux/Desktop/NorthSea_data.csv
✅ Loaded: NorthSea_data.csv (0.0 MB)

⚙️  STEP 2: Configuration
──────────────────────────
Default output directory: /Users/lelux/Desktop
Default grid size: 32×32
Default AutoML iterations: 100
Default random seed: 42
AutoML search: Enabled

Customize settings? (y/n, default=n): n

📋 SUMMARY
──────────
Input:          /Users/lelux/Desktop/NorthSea_data.csv
Output:         /Users/lelux/Desktop
Grid size:      32×32
AutoML search:  ✅ Enabled (100 iterations)

Proceed? (y/n): y

🚀 Starting image generation...
═══════════════════════════════════════════════
2026-05-31 05:12:47 - INFO - Loaded 603 samples
2026-05-31 05:12:47 - INFO - Starting AutoML search...
2026-05-31 05:12:47 - INFO - Iter 1: New best score = 0.0002 | 3 features
2026-05-31 05:12:47 - INFO - Iter 13: New best score = 0.0002 | 4 features
2026-05-31 05:12:47 - INFO - Iter 25: New best score = 0.0001 | 5 features
2026-05-31 05:12:47 - INFO - Iter 37: New best score = 0.0000 | 7 features
2026-05-31 05:12:47 - INFO - Early stopping: no improvement
2026-05-31 05:12:47 - INFO - Generating 3015 images...
2026-05-31 05:12:47 - INFO -   Processing sample 0/603
2026-05-31 05:12:51 - INFO -   Processing sample 50/603
... (progress) ...
2026-05-31 05:13:34 - INFO -   Processing sample 600/603
2026-05-31 05:13:54 - INFO - Generated 3015 images
2026-05-31 05:13:54 - INFO - Creating visualizations...

═══════════════════════════════════════════════
✅ SUCCESS! Image generation complete!
═══════════════════════════════════════════════
📁 Images:   /Users/lelux/Desktop/spectral_images
📊 Metadata: /Users/lelux/Desktop/spectral_images_metadata.csv
```

## Non-Interactive Mode (Legacy CLI)

For scripting, use `--no-interactive` with all required args:

```bash
.venv/bin/python spectral_to_images.py \
  /path/to/data.csv \
  --output-dir ./output \
  --grid-size 32 \
  --automl-max-iterations 100 \
  --no-interactive
```

## Files Generated

| File | Purpose |
|------|---------|
| `spectral_images/*.png` | 32×32 RGB synthetic images |
| `spectral_images_metadata.csv` | Image metadata (filename, features, gradient type, etc.) |
| `visualization_sample_*.png` | 5 samples showing all 5 gradient types |
| `visualization_pipeline_rank_*.png` | Same pipeline across different samples |
| `automl_results.csv` | Top-10 AutoML pipelines found |

## What Each Gradient Type Looks Like

- **Wave** (Rank 1): Horizontal stripes with varying frequency
- **Spiral** (Rank 2): Spiraling pattern from center, tightness varies
- **Fractal** (Rank 3): Complex self-similar Mandelbrot structures  
- **Perlin Noise 1** (Rank 4): Cloudy grainy texture
- **Perlin Noise 2** (Rank 5): Multi-scale fBm texture

All are deterministic and feature-parameterized!

---

**Status**: ✅ Ready for cGAN training
