# Ecosystem Simulator & Visualization Pipeline

Complete toolkit for simulating phytoremediation ecosystems, analyzing spectral remote sensing data, and generating interactive 3D visualizations.

## Quick Start

### 1. Run Random Forest Model on Your Data

```bash
.venv/bin/python rf_model.py /path/to/your/data.csv --responses CHL_NN ADG443_NN aphy_443 bbp_443
```

**Output:**
- `rf_gridsearch_results.csv` - Model performance metrics in same directory as input data

### 2. Inspect Decision Trees

Extract and visualize the actual decision rules learned by the Random Forest:

```bash
.venv/bin/python rf_inspect_trees.py /path/to/your/data.csv --responses CHL_NN ADG443_NN
```

**Output:**
- `rf_model_CHL_NN.joblib` - Trained model (can be loaded and reused)
- `rf_tree_rules_CHL_NN.txt` - Human-readable decision tree rules

### 3. Convert Spectral Data to RGB Images

Transform 8D spectral measurements into synthetic 2D RGB images:

```bash
.venv/bin/python spectral_to_images.py /path/to/your/data.csv --response CHL_NN --output-dir ./images/
```

### 4. Run Ecosystem Simulation

```bash
.venv/bin/python ecosystem_optimizer.py
```

### 5. View 3D Visualization

```bash
.venv/bin/python generate_ecosystem_viewer.py
# Open ecosystem_viewer.html in your browser
```

**Controls:**
- **Drag** to rotate | **Scroll** to zoom | **Right-click** to pan
- **Play/Pause** to animate | **Timeline slider** to jump to generation

---

## Features

✅ **Random Forest Classification** with hyperparameter tuning
✅ **Decision Tree Extraction** - see what the model learned  
✅ **Spectral → Image Conversion** - 8D → 2D RGB synthesis  
✅ **Multi-Agent Ecosystem Simulator** - plants self-organize  
✅ **Interactive 3D Visualization** - Three.js browser-based  
✅ **Real-time Statistics** - population, fitness, diversity metrics

---

## Plant Types

| Type | Color | Role | Root Depth | Canopy | Height |
|------|-------|------|-----------|--------|--------|
| Hyperaccumulator | 🔴 | Heavy metal uptake | 2.0m | 1.5m | 3.0m |
| Nitrogen Fixer | 🟢 | N-cycling | 3.0m | 2.0m | 4.0m |
| Nurse Plant | 🔵 | Structure | 1.5m | 3.0m | 5.0m |
| Pioneer | 🟡 | Colonizer | 1.0m | 1.0m | 2.0m |

---

## Full Documentation

See individual files:
- [VISION.md](VISION.md) - Complete project vision & roadmap
- [rf_model.py](rf_model.py) - Source code with inline docs