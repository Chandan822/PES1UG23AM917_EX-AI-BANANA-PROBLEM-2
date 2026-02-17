# How to Use the Jupyter Notebook

## Quick Start

1. **Open the notebook:**
   ```bash
   jupyter notebook explainable_ai_analysis.ipynb
   ```
   Or open it directly in VS Code

2. **Run all cells:**
   - Click "Run All" in the menu, or
   - Press `Shift + Enter` to run each cell sequentially

## What's Inside

The notebook is organized into the following sections:

### 📋 Main Sections:
1. **Setup and Imports** - Load all required libraries
2. **Task 1** - Load breast cancer dataset from sklearn
3. **Task 2** - Train Random Forest classifier (black box model)
4. **Task 3** - Feature selection using importance & SHAP
5. **Task 4** - Generate PDP, ICE, and ALE explanations
6. **Experiment 1** - Feature Correlation Effect (PDP vs ALE)
7. **Experiment 2** - Subgroup Behaviour (ICE curves)
8. **Experiment 3** - Model Change Effect (compare PDP shapes)
9. **Bonus** - SHAP summary plot
10. **Summary** - Final conclusions and insights

### 🎨 Visualizations Generated:
- Partial Dependence Plots (PDP)
- Individual Conditional Expectation (ICE) plots
- Accumulated Local Effects (ALE) plots
- Feature importance bar charts
- Correlation heatmaps
- SHAP summary plots
- Comparative analysis plots

### 💡 Key Features:
- **Interactive cells** - Run and modify code as needed
- **Rich markdown** - Detailed explanations between code cells
- **Inline visualizations** - All plots appear directly in notebook
- **Step-by-step execution** - Follow along easily
- **Educational comments** - Learn as you go

## Tips

- **Run sequentially**: Cells depend on previous ones, so run in order
- **Modify parameters**: Feel free to experiment with different settings
- **Save outputs**: Plots are displayed inline and can be exported
- **Markdown cells**: Read the explanations for better understanding

## Requirements

Make sure you have installed all required packages:
```bash
pip install -r requirements.txt
```

Or if using the virtual environment:
```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

## Alternative: VS Code

You can also run this notebook directly in VS Code:
1. Open `explainable_ai_analysis.ipynb`
2. Select the Python interpreter from the virtual environment
3. Click "Run All" or run cells individually

---

**Note:** The notebook is self-contained and includes all necessary code, explanations, and analysis for the Banana Problem assignment.
