# EXPLAINABLE AI ANALYSIS - PROJECT SUMMARY
## Banana Problem - Unit 2 Individual Activity

---

## ✅ COMPLETED TASKS

### Task 1: Load Breast Cancer Dataset ✓
- **Dataset**: Wisconsin Breast Cancer Dataset from sklearn
- **Samples**: 569 (Training: 455, Test: 114)
- **Features**: 30 continuous features
- **Classes**: Binary (0=malignant, 1=benign)
- **Distribution**: 212 malignant, 357 benign

### Task 2: Train Black Box Models ✓
#### Model 1: Random Forest
- **Configuration**: 100 trees, max_depth=10
- **Training Accuracy**: 100.00%
- **Test Accuracy**: 95.61%

#### Model 2: Gradient Boosting
- **Configuration**: 100 estimators, max_depth=5, learning_rate=0.1
- **Training Accuracy**: 100.00%
- **Test Accuracy**: 93.86%

### Task 3: Feature Selection ✓
#### Methods Used:
1. **Feature Importance** (from Random Forest)
2. **SHAP Values** (TreeExplainer)

#### Selected Features:
| Priority | Feature Name | Importance | SHAP Importance |
|----------|-------------|------------|-----------------|
| High | worst area | 0.1400 | 0.0669 |
| High | worst concave points | 0.1295 | 0.0675 |
| Moderate | mean perimeter | 0.0696 | 0.0275 |

#### Feature Correlations:
- worst area ↔ mean perimeter: r = 0.9416
- worst area ↔ worst concave points: r = 0.7474
- mean perimeter ↔ worst concave points: r = 0.7712

### Task 4: Generate Explanations ✓
Implemented all three explanation methods:

1. **PDP (Partial Dependence Plots)**
   - Shows average marginal effect of features
   - Easy to interpret but can be misleading with correlated features

2. **ICE (Individual Conditional Expectation)**
   - Shows individual sample predictions
   - Reveals heterogeneity and interaction effects

3. **ALE (Accumulated Local Effects)**
   - Robust to feature correlation
   - Calculates local effects properly

---

## 📊 EXPERIMENTS CONDUCTED

### Experiment 1: Feature Correlation Effect ✓
**Objective**: Compare PDP vs ALE for highly correlated features

**Features Analyzed**: 
- mean radius ↔ mean perimeter (r = 0.9979)

**Key Findings**:
- PDP can be misleading when features are correlated because it averages over the marginal distribution
- ALE is more robust to feature correlation as it conditions on the distribution
- **Recommendation**: Use ALE when dealing with correlated features

**Output**: `experiment1_correlation_effect.png`

### Experiment 2: Subgroup Behaviour Analysis ✓
**Objective**: Examine ICE curves to detect heterogeneous effects

**Analysis**:
- Plotted ICE curves for 100 random samples
- Examined curve patterns for all selected features

**Key Findings**:
- **Parallel ICE curves** → Homogeneous behavior (no interactions)
- **Diverging ICE curves** → Heterogeneous behavior (feature interactions present)
- Subgroups show different responses to feature changes

**Output**: `experiment2_subgroup_behaviour.png`

### Experiment 3: Model Change Effect ✓
**Objective**: Compare PDP shapes across different models

**Models Compared**:
- Random Forest vs Gradient Boosting

**Key Findings**:
- Similar PDP shapes → Feature effect is model-agnostic and stable
- Different PDP shapes → Model-specific interpretation required
- Both models show consistent feature importance patterns

**Output**: `experiment3_model_change.png`

---

## 📁 GENERATED FILES

1. **all_explanations.png** (3x3 grid)
   - PDP plots for 3 selected features
   - ICE plots for 3 selected features
   - ALE plots for 3 selected features

2. **experiment1_correlation_effect.png**
   - PDP vs ALE comparison for correlated features
   - Demonstrates why ALE is superior for correlated data

3. **experiment2_subgroup_behaviour.png**
   - ICE curves showing individual sample variations
   - Reveals interaction effects and heterogeneity

4. **experiment3_model_change.png**
   - PDP comparison between Random Forest and Gradient Boosting
   - Shows model stability in feature interpretation

5. **shap_summary.png**
   - SHAP summary plot showing feature importance
   - Displays impact direction (red=high, blue=low feature values)

---

## 🔬 KEY INSIGHTS & CONCLUSIONS

### 1. Method Comparison

| Method | Strengths | Weaknesses | Best Use Case |
|--------|-----------|------------|---------------|
| **PDP** | • Simple interpretation<br>• Shows average effect<br>• Quick to compute | • Misleading with correlated features<br>• Hides individual variations | Independent features only |
| **ICE** | • Shows individual effects<br>• Reveals heterogeneity<br>• Detects interactions | • Can be cluttered<br>• Harder to summarize | Detecting subgroups |
| **ALE** | • Robust to correlation<br>• Unbiased estimates<br>• Local effects | • More complex<br>• Harder to interpret | Correlated features |

### 2. Feature Importance Rankings

**Top 5 Most Important Features:**
1. worst concave points (SHAP: 0.0675)
2. worst area (SHAP: 0.0669)
3. worst radius (SHAP: 0.0486)
4. worst perimeter (SHAP: 0.0438)
5. mean concave points (SHAP: 0.0416)

### 3. Correlation Effects
- Found **70 feature pairs** with |r| > 0.7
- Strongest correlation: mean radius ↔ mean perimeter (r = 0.9979)
- Geometric features (radius, perimeter, area) are highly correlated
- **Impact**: PDP becomes unreliable for these features

### 4. Model Behavior
- Both Random Forest and Gradient Boosting show similar feature effects
- This indicates **stable and reliable** feature relationships
- Model-agnostic interpretations are possible for this dataset

### 5. Practical Recommendations

For breast cancer prediction:
1. **Use ALE** for correlated geometric features
2. **Check ICE curves** to identify patient subgroups
3. Focus on "worst" features (worst radius, worst area, worst concave points)
4. Consider feature interactions when making predictions

---

## 📚 TECHNICAL IMPLEMENTATION

### Libraries Used:
- `scikit-learn`: Dataset, models, PDP/ICE
- `shap`: SHAP values and explanations
- `PyALE`: ALE plots
- `matplotlib/seaborn`: Visualizations
- `pandas/numpy`: Data processing

### Code Structure:
```
explainable_ai_analysis.py (main script)
├── Data Loading & Preprocessing
├── Model Training (RF + GB)
├── Feature Selection (Importance + SHAP)
├── Explanation Generation (PDP + ICE + ALE)
├── Experiment 1: Correlation Effect
├── Experiment 2: Subgroup Behaviour
├── Experiment 3: Model Change
└── Results Summary
```

---

## 🎯 LEARNING OUTCOMES

1. ✅ Understand differences between PDP, ICE, and ALE
2. ✅ Recognize when correlation affects interpretability
3. ✅ Detect heterogeneous effects using ICE curves
4. ✅ Assess model stability through PDP comparison
5. ✅ Apply appropriate explanation method based on data characteristics

---

## 🏆 PROJECT COMPLETION STATUS

| Requirement | Status | Notes |
|------------|--------|-------|
| Load breast cancer dataset | ✅ | sklearn.datasets |
| Train black box model | ✅ | RF + GB (>93% accuracy) |
| Select 2 high + 1 moderate features | ✅ | Using importance + SHAP |
| Implement PDP | ✅ | sklearn.inspection |
| Implement ICE | ✅ | sklearn.inspection |
| Implement ALE | ✅ | PyALE library |
| Exp 1: Correlation effect | ✅ | PDP vs ALE comparison |
| Exp 2: Subgroup behaviour | ✅ | ICE analysis |
| Exp 3: Model change | ✅ | RF vs GB PDPs |
| Documentation | ✅ | README + Summary |

---

## 📝 CONCLUSION

This project successfully demonstrates comprehensive explainable AI analysis on the breast cancer dataset. All three explanation methods (PDP, ICE, ALE) were implemented and compared through systematic experiments. The analysis reveals:

1. **Correlation matters**: ALE outperforms PDP for correlated features
2. **Heterogeneity exists**: ICE curves show subgroup differences
3. **Models agree**: Feature effects are stable across different models
4. **"Worst" features dominate**: Worst area and worst concave points are most predictive

The combination of these methods provides robust model explainability essential for medical decision-making.

---

**Project Author**: Chandan  
**Institution**: PES University  
**Course**: Explainable AI  
**Assignment**: Banana Problem - Unit 2 (10 Marks)  
**Completion Date**: 2026  

---
