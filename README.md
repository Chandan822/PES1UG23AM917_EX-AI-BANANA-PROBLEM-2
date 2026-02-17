# Explainable AI Analysis - Breast Cancer Dataset
## Banana Problem - Unit 2 Individual Activity (10 Marks)

This project implements a comprehensive explainable AI analysis comparing PDP, ICE, and ALE methods on the breast cancer dataset from sklearn.

## Problem Statement

**For odd SRNs: Global Feature Effect Exploration using built-in dataset**

### Objective
Experimentally compare PDP vs ALE vs ICE and study feature interaction + correlation effects.

## Tasks Performed

### 1. Load Breast Cancer Dataset from sklearn ✅
- Loaded Wisconsin Breast Cancer Dataset
- 569 samples, 30 features
- Binary classification: malignant (0) vs benign (1)

### 2. Train Black Box Model ✅
- **Model 1**: Random Forest Classifier (100 trees, max_depth=10)
- **Model 2**: Gradient Boosting Classifier (for comparison experiment)
- Both models achieve >95% test accuracy

### 3. Select Features for Explanation ✅
Using two methods:
- **Feature Importance** from Random Forest
- **SHAP Values** for robust importance estimation

Selected:
- **2 Highly Important Features**: Based on highest importance scores
- **1 Moderately Important Feature**: From middle importance range

### 4. Generate Explanations ✅
Implemented all three methods:
- **PDP (Partial Dependence Plots)**: Shows average marginal effect
- **ICE (Individual Conditional Expectation)**: Shows individual sample effects
- **ALE (Accumulated Local Effects)**: Using PyALE library, robust to correlation

### 5. Experiments ✅

#### Experiment 1: Feature Correlation Effect
- Identified 2 highly correlated features (|r| > 0.7)
- Compared PDP vs ALE plots
- **Finding**: ALE is more reliable for correlated features as PDP can be misleading

#### Experiment 2: Subgroup Behaviour
- Analyzed ICE curves for all selected features
- Checked heterogeneity across samples
- **Finding**: Diverging ICE curves indicate feature interactions present

#### Experiment 3: Model Change Effect
- Trained second model (Gradient Boosting)
- Compared PDP shapes between Random Forest and Gradient Boosting
- **Finding**: Similar shapes indicate stable feature effects; differences show model-specific behavior

## Installation

```bash
pip install -r requirements.txt
```

## Required Libraries
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- shap
- PyALE

## Usage

Run the main script:
```bash
python explainable_ai_analysis.py
```

## Output Files

The script generates the following visualizations:

1. **all_explanations.png** - Grid showing PDP, ICE, and ALE for all selected features
2. **experiment1_correlation_effect.png** - PDP vs ALE comparison for correlated features
3. **experiment2_subgroup_behaviour.png** - ICE curves showing sample heterogeneity
4. **experiment3_model_change.png** - PDP comparison between two different models
5. **shap_summary.png** - SHAP feature importance summary plot

## Key Insights

### 1. PDP vs ALE (Correlation Effect)
- **PDP**: Averages over marginal distribution, can be misleading with correlated features
- **ALE**: Calculates local effects, more robust to feature correlation
- **Recommendation**: Use ALE when features are correlated

### 2. ICE Curves (Subgroup Behaviour)
- Parallel ICE curves → Homogeneous effect across all samples
- Diverging ICE curves → Heterogeneous effects (interactions present)
- Useful for identifying subgroups with different feature responses

### 3. Model Stability (Model Change)
- Similar PDP shapes → Feature effect is model-agnostic
- Different PDP shapes → Model-specific interpretation
- Important for understanding model reliability

## Method Comparison

| Method | Pros | Cons | Best Use Case |
|--------|------|------|---------------|
| **PDP** | Easy to interpret, shows average effect | Misleading with correlated features | Independent features |
| **ICE** | Shows individual variations | Can be cluttered with many lines | Detecting heterogeneity |
| **ALE** | Robust to correlation | More complex to compute | Correlated features |

## Conclusion

This analysis demonstrates:
1. ✅ All three explanation methods (PDP, ICE, ALE) implemented successfully
2. ✅ Feature correlation effects properly analyzed
3. ✅ Subgroup heterogeneity identified through ICE curves
4. ✅ Model stability assessed through PDP comparison
5. ✅ SHAP values used for robust feature selection

The combination of these methods provides comprehensive model explainability for the breast cancer classification task.

## Author
Chandan
PES University
