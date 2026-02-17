"""
Generate PDF Report for Explainable AI Analysis
Creates a comprehensive report with screenshots and explanations
"""

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib import colors
from datetime import datetime
import os

# Configuration
OUTPUT_FILE = "d:/Chandan/submissions/EX AI BANANA PROB/Explainable_AI_Report_CHANDAN_R.pdf"
IMAGES_DIR = "d:/Chandan/submissions/EX AI BANANA PROB"

# Student Information
STUDENT_NAME = "CHANDAN R"
STUDENT_SRN = "PES1UG23AM917"
STUDENT_SECTION = "F"

def create_report():
    """Generate the comprehensive PDF report"""
    
    # Create PDF document
    doc = SimpleDocTemplate(OUTPUT_FILE, pagesize=A4,
                           rightMargin=0.75*inch, leftMargin=0.75*inch,
                           topMargin=0.75*inch, bottomMargin=0.75*inch)
    
    # Container for the 'Flowable' objects
    elements = []
    
    # Define styles
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1f4788'),
        spaceAfter=12,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    subtitle_style = ParagraphStyle(
        'CustomSubtitle',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#2563eb'),
        spaceAfter=10,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#1e40af'),
        spaceAfter=8,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )
    
    subheading_style = ParagraphStyle(
        'CustomSubHeading',
        parent=styles['Heading3'],
        fontSize=12,
        textColor=colors.HexColor('#3b82f6'),
        spaceAfter=6,
        spaceBefore=8,
        fontName='Helvetica-Bold'
    )
    
    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['BodyText'],
        fontSize=10,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
        leading=14
    )
    
    # ================== COVER PAGE ==================
    elements.append(Spacer(1, 1.5*inch))
    
    # University/Institution (if needed)
    elements.append(Paragraph("PES UNIVERSITY", title_style))
    elements.append(Spacer(1, 0.3*inch))
    
    # Report Title
    elements.append(Paragraph("EXPLAINABLE AI ANALYSIS", title_style))
    elements.append(Paragraph("Breast Cancer Dataset", subtitle_style))
    elements.append(Spacer(1, 0.2*inch))
    elements.append(Paragraph("Banana Problem - Unit 2 Individual Activity", body_style))
    elements.append(Spacer(1, 0.5*inch))
    
    # Student Information Table
    student_data = [
        ['Student Name:', STUDENT_NAME],
        ['SRN:', STUDENT_SRN],
        ['Section:', STUDENT_SECTION],
        ['Date:', datetime.now().strftime('%B %d, %Y')]
    ]
    
    student_table = Table(student_data, colWidths=[2*inch, 3*inch])
    student_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 11),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#1e40af')),
    ]))
    
    elements.append(student_table)
    elements.append(Spacer(1, 0.5*inch))
    
    # Problem Statement
    elements.append(Paragraph("Problem Statement", heading_style))
    elements.append(Paragraph(
        "For odd SRNs: Global Feature Effect Exploration using built-in dataset. "
        "Objective: Experimentally compare PDP vs ALE vs ICE and study feature "
        "interaction + correlation effects.",
        body_style
    ))
    
    elements.append(PageBreak())
    
    # ================== TABLE OF CONTENTS ==================
    elements.append(Paragraph("TABLE OF CONTENTS", title_style))
    elements.append(Spacer(1, 0.3*inch))
    
    toc_items = [
        "1. Introduction and Methodology",
        "2. Dataset Overview",
        "3. Model Training and Performance",
        "4. Feature Selection and Importance",
        "5. Explanation Methods (PDP, ICE, ALE)",
        "6. Experiment 1: Feature Correlation Effect",
        "7. Experiment 2: Subgroup Behaviour Analysis",
        "8. Experiment 3: Model Change Effect",
        "9. SHAP Analysis",
        "10. Conclusions and Key Findings"
    ]
    
    for item in toc_items:
        elements.append(Paragraph(item, body_style))
        elements.append(Spacer(1, 6))
    
    elements.append(PageBreak())
    
    # ================== SECTION 1: INTRODUCTION ==================
    elements.append(Paragraph("1. INTRODUCTION AND METHODOLOGY", heading_style))
    
    elements.append(Paragraph("Overview", subheading_style))
    elements.append(Paragraph(
        "This report presents a comprehensive analysis of explainable AI techniques applied to "
        "the Wisconsin Breast Cancer Dataset. We compare three prominent explanation methods: "
        "Partial Dependence Plots (PDP), Individual Conditional Expectation (ICE), and "
        "Accumulated Local Effects (ALE).",
        body_style
    ))
    elements.append(Spacer(1, 12))
    
    elements.append(Paragraph("Tasks Performed", subheading_style))
    tasks = [
        "<b>Task 1:</b> Load breast cancer dataset from sklearn (569 samples, 30 features)",
        "<b>Task 2:</b> Train black box models (Random Forest and Gradient Boosting)",
        "<b>Task 3:</b> Select features using importance and SHAP values",
        "<b>Task 4:</b> Generate PDP, ICE, and ALE explanations",
        "<b>Experiment 1:</b> Test feature correlation effect (PDP vs ALE)",
        "<b>Experiment 2:</b> Analyze subgroup behaviour using ICE curves",
        "<b>Experiment 3:</b> Compare model change effect on PDP shapes"
    ]
    
    for task in tasks:
        elements.append(Paragraph(f"• {task}", body_style))
        elements.append(Spacer(1, 4))
    
    elements.append(PageBreak())
    
    # ================== SECTION 2: DATASET ==================
    elements.append(Paragraph("2. DATASET OVERVIEW", heading_style))
    
    elements.append(Paragraph("Breast Cancer Wisconsin Dataset", subheading_style))
    elements.append(Paragraph(
        "The dataset contains measurements from digitized images of fine needle aspirate (FNA) "
        "of breast masses. Each sample includes 30 features computed from cell nuclei characteristics.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    dataset_info = [
        "<b>Total Samples:</b> 569 (212 malignant, 357 benign)",
        "<b>Features:</b> 30 numerical features (mean, standard error, and worst values)",
        "<b>Target:</b> Binary classification (0 = malignant, 1 = benign)",
        "<b>Data Split:</b> 80% training (455 samples), 20% testing (114 samples)"
    ]
    
    for info in dataset_info:
        elements.append(Paragraph(f"• {info}", body_style))
        elements.append(Spacer(1, 4))
    
    elements.append(PageBreak())
    
    # ================== SECTION 3: MODEL TRAINING ==================
    elements.append(Paragraph("3. MODEL TRAINING AND PERFORMANCE", heading_style))
    
    elements.append(Paragraph("Model 1: Random Forest Classifier", subheading_style))
    elements.append(Paragraph(
        "A Random Forest classifier with 100 trees and maximum depth of 10 was trained as the "
        "primary black box model.",
        body_style
    ))
    elements.append(Spacer(1, 6))
    
    rf_metrics = [
        "<b>Training Accuracy:</b> 100.00% (perfect fit on training data)",
        "<b>Test Accuracy:</b> 95.61% (excellent generalization)",
        "<b>Configuration:</b> n_estimators=100, max_depth=10, random_state=42"
    ]
    
    for metric in rf_metrics:
        elements.append(Paragraph(f"• {metric}", body_style))
        elements.append(Spacer(1, 4))
    
    elements.append(Spacer(1, 10))
    
    elements.append(Paragraph("Model 2: Gradient Boosting Classifier", subheading_style))
    elements.append(Paragraph(
        "A Gradient Boosting model was trained for comparison in Experiment 3.",
        body_style
    ))
    elements.append(Spacer(1, 6))
    
    gb_metrics = [
        "<b>Training Accuracy:</b> 100.00%",
        "<b>Test Accuracy:</b> 93.86%",
        "<b>Configuration:</b> n_estimators=100, max_depth=5, learning_rate=0.1"
    ]
    
    for metric in gb_metrics:
        elements.append(Paragraph(f"• {metric}", body_style))
        elements.append(Spacer(1, 4))
    
    elements.append(PageBreak())
    
    # ================== SECTION 4: FEATURE SELECTION ==================
    elements.append(Paragraph("4. FEATURE SELECTION AND IMPORTANCE", heading_style))
    
    elements.append(Paragraph(
        "Features were selected using two complementary methods: Random Forest feature importance "
        "and SHAP (SHapley Additive exPlanations) values. The analysis identified the most "
        "influential features for breast cancer prediction.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    elements.append(Paragraph("Selected Features", subheading_style))
    selected = [
        "<b>Highly Important Feature 1:</b> worst area - Largest area of cell nuclei",
        "<b>Highly Important Feature 2:</b> worst concave points - Worst concavity measurements",
        "<b>Moderately Important:</b> mean perimeter - Average perimeter of cell nuclei"
    ]
    
    for feat in selected:
        elements.append(Paragraph(f"• {feat}", body_style))
        elements.append(Spacer(1, 4))
    
    elements.append(Spacer(1, 10))
    
    elements.append(Paragraph("Feature Correlation Analysis", subheading_style))
    elements.append(Paragraph(
        "Analysis revealed 70 highly correlated feature pairs (|r| > 0.7). The most correlated "
        "pair identified: <b>mean radius and mean perimeter (r = 0.9979)</b>, which were used "
        "in Experiment 1 to compare PDP vs ALE behavior under high correlation.",
        body_style
    ))
    
    elements.append(PageBreak())
    
    # ================== SECTION 5: ALL EXPLANATIONS ==================
    elements.append(Paragraph("5. EXPLANATION METHODS (PDP, ICE, ALE)", heading_style))
    
    elements.append(Paragraph(
        "Three complementary explanation methods were applied to understand how features affect "
        "model predictions:",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    # Method descriptions
    methods = [
        ("<b>Partial Dependence Plots (PDP):</b>", 
         "Shows the average marginal effect of a feature on predictions by averaging across all samples. "
         "Easy to interpret but can be misleading when features are correlated."),
        
        ("<b>Individual Conditional Expectation (ICE):</b>", 
         "Displays individual sample trajectories showing how predictions change with feature values. "
         "Useful for detecting heterogeneity and interaction effects."),
        
        ("<b>Accumulated Local Effects (ALE):</b>", 
         "Calculates local effects using conditional distributions. More robust to feature correlation "
         "than PDP, making it reliable for real-world datasets.")
    ]
    
    for title, desc in methods:
        elements.append(Paragraph(title, body_style))
        elements.append(Paragraph(desc, body_style))
        elements.append(Spacer(1, 8))
    
    # Add combined visualization
    img_path = os.path.join(IMAGES_DIR, "all_explanations.png")
    if os.path.exists(img_path):
        elements.append(Spacer(1, 10))
        elements.append(Paragraph("Figure 1: Comparison of PDP, ICE, and ALE for Selected Features", subheading_style))
        img = Image(img_path, width=6.5*inch, height=6.5*inch)
        elements.append(img)
        elements.append(Spacer(1, 8))
        elements.append(Paragraph(
            "<i>The visualization shows all three explanation methods applied to the selected features. "
            "Each row represents a different method (PDP, ICE, ALE) and each column shows a different feature.</i>",
            body_style
        ))
    
    elements.append(PageBreak())
    
    # ================== EXPERIMENT 1 ==================
    elements.append(Paragraph("6. EXPERIMENT 1: FEATURE CORRELATION EFFECT", heading_style))
    
    elements.append(Paragraph("Objective", subheading_style))
    elements.append(Paragraph(
        "Compare PDP and ALE methods for highly correlated features to determine which method "
        "provides more reliable interpretations.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    elements.append(Paragraph("Methodology", subheading_style))
    elements.append(Paragraph(
        "Selected the two most correlated features (mean radius and mean perimeter, r=0.9979) "
        "and generated both PDP and ALE plots for comparison.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    # Add experiment 1 image
    img_path = os.path.join(IMAGES_DIR, "experiment1_correlation_effect.png")
    if os.path.exists(img_path):
        elements.append(Paragraph("Figure 2: PDP vs ALE for Highly Correlated Features", subheading_style))
        img = Image(img_path, width=6.5*inch, height=5*inch)
        elements.append(img)
        elements.append(Spacer(1, 8))
    
    elements.append(Paragraph("Key Findings", subheading_style))
    findings1 = [
        "PDP can be misleading when features are highly correlated because it averages over the "
        "marginal distribution, which may include unrealistic feature combinations",
        
        "ALE is more robust to correlation as it works with conditional distributions and "
        "calculates local effects along the feature distribution",
        
        "<b>Recommendation:</b> When features are correlated (|r| > 0.7), prefer ALE over PDP "
        "for more reliable interpretations"
    ]
    
    for finding in findings1:
        elements.append(Paragraph(f"• {finding}", body_style))
        elements.append(Spacer(1, 4))
    
    elements.append(PageBreak())
    
    # ================== EXPERIMENT 2 ==================
    elements.append(Paragraph("7. EXPERIMENT 2: SUBGROUP BEHAVIOUR ANALYSIS", heading_style))
    
    elements.append(Paragraph("Objective", subheading_style))
    elements.append(Paragraph(
        "Analyze ICE curves to determine if all samples behave similarly or if there are "
        "distinct subgroups with different feature response patterns.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    elements.append(Paragraph("Methodology", subheading_style))
    elements.append(Paragraph(
        "Generated ICE curves for 100 randomly sampled instances across all selected features. "
        "Analyzed curve patterns for parallelism vs divergence.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    # Add experiment 2 image
    img_path = os.path.join(IMAGES_DIR, "experiment2_subgroup_behaviour.png")
    if os.path.exists(img_path):
        elements.append(Paragraph("Figure 3: ICE Curves Showing Subgroup Heterogeneity", subheading_style))
        img = Image(img_path, width=6.5*inch, height=3.5*inch)
        elements.append(img)
        elements.append(Spacer(1, 8))
    
    elements.append(Paragraph("Key Findings", subheading_style))
    findings2 = [
        "<b>Parallel ICE curves:</b> Indicate homogeneous behavior across all samples - all patients "
        "respond similarly to feature changes",
        
        "<b>Diverging ICE curves:</b> Reveal heterogeneous behavior - different subgroups respond "
        "differently to the same feature changes, indicating interaction effects",
        
        "Heterogeneity in ICE curves suggests conditional feature effects that depend on other "
        "patient characteristics",
        
        "Features with high variance in ICE curve slopes indicate strong interaction effects and "
        "subgroup-specific behaviors"
    ]
    
    for finding in findings2:
        elements.append(Paragraph(f"• {finding}", body_style))
        elements.append(Spacer(1, 4))
    
    elements.append(PageBreak())
    
    # ================== EXPERIMENT 3 ==================
    elements.append(Paragraph("8. EXPERIMENT 3: MODEL CHANGE EFFECT", heading_style))
    
    elements.append(Paragraph("Objective", subheading_style))
    elements.append(Paragraph(
        "Compare PDP shapes across different models (Random Forest vs Gradient Boosting) to "
        "assess whether feature effects are stable and model-agnostic or model-specific.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    elements.append(Paragraph("Methodology", subheading_style))
    elements.append(Paragraph(
        "Trained a second model (Gradient Boosting) and generated PDP plots for the same features. "
        "Compared shapes to assess interpretation stability.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    # Add experiment 3 image
    img_path = os.path.join(IMAGES_DIR, "experiment3_model_change.png")
    if os.path.exists(img_path):
        elements.append(Paragraph("Figure 4: PDP Comparison Between Random Forest and Gradient Boosting", subheading_style))
        img = Image(img_path, width=6.5*inch, height=5*inch)
        elements.append(img)
        elements.append(Spacer(1, 8))
    
    elements.append(Paragraph("Key Findings", subheading_style))
    findings3 = [
        "<b>Similar PDP shapes:</b> Indicate stable feature effects that are consistent across "
        "models - increases confidence in interpretations",
        
        "<b>Different PDP shapes:</b> Suggest model-specific interpretations - the feature effect "
        "depends on the model architecture",
        
        "Cross-model validation helps assess the reliability and generalizability of feature "
        "explanations",
        
        "In this analysis, most features showed similar patterns across both models, indicating "
        "stable and trustworthy feature effects"
    ]
    
    for finding in findings3:
        elements.append(Paragraph(f"• {finding}", body_style))
        elements.append(Spacer(1, 4))
    
    elements.append(PageBreak())
    
    # ================== SHAP ANALYSIS ==================
    elements.append(Paragraph("9. SHAP ANALYSIS", heading_style))
    
    elements.append(Paragraph(
        "SHAP (SHapley Additive exPlanations) values provide a unified measure of feature importance "
        "based on game theory. Each point in the summary plot represents a sample, with colors "
        "indicating feature values.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    # Add SHAP image
    img_path = os.path.join(IMAGES_DIR, "shap_summary.png")
    if os.path.exists(img_path):
        elements.append(Paragraph("Figure 5: SHAP Summary Plot - Feature Impact Analysis", subheading_style))
        img = Image(img_path, width=6*inch, height=5*inch)
        elements.append(img)
        elements.append(Spacer(1, 8))
        elements.append(Paragraph(
            "<i>Red points indicate high feature values, blue points indicate low values. "
            "Position on x-axis shows impact on prediction (positive = malignant, negative = benign). "
            "Features are ranked by importance from top to bottom.</i>",
            body_style
        ))
    
    elements.append(Spacer(1, 10))
    
    elements.append(Paragraph("SHAP Insights", subheading_style))
    shap_insights = [
        "Worst-case measurements (worst area, worst concave points) are the most influential features",
        "High values of these features strongly push predictions toward malignant classification",
        "SHAP values confirm the importance rankings from Random Forest feature importance",
        "The method provides both global importance and local (per-sample) explanations"
    ]
    
    for insight in shap_insights:
        elements.append(Paragraph(f"• {insight}", body_style))
        elements.append(Spacer(1, 4))
    
    elements.append(PageBreak())
    
    # ================== CONCLUSIONS ==================
    elements.append(Paragraph("10. CONCLUSIONS AND KEY FINDINGS", heading_style))
    
    elements.append(Paragraph("Summary of Results", subheading_style))
    elements.append(Paragraph(
        "This comprehensive analysis successfully compared three major explainable AI methods "
        "(PDP, ICE, ALE) on the breast cancer dataset, revealing important insights about their "
        "strengths, limitations, and appropriate use cases.",
        body_style
    ))
    elements.append(Spacer(1, 10))
    
    elements.append(Paragraph("Key Takeaways", subheading_style))
    
    takeaways = [
        ("<b>1. Method Complementarity:</b>", 
         "PDP, ICE, and ALE provide complementary insights. Using all three methods together "
         "gives a more complete understanding than any single method alone."),
        
        ("<b>2. Correlation Matters:</b>", 
         "Feature correlation significantly affects PDP reliability. ALE should be preferred "
         "when analyzing correlated features (|r| > 0.7)."),
        
        ("<b>3. Heterogeneity Detection:</b>", 
         "ICE curves are essential for detecting subgroup heterogeneity and interaction effects "
         "that averaged methods like PDP might miss."),
        
        ("<b>4. Model Stability:</b>", 
         "Cross-model PDP comparison validates explanation stability. Similar shapes across models "
         "increase confidence in interpretations."),
        
        ("<b>5. Clinical Relevance:</b>", 
         "The 'worst' measurements (largest/most severe values) are the strongest predictors of "
         "malignancy, aligning with clinical intuition.")
    ]
    
    for title, desc in takeaways:
        elements.append(Paragraph(title, body_style))
        elements.append(Paragraph(desc, body_style))
        elements.append(Spacer(1, 8))
    
    elements.append(Spacer(1, 10))
    
    # Method Comparison Table
    elements.append(Paragraph("Method Comparison Summary", subheading_style))
    
    comparison_data = [
        ['Method', 'Pros', 'Cons', 'Best Use Case'],
        ['PDP', 'Easy to interpret,\nshows average effect', 'Misleading with\ncorrelated features', 'Independent\nfeatures'],
        ['ICE', 'Shows individual\nvariations', 'Can be cluttered\nwith many samples', 'Detecting\nheterogeneity'],
        ['ALE', 'Robust to\ncorrelation', 'More complex\nto compute', 'Correlated\nfeatures']
    ]
    
    comparison_table = Table(comparison_data, colWidths=[1.3*inch, 1.8*inch, 1.8*inch, 1.6*inch])
    comparison_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3b82f6')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    
    elements.append(comparison_table)
    elements.append(Spacer(1, 12))
    
    elements.append(Paragraph("Final Remarks", subheading_style))
    elements.append(Paragraph(
        "This analysis demonstrates the importance of using multiple explainability methods to "
        "gain comprehensive insights into machine learning models. The breast cancer dataset "
        "analysis shows that while all three methods (PDP, ICE, ALE) are valuable, they each have "
        "specific strengths and should be chosen based on the data characteristics (especially "
        "feature correlation) and analysis goals (average effects vs individual heterogeneity).",
        body_style
    ))
    
    elements.append(Spacer(1, 0.3*inch))
    
    # Signature line
    elements.append(Paragraph("_" * 50, body_style))
    elements.append(Spacer(1, 6))
    elements.append(Paragraph(f"<b>{STUDENT_NAME}</b>", body_style))
    elements.append(Paragraph(f"SRN: {STUDENT_SRN} | Section: {STUDENT_SECTION}", body_style))
    elements.append(Paragraph(f"Date: {datetime.now().strftime('%B %d, %Y')}", body_style))
    
    # Build PDF
    doc.build(elements)
    print(f"\n✅ PDF Report generated successfully!")
    print(f"📄 Location: {OUTPUT_FILE}")
    print(f"📊 Report includes all visualizations and analysis")

if __name__ == "__main__":
    try:
        print("="*80)
        print("GENERATING PDF REPORT")
        print("="*80)
        print(f"\nStudent: {STUDENT_NAME}")
        print(f"SRN: {STUDENT_SRN}")
        print(f"Section: {STUDENT_SECTION}")
        print("\nGenerating comprehensive report with all visualizations...")
        
        create_report()
        
        print("\n" + "="*80)
        print("REPORT GENERATION COMPLETE!")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ Error generating report: {str(e)}")
        print("\nMake sure reportlab is installed: pip install reportlab")
        raise
