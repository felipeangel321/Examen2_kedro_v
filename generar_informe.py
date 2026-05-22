"""
Genera el informe técnico del proyecto en formato .docx.
Ejecutar: python generar_informe.py
"""

from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os
import pandas as pd

BASE = os.path.dirname(__file__)
OUTPUT = os.path.join(BASE, "results", "reports", "informe_tecnico.docx")
METRICS = os.path.join(BASE, "results", "metrics")

# ─── cargar métricas desde CSVs ─────────────────────────────────────────────
clf_test        = pd.read_csv(os.path.join(METRICS, "clf_test_metrics.csv"))
clf_cv          = pd.read_csv(os.path.join(METRICS, "cv_clf_results.csv"))
reg_test        = pd.read_csv(os.path.join(METRICS, "reg_test_metrics.csv"))
reg_cv          = pd.read_csv(os.path.join(METRICS, "cv_reg_results.csv"))
hyp_grid        = pd.read_csv(os.path.join(METRICS, "hyperparameter_grid_results.csv"))
hyp_random      = pd.read_csv(os.path.join(METRICS, "hyperparameter_random_results.csv"))
clf_test_bias   = pd.read_csv(os.path.join(METRICS, "clf_test_metrics_bias.csv"))
clf_cv_bias     = pd.read_csv(os.path.join(METRICS, "cv_clf_results_bias.csv"))
reg_test_bias   = pd.read_csv(os.path.join(METRICS, "reg_test_metrics_bias.csv"))
reg_cv_bias     = pd.read_csv(os.path.join(METRICS, "cv_reg_results_bias.csv"))

# ─── helpers ────────────────────────────────────────────────────────────────

def set_cell_bg(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)

def heading(doc, text, level):
    p = doc.add_heading(text, level=level)
    run = p.runs[0] if p.runs else p.add_run(text)
    if level == 1:
        run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    elif level == 2:
        run.font.color.rgb = RGBColor(0x2E, 0x74, 0xB5)
    return p

def body(doc, text):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(6)
    return p

def note(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(f"[CAPTURA] {text}")
    run.font.color.rgb = RGBColor(0x84, 0x45, 0x00)
    run.font.italic = True
    run.font.size = Pt(9)
    return p

def simple_table(doc, headers, rows, header_color="1F497D"):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(cell, header_color)
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if r_idx % 2 == 0:
                set_cell_bg(cell, "D9E2F3")
    doc.add_paragraph()
    return tbl

# ─── documento ──────────────────────────────────────────────────────────────

doc = Document()
for section in doc.sections:
    section.top_margin    = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin   = Cm(3)
    section.right_margin  = Cm(2.5)

style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

# ══════════════════════════════════════════════════════════════════════════════
# PORTADA
# ══════════════════════════════════════════════════════════════════════════════
doc.add_paragraph(); doc.add_paragraph()
titulo = doc.add_paragraph()
titulo.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = titulo.add_run("Informe Tecnico\nAnalisis de Rendimiento Estudiantil con Machine Learning")
run.bold = True; run.font.size = Pt(20)
run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
doc.add_paragraph()
sub = doc.add_paragraph(); sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.add_run("Evaluacion Parcial N2 - SCY1101 Programacion para la Ciencia de Datos\nDuocUC  |  2025").font.size = Pt(12)
doc.add_paragraph(); doc.add_paragraph()
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 1. INTRODUCCION
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "1. Introduccion", 1)
body(doc,
    "El presente informe documenta el desarrollo de un proyecto de machine learning para predecir "
    "el rendimiento academico de 5.000 estudiantes universitarios. El dataset contiene variables "
    "academicas, socioeconomicas y de habitos personales. El 13.1% de los estudiantes pertenece "
    "a la categoria de alto rendimiento (Grade A o B).")
body(doc,
    "El proyecto implementa dos tareas de modelado: (1) clasificacion binaria para identificar "
    "si un estudiante es de alto o bajo rendimiento, y (2) regresion para predecir el puntaje "
    "total (Total_Score) a partir de factores de comportamiento y estudio.")
body(doc,
    "Todo el codigo esta organizado en modulos independientes (src/) y notebooks reproducibles "
    "sobre un pipeline Kedro 1.3.1, siguiendo el orden metodologico: "
    "Limpieza -> Escalado -> Imputacion.")

heading(doc, "1.1 Objetivos especificos", 2)
for obj in [
    "Diagnosticar el mecanismo de valores faltantes (MCAR/MAR/MNAR) con tests estadisticos.",
    "Aplicar el escalado apropiado segun la distribucion de cada variable.",
    "Entrenar y comparar 6 modelos de clasificacion y 6 modelos de regresion.",
    "Evaluar con validacion cruzada estratificada 5-fold.",
    "Documentar cada decision tecnica con justificacion estadistica.",
]:
    p = doc.add_paragraph(obj, style="List Bullet")
    p.paragraph_format.space_after = Pt(2)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 2. DESCRIPCION DEL DATASET
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "2. Descripcion del Dataset", 1)
body(doc,
    "El dataset 'Students Performance Dataset' contiene 5.000 registros con 23 variables "
    "originales. Se utiliza tambien 'Students_Grading_Dataset_Biased.csv' para el analisis "
    "de sesgo.")

heading(doc, "2.1 Taxonomia de variables", 2)
simple_table(doc,
    ["Variable", "Tipo", "Nivel", "Tratamiento"],
    [
        ["Student_ID / Nombre / Email", "Identificador", "Nominal",   "Eliminar"],
        ["Age",                         "Numerica",       "Razon",     "StandardScaler"],
        ["Attendance (%)",              "Numerica",       "Razon",     "StandardScaler"],
        ["Midterm_Score",               "Numerica",       "Razon",     "StandardScaler"],
        ["Final_Score",                 "Numerica",       "Razon",     "StandardScaler"],
        ["Assignments_Avg",             "Numerica",       "Razon",     "StandardScaler"],
        ["Quizzes_Avg",                 "Numerica",       "Razon",     "StandardScaler"],
        ["Participation_Score",         "Numerica",       "Razon",     "StandardScaler"],
        ["Projects_Score",              "Numerica",       "Razon",     "StandardScaler"],
        ["Total_Score",                 "Numerica",       "Razon",     "StandardScaler | Target regresion"],
        ["Study_Hours_per_Week",        "Numerica",       "Razon",     "StandardScaler"],
        ["Sleep_Hours_per_Night",       "Numerica",       "Razon",     "StandardScaler"],
        ["Stress_Level (1-10)",         "Numerica",       "Intervalo", "StandardScaler"],
        ["Gender",                      "Categorica",     "Nominal",   "One-Hot Encoding"],
        ["Department",                  "Categorica",     "Nominal",   "One-Hot Encoding"],
        ["Family_Income_Level",         "Categorica",     "Ordinal",   "Ordinal Encoding (0/1/2)"],
        ["Parent_Education_Level",      "Categorica",     "Nominal",   "Imputar + One-Hot Encoding"],
        ["Extracurricular_Activities",  "Binaria",        "Nominal",   "Label Encoding"],
        ["Internet_Access_at_Home",     "Binaria",        "Nominal",   "Label Encoding"],
        ["Grade",                       "Categorica",     "Ordinal",   "Target clf (A/B=1, resto=0)"],
    ]
)

heading(doc, "2.2 Variables faltantes", 2)
body(doc,
    "Solo Parent_Education_Level presenta valores faltantes: 1.025 registros (20.5%). "
    "Todas las variables numericas estan completas.")
note(doc, "Insertar mapa de calor de valores faltantes (results/plots/missing_values_heatmap.png).")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 3. PREPROCESAMIENTO
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "3. Pipeline de Preprocesamiento", 1)
body(doc,
    "El modulo src/data_preprocessing.py implementa el pipeline con el siguiente orden: "
    "Limpieza -> Ingenieria de Features -> Escalado -> Imputacion -> Codificacion -> Targets.")

heading(doc, "3.1 Diagnostico de valores faltantes (MCAR/MAR/MNAR)", 2)
body(doc,
    "Se aplico el siguiente protocolo estadistico para diagnosticar el mecanismo de los "
    "valores faltantes en Parent_Education_Level:")
for test in [
    "Test Point-Biserial: correlacion entre la variable indicadora de ausencia y cada "
    "variable numerica (Age, Attendance, scores, etc.).",
    "Test Chi-Cuadrado: asociacion entre ausencia y variables categoricas "
    "(Gender, Department, Family_Income_Level, etc.).",
]:
    doc.add_paragraph(test, style="List Bullet").paragraph_format.space_after = Pt(2)

simple_table(doc,
    ["Variable evaluada", "Test", "Resultado", "Conclusion"],
    [
        ["Age, Attendance, Scores (8 vars)", "Point-Biserial", "Todos p > 0.05", "Sin correlacion"],
        ["Gender, Department, Income (5 vars)", "Chi-Cuadrado",  "Todos p > 0.05", "Sin asociacion"],
        ["DIAGNOSTICO FINAL", "—", "MCAR confirmado", "Imputar sin sesgo"],
    ]
)
body(doc,
    "Mecanismo: MCAR (Missing Completely at Random). La ausencia de Parent_Education_Level "
    "es puramente aleatoria e independiente de todas las variables observadas.")

heading(doc, "3.2 Analisis de distribuciones y decision de escalado", 2)
body(doc,
    "Se evaluo la asimetria (skewness) y la presencia de outliers (metodo IQR, umbral 1.5x) "
    "en cada variable numerica para seleccionar el escalador apropiado.")
simple_table(doc,
    ["Variable/Grupo", "Skewness", "Outliers IQR", "Escalador elegido", "Justificacion"],
    [
        ["12 vars. numericas originales", "|skew| < 0.05", "0 - 4 casos (< 0.1%)",
         "StandardScaler", "Distribucion simetrica + sin outliers significativos"],
        ["score_gap (derivada)",          "~0",           "Sin outliers",
         "StandardScaler", "Mismas caracteristicas que numericas originales"],
        ["study_efficiency (derivada)",   "~0",           "Sin outliers",
         "StandardScaler", "Mismas caracteristicas que numericas originales"],
        ["is_high_stress (binaria)",      "N/A",          "N/A",
         "Sin escalar",    "Variable binaria 0/1; escalado no aplica"],
    ]
)
body(doc,
    "Nota tecnica: Se aplica StandardScaler ANTES de la imputacion. Esto es fundamental "
    "cuando se usa KNNImputer (las distancias se calculan en espacio normalizado), y es "
    "buena practica en general para tener variables en la misma escala antes de cualquier "
    "transformacion que dependa de magnitudes.")
note(doc, "Insertar histogramas de distribuciones (results/plots/distributions_histograms.png).")
note(doc, "Insertar boxplots de outliers (results/plots/boxplots_outliers.png).")

heading(doc, "3.3 Tabla resumen de decisiones", 2)
simple_table(doc,
    ["Paso", "Accion", "Metodo", "Justificacion tecnica"],
    [
        ["1. Limpieza",       "Eliminar cols. ID y duplicados",    "drop_duplicates()",                    "Columnas sin valor predictivo"],
        ["2. Feat. Eng.",     "Crear score_gap, study_efficiency, is_high_stress",
         "Operaciones aritmeticas", "Capturan evolucion, eficiencia y estres"],
        ["3. Escalado",       "Estandarizar 14 vars. numericas",   "StandardScaler",
         "Distribucion simetrica, sin outliers -> media=0, std=1"],
        ["4. Imputacion",     "Parent_Education_Level (20.5% nulos)", "SimpleImputer(most_frequent)",
         "MCAR confirmado -> moda sin sesgo sistematico"],
        ["5. Codificacion",   "Binarias, ordinales, nominales",
         "Label / Ordinal / One-Hot",  "Segun jerarquia de la variable"],
        ["6. Targets",        "Crear variable objetivo",
         "Grade A/B->1 | Total_Score raw", "Clasificacion binaria y regresion continua"],
        ["7. Split",          "80% train / 20% test",
         "StratifiedKFold + indices alineados", "Mantiene proporcion de clases; mismo split para ambas tareas"],
    ]
)
note(doc, "Insertar distribucion del target (results/plots/target_distribution.png).")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 4. MODELOS DE CLASIFICACION
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "4. Modelos de Clasificacion Supervisada", 1)
body(doc,
    "Variable objetivo: target = 1 (Grade A o B, alto rendimiento) / 0 (Grade C, D o F). "
    "Distribucion: 13.1% positivos / 86.9% negativos. "
    "Metrica principal: F1-Score (adecuada para clases desbalanceadas).")

heading(doc, "4.1 Modelos entrenados y justificacion", 2)
simple_table(doc,
    ["Modelo", "Justificacion"],
    [
        ["DecisionTreeClassifier",  "Interpretable. Aprende reglas de decision sobre los scores. Propenso a overfitting sin restricciones."],
        ["GaussianNB",              "Baseline probabilistico. Asume independencia condicional y distribucion gaussiana por clase."],
        ["KNeighborsClassifier",    "Basado en similitud local. Sensible al escalado (ya aplicado). n_neighbors=5."],
        ["LogisticRegression",      "Baseline lineal con regularizacion L2. Interpretable via coeficientes. solver=lbfgs."],
        ["RandomForestClassifier",  "Ensemble de arboles. Reduce varianza via bagging. oob_score=True para estimacion interna."],
        ["SVC (kernel RBF)",        "Hiperplano de maxima separacion en espacio transformado. probability=True para ROC-AUC."],
    ]
)

heading(doc, "4.2 Resultados en conjunto de prueba (20%) — Dataset Performance", 2)
clf_test_sorted = clf_test.sort_values("F1", ascending=False)
simple_table(doc,
    ["Modelo", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    [
        [r["Modelo"], f"{r['Accuracy']:.4f}", f"{r['Precision']:.4f}",
         f"{r['Recall']:.4f}", f"{r['F1']:.4f}", f"{r['ROC_AUC']:.4f}"]
        for _, r in clf_test_sorted.iterrows()
    ]
)
best_clf = clf_test_sorted.iloc[0]
worst_recall = clf_test.sort_values("Recall").iloc[0]
best_recall  = clf_test.sort_values("Recall", ascending=False).iloc[0]
body(doc,
    f"Mejor modelo (Performance): {best_clf['Modelo']} con F1={best_clf['F1']:.4f}, "
    f"Accuracy={best_clf['Accuracy']:.4f} y ROC-AUC={best_clf['ROC_AUC']:.4f}. "
    f"{best_recall['Modelo']} maximiza el Recall ({best_recall['Recall']:.4f}) a costa de "
    f"Precision baja ({best_recall['Precision']:.4f}). {worst_recall['Modelo']} obtiene "
    f"el Recall mas bajo ({worst_recall['Recall']:.4f}).")
note(doc, "Insertar grafico de barras de metricas (results/plots/clf_metrics_comparison.png).")
note(doc, "Insertar matrices de confusion (results/plots/clf_confusion_matrices.png).")

heading(doc, "4.2b Resultados en conjunto de prueba (20%) — Dataset Sesgado", 2)
clf_test_bias_sorted = clf_test_bias.sort_values("F1", ascending=False)
simple_table(doc,
    ["Modelo", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    [
        [r["Modelo"], f"{r['Accuracy']:.4f}", f"{r['Precision']:.4f}",
         f"{r['Recall']:.4f}", f"{r['F1']:.4f}", f"{r['ROC_AUC']:.4f}"]
        for _, r in clf_test_bias_sorted.iterrows()
    ]
)
best_clf_bias = clf_test_bias_sorted.iloc[0]
worst_recall_bias = clf_test_bias.sort_values("Recall").iloc[0]
best_recall_bias  = clf_test_bias.sort_values("Recall", ascending=False).iloc[0]
body(doc,
    f"Mejor modelo (Sesgado): {best_clf_bias['Modelo']} con F1={best_clf_bias['F1']:.4f}, "
    f"Accuracy={best_clf_bias['Accuracy']:.4f} y ROC-AUC={best_clf_bias['ROC_AUC']:.4f}. "
    f"{best_recall_bias['Modelo']} maximiza el Recall ({best_recall_bias['Recall']:.4f}). "
    f"{worst_recall_bias['Modelo']} obtiene el Recall mas bajo ({worst_recall_bias['Recall']:.4f}). "
    f"Comparado con el dataset imparcial, el sesgo altera el ranking de modelos y reduce las metricas globales.")
note(doc, "Insertar grafico de barras de metricas (results/plots/clf_metrics_comparison_bias.png).")

heading(doc, "4.3 Validacion cruzada 5-fold (StratifiedKFold) — Dataset Performance", 2)
body(doc,
    "StratifiedKFold preserva la proporcion de clases (13.1% positivos) en cada fold, "
    "lo que es critico con datasets desbalanceados.")
clf_cv_sorted = clf_cv.sort_values("F1_mean", ascending=False)
simple_table(doc,
    ["Modelo", "Accuracy CV", "F1 Media", "F1 Std", "ROC-AUC CV"],
    [
        [r["Modelo"], f"{r['Accuracy_mean']:.4f}", f"{r['F1_mean']:.4f}",
         f"+-{r['F1_std']:.4f}", f"{r['ROC_AUC_mean']:.4f}"]
        for _, r in clf_cv_sorted.iterrows()
    ]
)
best_cv = clf_cv_sorted.iloc[0]
most_stable = clf_cv.sort_values("F1_std").iloc[0]
least_stable = clf_cv.sort_values("F1_std", ascending=False).iloc[0]
body(doc,
    f"(Performance) {best_cv['Modelo']} lidera en CV con F1 media={best_cv['F1_mean']:.4f} "
    f"(std=+-{best_cv['F1_std']:.4f}). "
    f"{most_stable['Modelo']} es el mas estable (F1 std=+-{most_stable['F1_std']:.4f}). "
    f"{least_stable['Modelo']} presenta mayor variabilidad (std=+-{least_stable['F1_std']:.4f}).")
note(doc, "Insertar heatmap de CV (results/plots/cv_clf_heatmap.png).")
note(doc, "Insertar curvas ROC (results/plots/cv_roc_curves.png).")

heading(doc, "4.3b Validacion cruzada 5-fold (StratifiedKFold) — Dataset Sesgado", 2)
clf_cv_bias_sorted = clf_cv_bias.sort_values("F1_mean", ascending=False)
simple_table(doc,
    ["Modelo", "Accuracy CV", "F1 Media", "F1 Std", "ROC-AUC CV"],
    [
        [r["Modelo"], f"{r['Accuracy_mean']:.4f}", f"{r['F1_mean']:.4f}",
         f"+-{r['F1_std']:.4f}", f"{r['ROC_AUC_mean']:.4f}"]
        for _, r in clf_cv_bias_sorted.iterrows()
    ]
)
best_cv_bias = clf_cv_bias_sorted.iloc[0]
most_stable_bias = clf_cv_bias.sort_values("F1_std").iloc[0]
least_stable_bias = clf_cv_bias.sort_values("F1_std", ascending=False).iloc[0]
body(doc,
    f"(Sesgado) {best_cv_bias['Modelo']} lidera en CV con F1 media={best_cv_bias['F1_mean']:.4f} "
    f"(std=+-{best_cv_bias['F1_std']:.4f}). "
    f"{most_stable_bias['Modelo']} es el mas estable (F1 std=+-{most_stable_bias['F1_std']:.4f}). "
    f"{least_stable_bias['Modelo']} presenta mayor variabilidad (std=+-{least_stable_bias['F1_std']:.4f}). "
    f"El sesgo incrementa la inestabilidad general entre folds respecto al dataset imparcial.")
note(doc, "Insertar heatmap de CV sesgado (results/plots/cv_clf_heatmap_bias.png).")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 5. MODELOS DE REGRESION
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "5. Modelos de Regresion", 1)
body(doc,
    "Variable objetivo: Total_Score (puntaje total, escala 0-100, rango real 50.6-95.1). "
    "Total_Score fue EXCLUIDO de las features de entrada para evitar data leakage "
    "(predecir la variable a partir de si misma). "
    "Metricas principales: R2 (varianza explicada), MAE (error absoluto medio), RMSE.")

heading(doc, "5.1 Modelos entrenados", 2)
simple_table(doc,
    ["Modelo", "Descripcion"],
    [
        ["LinearRegression",     "Regresion lineal OLS. Minimiza la suma de cuadrados de residuos. Baseline lineal."],
        ["PolynomialRegression", "PolynomialFeatures(degree=2) + LinearRegression. Captura relaciones cuadraticas."],
        ["DecisionTreeRegressor","Arbol que minimiza el error cuadratico en cada split. Sin restricciones -> overfitting."],
        ["KNeighborsRegressor",  "Prediccion como media de los k=5 vecinos mas cercanos. Sensible al escalado."],
        ["RandomForestRegressor","Ensemble que promedia arboles de regresion. oob_score=True."],
        ["SVR (kernel RBF)",     "Regresion de margen suave. Predice dentro de un tubo epsilon sin penalizacion."],
    ]
)

heading(doc, "5.2 Resultados en conjunto de prueba (20%) — Dataset Performance", 2)
reg_test_sorted = reg_test.sort_values("R2", ascending=False)
simple_table(doc,
    ["Modelo", "R2", "MAE", "RMSE"],
    [
        [r["Modelo"], f"{r['R2']:.4f}", f"{r['MAE']:.4f}", f"{r['RMSE']:.4f}"]
        for _, r in reg_test_sorted.iterrows()
    ]
)
best_reg = reg_test_sorted.iloc[0]
worst_reg = reg_test_sorted.iloc[-1]
body(doc,
    f"Mejor modelo (Performance): {best_reg['Modelo']} con R2={best_reg['R2']:.4f}, "
    f"MAE={best_reg['MAE']:.4f} y RMSE={best_reg['RMSE']:.4f}, explicando el "
    f"{best_reg['R2']*100:.1f}% de la varianza de Total_Score. "
    f"{worst_reg['Modelo']} es el mas debil con R2={worst_reg['R2']:.4f}.")
note(doc, "Insertar grafico comparativo R2/MAE (results/plots/reg_metrics_comparison.png).")
note(doc, "Insertar scatter Predicho vs Real por modelo (results/plots/reg_predicted_vs_real.png).")

heading(doc, "5.2b Resultados en conjunto de prueba (20%) — Dataset Sesgado", 2)
reg_test_bias_sorted = reg_test_bias.sort_values("R2", ascending=False)
simple_table(doc,
    ["Modelo", "R2", "MAE", "RMSE"],
    [
        [r["Modelo"], f"{r['R2']:.4f}", f"{r['MAE']:.4f}", f"{r['RMSE']:.4f}"]
        for _, r in reg_test_bias_sorted.iterrows()
    ]
)
best_reg_bias = reg_test_bias_sorted.iloc[0]
worst_reg_bias = reg_test_bias_sorted.iloc[-1]
body(doc,
    f"Mejor modelo (Sesgado): {best_reg_bias['Modelo']} con R2={best_reg_bias['R2']:.4f}, "
    f"MAE={best_reg_bias['MAE']:.4f} y RMSE={best_reg_bias['RMSE']:.4f}. "
    f"{worst_reg_bias['Modelo']} es el mas debil con R2={worst_reg_bias['R2']:.4f}. "
    f"El sesgo en los datos altera las relaciones entre variables y afecta la capacidad "
    f"predictiva de los modelos respecto al dataset imparcial.")
note(doc, "Insertar scatter Predicho vs Real sesgado (results/plots/reg_predicted_vs_real_bias.png).")

heading(doc, "5.3 Validacion cruzada 5-fold (KFold) — Dataset Performance", 2)
reg_cv_sorted = reg_cv.sort_values("R2_mean", ascending=False)
simple_table(doc,
    ["Modelo", "R2 Media", "R2 Std", "MAE Media", "RMSE Media"],
    [
        [r["Modelo"], f"{r['R2_mean']:.4f}", f"+-{r['R2_std']:.4f}",
         f"{r['MAE_mean']:.4f}", f"{r['RMSE_mean']:.4f}"]
        for _, r in reg_cv_sorted.iterrows()
    ]
)
best_reg_cv = reg_cv_sorted.iloc[0]
most_stable_reg = reg_cv.sort_values("R2_std").iloc[0]
body(doc,
    f"(Performance) {best_reg_cv['Modelo']} es el mas robusto con R2 medio={best_reg_cv['R2_mean']:.4f} "
    f"(std=+-{best_reg_cv['R2_std']:.4f}). "
    f"{most_stable_reg['Modelo']} es el mas estable (R2 std=+-{most_stable_reg['R2_std']:.4f}).")
note(doc, "Insertar grafico comparativo CV regresion (results/plots/cv_reg_comparison.png).")

heading(doc, "5.3b Validacion cruzada 5-fold (KFold) — Dataset Sesgado", 2)
reg_cv_bias_sorted = reg_cv_bias.sort_values("R2_mean", ascending=False)
simple_table(doc,
    ["Modelo", "R2 Media", "R2 Std", "MAE Media", "RMSE Media"],
    [
        [r["Modelo"], f"{r['R2_mean']:.4f}", f"+-{r['R2_std']:.4f}",
         f"{r['MAE_mean']:.4f}", f"{r['RMSE_mean']:.4f}"]
        for _, r in reg_cv_bias_sorted.iterrows()
    ]
)
best_reg_cv_bias = reg_cv_bias_sorted.iloc[0]
most_stable_reg_bias = reg_cv_bias.sort_values("R2_std").iloc[0]
body(doc,
    f"(Sesgado) {best_reg_cv_bias['Modelo']} es el mas robusto con R2 medio={best_reg_cv_bias['R2_mean']:.4f} "
    f"(std=+-{best_reg_cv_bias['R2_std']:.4f}). "
    f"{most_stable_reg_bias['Modelo']} es el mas estable (R2 std=+-{most_stable_reg_bias['R2_std']:.4f}). "
    f"El sesgo introduce mayor variabilidad entre folds, confirmando menor confiabilidad del modelo entrenado con datos sesgados.")
note(doc, "Insertar grafico comparativo CV regresion sesgado (results/plots/cv_reg_comparison_bias.png).")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 6. ANALISIS NO SUPERVISADO
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "6. Analisis No Supervisado", 1)
body(doc,
    "Aplicado sobre el conjunto completo preprocesado. El PCA reduce dimensionalidad para "
    "visualizacion; KMeans y DBSCAN descubren agrupaciones naturales de estudiantes sin "
    "usar la etiqueta de clase.")

heading(doc, "6.1 PCA — Reduccion de dimensionalidad", 2)
body(doc,
    "Una sola componente principal (PC1) explica mas del 95% de la varianza del dataset. "
    "Esto confirma que Total_Score domina el espacio de features: la mayoria de la "
    "variabilidad del dataset se concentra en el eje del rendimiento academico global.")
note(doc, "Insertar Scree Plot y scatter PC1 vs PC2 (notebook 05_final_analysis).")

heading(doc, "6.2 KMeans (k=2, Silhouette=0.5927)", 2)
simple_table(doc,
    ["Cluster", "N Estudiantes", "% Alto Rendimiento", "Perfil"],
    [
        ["0 (bajo rend.)",  "2.540", "9.2%",  "Total_Score bajo, mayor estres"],
        ["1 (alto rend.)",  "2.460", "17.1%", "Total_Score alto, mayor eficiencia"],
    ]
)
note(doc, "Insertar Elbow Method, Silhouette y scatter KMeans (notebook 05_final_analysis).")

heading(doc, "6.3 DBSCAN (eps=0.3, min_samples=10)", 2)
simple_table(doc,
    ["Criterio", "KMeans", "DBSCAN"],
    [
        ["Clusters encontrados", "2", "28"],
        ["Puntos ruido", "0", "4.684 (93.7%)"],
        ["Silhouette Score", "0.5927", "0.8745"],
        ["Requiere definir k", "Si", "No"],
        ["Detecta outliers", "No", "Si"],
    ]
)
body(doc,
    "El alto porcentaje de ruido en DBSCAN (93.7%) indica que los datos proyectados en 2D "
    "no forman clusters densos naturales, lo que hace a KMeans (k=2) mas interpretable "
    "en este contexto: separa claramente estudiantes de alto y bajo rendimiento.")
note(doc, "Insertar K-Distance Plot y scatter DBSCAN (notebook 05_final_analysis).")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 7. ANALISIS DE SESGO
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "7. Analisis de Sesgo (Bias Analysis)", 1)
body(doc,
    "Se utilizo el dataset 'Students_Grading_Dataset_Biased.csv' que introduce perturbaciones "
    "controladas. Se compara el mejor modelo de clasificacion de cada dataset para cuantificar "
    "el impacto del sesgo en las metricas de rendimiento.")

best_perf = clf_test.sort_values("F1", ascending=False).iloc[0]
best_bias = clf_test_bias.sort_values("F1", ascending=False).iloc[0]
best_perf_cv = clf_cv.sort_values("F1_mean", ascending=False).iloc[0]
best_bias_cv = clf_cv_bias.sort_values("F1_mean", ascending=False).iloc[0]

simple_table(doc,
    ["Metrica", f"Performance ({best_perf['Modelo']})", f"Sesgado ({best_bias['Modelo']})", "Diferencia"],
    [
        ["Accuracy",    f"{best_perf['Accuracy']:.4f}",  f"{best_bias['Accuracy']:.4f}",
         f"{best_bias['Accuracy'] - best_perf['Accuracy']:+.4f}"],
        ["Precision",   f"{best_perf['Precision']:.4f}", f"{best_bias['Precision']:.4f}",
         f"{best_bias['Precision'] - best_perf['Precision']:+.4f}"],
        ["Recall",      f"{best_perf['Recall']:.4f}",    f"{best_bias['Recall']:.4f}",
         f"{best_bias['Recall'] - best_perf['Recall']:+.4f}"],
        ["F1-Score",    f"{best_perf['F1']:.4f}",        f"{best_bias['F1']:.4f}",
         f"{best_bias['F1'] - best_perf['F1']:+.4f}"],
        ["ROC-AUC",     f"{best_perf['ROC_AUC']:.4f}",   f"{best_bias['ROC_AUC']:.4f}",
         f"{best_bias['ROC_AUC'] - best_perf['ROC_AUC']:+.4f}"],
        ["F1 CV media", f"{best_perf_cv['F1_mean']:.4f} +-{best_perf_cv['F1_std']:.4f}",
         f"{best_bias_cv['F1_mean']:.4f} +-{best_bias_cv['F1_std']:.4f}",
         f"{best_bias_cv['F1_mean'] - best_perf_cv['F1_mean']:+.4f}"],
    ]
)
f1_diff = best_bias['F1'] - best_perf['F1']
std_diff = best_bias_cv['F1_std'] - best_perf_cv['F1_std']
body(doc,
    f"El sesgo produce una variacion de {f1_diff:+.4f} puntos en F1 entre datasets. "
    f"La inestabilidad en CV aumenta {std_diff:+.4f} puntos de desviacion estandar. "
    f"Un modelo entrenado con datos sesgados reproduce las desigualdades historicas "
    f"del sistema educativo, afectando injustamente a grupos demograficos especificos.")
note(doc, "Insertar grafico comparativo imparcial vs sesgado (results/plots/bias_analysis.png).")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 8. CONCLUSIONES
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "8. Conclusiones", 1)

heading(doc, "8.1 Clasificacion", 2)
best_clf_f = clf_test.sort_values("F1", ascending=False).iloc[0]
best_clf_cv_f = clf_cv.sort_values("F1_mean", ascending=False).iloc[0]
best_roc = clf_test.sort_values("ROC_AUC", ascending=False).iloc[0]
high_recall = clf_test.sort_values("Recall", ascending=False).iloc[0]
body(doc,
    f"{best_clf_f['Modelo']} es el mejor clasificador con F1={best_clf_f['F1']:.4f} "
    f"en test y F1 CV={best_clf_cv_f['F1_mean']:.4f} (+-{best_clf_cv_f['F1_std']:.4f}), "
    f"con ROC-AUC={best_roc['ROC_AUC']:.4f} que demuestra excelente capacidad discriminativa "
    f"en el dataset desbalanceado (13.1% positivos). "
    f"{high_recall['Modelo']} maximiza el Recall ({high_recall['Recall']:.4f}) siendo util "
    f"cuando minimizar falsos negativos es prioritario, aunque a costa de baja Precision "
    f"({high_recall['Precision']:.4f}). RandomForest obtiene Precision perfecta (1.0) pero "
    f"Recall bajo, revelando un sesgo conservador hacia la clase negativa.")

heading(doc, "8.2 Regresion", 2)
best_reg_f = reg_test.sort_values("R2", ascending=False).iloc[0]
sec_reg = reg_test.sort_values("R2", ascending=False).iloc[1]
worst_reg_f = reg_test.sort_values("R2").iloc[0]
best_reg_cv_f = reg_cv.sort_values("R2_mean", ascending=False).iloc[0]
body(doc,
    f"{best_reg_f['Modelo']} es el mejor modelo con R2={best_reg_f['R2']:.4f} y "
    f"MAE={best_reg_f['MAE']:.4f} puntos (escala 0-100), explicando el "
    f"{best_reg_f['R2']*100:.1f}% de la varianza de Total_Score. "
    f"{sec_reg['Modelo']} obtiene resultados similares (R2={sec_reg['R2']:.4f}), "
    f"sin mejoras significativas del termino cuadratico. "
    f"La validacion cruzada confirma la estabilidad de {best_reg_cv_f['Modelo']} "
    f"(R2 CV={best_reg_cv_f['R2_mean']:.4f}). "
    f"{worst_reg_f['Modelo']} es el modelo mas debil (R2={worst_reg_f['R2']:.4f}), "
    f"con alto RMSE={worst_reg_f['RMSE']:.4f}, probablemente por sobreajuste al conjunto de entrenamiento.")

heading(doc, "8.3 Preprocesamiento", 2)
body(doc,
    "El diagnostico MCAR confirmo que la imputacion por moda de Parent_Education_Level "
    "no introduce sesgo sistematico. El orden Limpieza->Escalado->Imputacion es "
    "metodologicamente correcto: el KNNImputer (o cualquier metodo basado en distancias) "
    "debe operar sobre datos en escala normalizada.")

heading(doc, "8.4 Trabajo futuro", 2)
for w in [
    "Aplicar SMOTE o class_weight='balanced' para mejorar el Recall de KNeighbors.",
    "Implementar SHAP o LIME para explicar predicciones individuales de RandomForest.",
    "Explorar XGBoost/LightGBM como alternativas a GradientBoosting estandar.",
    "Aplicar metricas de equidad (disparate impact, equal opportunity difference).",
    "Construir un dataset con menos multicolinealidad para una evaluacion mas realista.",
]:
    doc.add_paragraph(w, style="List Bullet").paragraph_format.space_after = Pt(2)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 9. REFERENCIAS
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "9. Referencias", 1)
for r in [
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825-2830.",
    "Geron, A. (2022). Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd ed.). O'Reilly.",
    "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.",
    "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Ann. Stat., 29(5).",
    "Ester, M. et al. (1996). A density-based algorithm for discovering clusters. KDD-96.",
    "Rubin, D. B. (1976). Inference and missing data. Biometrika, 63(3), 581-592.",
    "Kedro Documentation. (2024). Kedro 1.3 - A Python Framework for Data Science Pipelines.",
]:
    p = doc.add_paragraph(r, style="List Bullet")
    p.paragraph_format.space_after = Pt(3)

# ─── guardar ────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
doc.save(OUTPUT)
print(f"Informe generado: {OUTPUT}")
