"""
Genera el informe técnico del proyecto en formato .docx.
Ejecutar: python generar_informe.py
"""

from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

OUTPUT = os.path.join(os.path.dirname(__file__), "results", "reports", "informe_tecnico.docx")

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
doc.add_paragraph()
doc.add_paragraph()

titulo = doc.add_paragraph()
titulo.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = titulo.add_run("Informe Técnico\nAnálisis de Rendimiento Estudiantil con Machine Learning")
run.bold = True
run.font.size = Pt(20)
run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

doc.add_paragraph()
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.add_run("Evaluación Parcial N°2 — SCY1101 Programación para la Ciencia de Datos\nDuocUC  |  2025").font.size = Pt(12)

doc.add_paragraph()
doc.add_paragraph()
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 1. INTRODUCCIÓN
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "1. Introducción", 1)
body(doc,
    "El presente informe documenta el desarrollo de un proyecto de machine learning orientado "
    "a predecir el rendimiento académico de estudiantes universitarios. El dataset utilizado "
    "contiene 5.000 registros con variables académicas, socioeconómicas y de hábitos personales.")
body(doc,
    "El objetivo principal es construir un modelo de clasificación binaria que identifique "
    "si un estudiante obtendrá un alto rendimiento (calificación A o B) o bajo rendimiento "
    "(calificación C, D o F). Adicionalmente, se aplican técnicas de aprendizaje no supervisado "
    "para descubrir patrones ocultos en los datos y se analiza el impacto del sesgo en los resultados.")
body(doc,
    "El proyecto se estructura sobre un pipeline Kedro 1.3.1 con módulos independientes en Python "
    "y notebooks de análisis reproducibles. El dataset imparcial presenta una distribución de "
    "13.08% de estudiantes de alto rendimiento versus 86.92% de bajo rendimiento.")

heading(doc, "1.1 Objetivos específicos", 2)
for obj in [
    "Preprocesar el dataset aplicando imputación KNN, codificación y escalado estándar.",
    "Entrenar y comparar seis modelos de clasificación supervisada.",
    "Optimizar los hiperparámetros de cuatro modelos con GridSearchCV y RandomizedSearchCV.",
    "Aplicar PCA, KMeans y DBSCAN para análisis no supervisado.",
    "Evaluar el impacto del sesgo en los datos sobre el rendimiento del modelo.",
    "Documentar hallazgos con código limpio, modular y con docstrings completos.",
]:
    p = doc.add_paragraph(obj, style="List Bullet")
    p.paragraph_format.space_after = Pt(2)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 2. DESCRIPCIÓN DEL DATASET
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "2. Descripción del Dataset", 1)
body(doc,
    "El dataset 'Students Performance Dataset' contiene 5.000 registros de estudiantes "
    "universitarios con 20 variables originales que cubren aspectos académicos, demográficos "
    "y de hábitos de vida. Se trabaja además con un dataset alternativo 'Students_Grading_Dataset_Biased' "
    "que introduce perturbaciones controladas de sesgo para el análisis comparativo.")

heading(doc, "2.1 Variables principales", 2)
simple_table(doc,
    ["Variable", "Tipo", "Descripción"],
    [
        ["Midterm_Score",             "Numérica",    "Nota del examen de mitad de curso (0–100)"],
        ["Final_Score",               "Numérica",    "Nota del examen final (0–100)"],
        ["Assignments_Avg",           "Numérica",    "Promedio de tareas (contiene valores faltantes)"],
        ["Quizzes_Avg",               "Numérica",    "Promedio de quizzes"],
        ["Projects_Score",            "Numérica",    "Nota de proyectos"],
        ["Total_Score",               "Numérica",    "Puntaje total acumulado"],
        ["Attendance (%)",            "Numérica",    "Porcentaje de asistencia (contiene valores faltantes)"],
        ["Study_Hours_per_Week",      "Numérica",    "Horas de estudio semanales"],
        ["Sleep_Hours_per_Night",     "Numérica",    "Horas de sueño por noche"],
        ["Stress_Level (1-10)",       "Numérica",    "Nivel de estrés autoreportado (1 = bajo, 10 = alto)"],
        ["Gender",                    "Categórica",  "Género del estudiante"],
        ["Department",                "Categórica",  "Departamento académico"],
        ["Family_Income_Level",       "Ordinal",     "Nivel de ingreso familiar (Low / Medium / High)"],
        ["Parent_Education_Level",    "Categórica",  "Nivel educativo de los padres (contiene nulos)"],
        ["Extracurricular_Activities","Binaria",     "Participa en actividades extracurriculares (Yes/No)"],
        ["Internet_Access_at_Home",   "Binaria",     "Acceso a internet en casa (Yes/No)"],
        ["Grade",                     "Objetivo",    "Calificación final (A–F) → se binariza como target"],
    ]
)

heading(doc, "2.2 Distribución de la variable objetivo", 2)
body(doc,
    "La variable objetivo se construye binarizando la columna Grade: las calificaciones A y B "
    "corresponden a la clase positiva (alto rendimiento = 1) y las calificaciones C, D y F "
    "a la clase negativa (bajo rendimiento = 0). El dataset imparcial presenta un marcado "
    "desbalance: 13.08% de estudiantes de alto rendimiento versus 86.92% de bajo rendimiento. "
    "Este desbalance justifica el uso de F1-Score como métrica principal en lugar de Accuracy.")
note(doc, "Insertar gráfico de distribución de la variable target (barplot con conteo por clase) — notebook 02.")

heading(doc, "2.3 Análisis de valores faltantes", 2)
body(doc,
    "Se identificaron valores nulos en dos columnas numéricas (Assignments_Avg y Attendance (%)) "
    "y una columna categórica (Parent_Education_Level). La tasa de nulos fue inferior al 10% "
    "en todos los casos, por lo que se optó por imputación en lugar de eliminación de filas.")
note(doc, "Insertar heatmap o tabla con porcentaje de nulos por columna — notebook Data_Cleaning.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 3. PREPROCESAMIENTO
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "3. Pipeline de Preprocesamiento", 1)
body(doc,
    "El módulo src/data_preprocessing.py implementa un pipeline secuencial de 8 pasos "
    "que transforma los datos crudos en un DataFrame listo para el entrenamiento. "
    "Cada paso es una función independiente con docstrings completos en español.")

steps = [
    ("1. Eliminación de columnas ID",
     "Se eliminan Student_ID, First_Name, Last_Name y Email ya que son identificadores "
     "que no aportan capacidad predictiva y podrían inducir sobreajuste."),
    ("2. Imputación numérica (KNN Imputer, k=5)",
     "Se utiliza KNNImputer con 5 vecinos para estimar los valores faltantes en "
     "Assignments_Avg y Attendance (%). El método KNN es preferible a la media/mediana "
     "porque preserva las relaciones entre variables."),
    ("3. Imputación categórica",
     "Los valores nulos en Parent_Education_Level se rellenan con la etiqueta 'Unknown' "
     "para crear una categoría explícita sin eliminar filas."),
    ("4. Ingeniería de features",
     "Se crean tres nuevas variables:\n"
     "  • score_gap = Final_Score − Midterm_Score  (evolución del estudiante en el curso)\n"
     "  • study_efficiency = Total_Score / (Study_Hours_per_Week + 1)  (rendimiento por hora)\n"
     "  • is_high_stress = 1 si Stress_Level > 7, 0 en caso contrario"),
    ("5. Codificación de categóricas",
     "  • Label Encoding: columnas binarias Yes/No (Extracurricular_Activities, Internet_Access_at_Home)\n"
     "  • Ordinal Encoding: Family_Income_Level (Low=0, Medium=1, High=2)\n"
     "  • One-Hot Encoding: Gender, Department, Parent_Education_Level"),
    ("6. Escalado numérico (StandardScaler)",
     "Se aplica StandardScaler (media=0, desviación=1) a las columnas numéricas. "
     "Necesario para modelos sensibles a la escala como Logistic Regression, KNN y SVM."),
    ("7. Creación del target",
     "La columna Grade se transforma en variable binaria: Grade ∈ {A, B} → 1 (alto rendimiento), "
     "Grade ∈ {C, D, F} → 0 (bajo rendimiento). La columna Grade original se elimina."),
]

for title, desc in steps:
    p = doc.add_paragraph()
    p.add_run(title).bold = True
    doc.add_paragraph(desc).paragraph_format.left_indent = Cm(0.5)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 4. MODELOS SUPERVISADOS
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "4. Modelos de Clasificación Supervisada", 1)
body(doc,
    "Se entrenaron seis clasificadores con configuraciones base para establecer un baseline "
    "comparativo. Todos los modelos se entrenan sobre el 80% de los datos (split estratificado, "
    "random_state=42) y se evalúan sobre el 20% restante.")

heading(doc, "4.1 Justificación de modelos seleccionados", 2)
simple_table(doc,
    ["Modelo", "Justificación"],
    [
        ["Logistic Regression",
         "Baseline lineal interpretable. Permite cuantificar el peso de cada feature mediante coeficientes."],
        ["Decision Tree",
         "Modelo no lineal con alta interpretabilidad visual. Útil para identificar reglas de decisión."],
        ["Random Forest",
         "Ensemble de árboles que reduce la varianza. Generalmente supera al árbol individual."],
        ["Gradient Boosting",
         "Ensemble secuencial que minimiza el error de forma iterativa. Fuerte en tabular data."],
        ["K-Nearest Neighbors",
         "Modelo basado en similitud entre instancias, sin supuestos distribucionales."],
        ["SVM (kernel RBF)",
         "Eficaz en espacios de alta dimensionalidad; el kernel RBF captura relaciones no lineales."],
    ]
)

heading(doc, "4.2 Resultados baseline en conjunto de prueba", 2)
body(doc,
    "Los modelos de ensemble (Decision Tree, Random Forest, Gradient Boosting) alcanzaron "
    "métricas perfectas (F1 = 1.00). Esto se explica porque la variable Total_Score es "
    "un proxy directo de la calificación Grade: los árboles de decisión aprenden un único "
    "umbral sobre Total_Score que separa perfectamente las clases. "
    "El SVM con kernel RBF y parámetros por defecto predijo siempre la clase mayoritaria "
    "(F1 = 0.00) debido al marcado desbalance de clases; aun así su ROC-AUC (0.9947) "
    "muestra que el modelo sí tiene capacidad discriminativa, pero el umbral por defecto no es adecuado.")
simple_table(doc,
    ["Modelo", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    [
        ["Decision Tree",       "1.0000", "1.0000", "1.0000", "1.0000", "1.0000"],
        ["Random Forest",       "1.0000", "1.0000", "1.0000", "1.0000", "1.0000"],
        ["Gradient Boosting",   "1.0000", "1.0000", "1.0000", "1.0000", "1.0000"],
        ["Logistic Regression", "0.9950", "0.9846", "0.9771", "0.9808", "0.9998"],
        ["KNN",                 "0.9120", "0.8308", "0.4122", "0.5510", "0.9174"],
        ["SVM (RBF)",           "0.8692", "0.0000", "0.0000", "0.0000", "0.9947"],
    ]
)
note(doc, "Insertar gráfico de barras de comparación de métricas — notebook 03, función plot_metrics_comparison.")
note(doc, "Insertar grid de matrices de confusión de los 6 modelos — notebook 03.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 5. EVALUACIÓN Y VALIDACIÓN CRUZADA
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "5. Evaluación y Validación Cruzada", 1)
body(doc,
    "Además de la evaluación sobre el conjunto de prueba, se aplicó validación cruzada "
    "estratificada de 5 folds (StratifiedKFold, random_state=42) para estimar el rendimiento "
    "generalizado de cada modelo y detectar posibles sobreajustes.")

heading(doc, "5.1 Resultados de validación cruzada (media 5-fold)", 2)
simple_table(doc,
    ["Modelo", "Accuracy CV", "Precision CV", "Recall CV", "F1 CV", "ROC-AUC CV"],
    [
        ["Decision Tree",       "0.9998", "1.0000", "0.9985", "0.9992", "0.9992"],
        ["Random Forest",       "0.9998", "1.0000", "0.9985", "0.9992", "1.0000"],
        ["Gradient Boosting",   "0.9998", "1.0000", "0.9985", "0.9992", "0.9992"],
        ["Logistic Regression", "0.9936", "0.9816", "0.9694", "0.9754", "0.9998"],
        ["KNN",                 "0.9054", "0.7948", "0.3746", "0.5085", "0.8931"],
        ["SVM (RBF)",           "0.8692", "0.0000", "0.0000", "0.0000", "0.9941"],
    ]
)
note(doc, "Insertar heatmap de scores de validación cruzada — notebook 03, función plot_cv_heatmap.")
note(doc, "Insertar curvas ROC superpuestas de los 6 modelos — notebook 03, función plot_roc_curves.")

heading(doc, "5.2 Análisis de resultados", 2)
body(doc,
    "La consistencia entre los scores en test y los scores CV confirma que no hay sobreajuste "
    "severo en los modelos de ensemble. El SVM (ROC-AUC CV = 0.9941) tiene capacidad "
    "discriminativa real pero el umbral de clasificación por defecto (0.5) no funciona con "
    "clases tan desbalanceadas (13% positivos); ajustar el umbral o el parámetro class_weight "
    "mejoraría su F1. KNN muestra un Recall bajo (0.37), lo que indica que pierde muchos "
    "verdaderos positivos, probablemente porque el desbalance de clases afecta la votación "
    "por mayoría entre vecinos.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 6. OPTIMIZACIÓN DE HIPERPARÁMETROS
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "6. Optimización de Hiperparámetros", 1)
body(doc,
    "Se utilizaron dos estrategias de búsqueda según el tamaño del espacio de hiperparámetros:")
body(doc,
    "GridSearchCV: búsqueda exhaustiva. Se aplica a Logistic Regression y Decision Tree, "
    "donde el espacio es pequeño y bien definido.")
body(doc,
    "RandomizedSearchCV (n_iter=40): muestreo aleatorio. Se aplica a Random Forest y "
    "Gradient Boosting, donde la búsqueda exhaustiva sería computacionalmente prohibitiva. "
    "La métrica de optimización en ambos casos es F1-Score con 5-fold CV estratificado.")

heading(doc, "6.1 Espacio de búsqueda", 2)
simple_table(doc,
    ["Modelo", "Método", "Hiperparámetros explorados"],
    [
        ["Logistic Regression", "GridSearchCV",
         "C: [0.01, 0.1, 1, 10, 100] | solver: [lbfgs, liblinear] | max_iter: [500, 1000]"],
        ["Decision Tree", "GridSearchCV",
         "max_depth: [5, 10, 15, None] | min_samples_split: [2, 5, 10] | criterion: [gini, entropy]"],
        ["Random Forest", "RandomizedSearchCV",
         "n_estimators: [50–500] | max_depth: [5–None] | min_samples_split/leaf | max_features: [sqrt, log2]"],
        ["Gradient Boosting", "RandomizedSearchCV",
         "n_estimators: [50–300] | learning_rate: [0.01–0.2] | max_depth: [3, 5, 7] | subsample: [0.7–1.0]"],
    ]
)

heading(doc, "6.2 Mejores hiperparámetros encontrados", 2)
simple_table(doc,
    ["Modelo", "Mejores parámetros"],
    [
        ["Logistic Regression", "C=100, solver=liblinear, max_iter=500"],
        ["Decision Tree",       "max_depth=5, min_samples_split=2, criterion=gini"],
        ["Random Forest",       "n_estimators=200, min_samples_leaf=1, max_features=log2, min_samples_split=2"],
        ["Gradient Boosting",   "n_estimators=200, learning_rate=0.05, max_depth=5, subsample=0.9, min_samples_split=10"],
    ]
)

heading(doc, "6.3 Comparación F1 antes y después de la optimización", 2)
body(doc,
    "Los modelos de ensemble ya alcanzaban F1 ≈ 1.00 en baseline, por lo que la ganancia "
    "de la optimización sobre ellos es marginal. El mayor beneficio se observa en "
    "Logistic Regression, cuyo F1 en CV mejora de 0.9754 a 0.9876 (+0.0122).")
simple_table(doc,
    ["Modelo", "F1 Baseline (test)", "F1 Óptimo (CV)", "Mejora"],
    [
        ["Logistic Regression", "0.9808", "0.9876", "+0.0068"],
        ["Decision Tree",       "1.0000", "0.9990", "—"],
        ["Random Forest",       "1.0000", "0.9990", "—"],
        ["Gradient Boosting",   "1.0000", "0.9990", "—"],
    ]
)
note(doc, "Insertar gráfico de barras antes/después de la optimización — notebook 04.")
note(doc, "Insertar gráfico de impacto del parámetro C en Logistic Regression — notebook 04, función plot_top_params.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 7. ANÁLISIS NO SUPERVISADO
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "7. Análisis No Supervisado", 1)

heading(doc, "7.1 Reducción de Dimensionalidad con PCA", 2)
body(doc,
    "Se aplicó Análisis de Componentes Principales (PCA) sobre el conjunto de datos preprocesado "
    "para reducir la dimensionalidad y visualizar la estructura subyacente de los datos.")
body(doc,
    "Resultado notable: una sola componente principal (PC1) explica más del 95% de la varianza "
    "del dataset. Esto confirma que la variable Total_Score —suma directa de todas las notas— "
    "domina la estructura del espacio de features y actúa como componente casi única. "
    "El resto de las variables (horas de estudio, asistencia, estrés, factores socioeconómicos) "
    "contribuyen muy poco a la varianza total, lo que es consistente con los resultados "
    "perfectos de los modelos de árbol.")
note(doc, "Insertar Scree Plot (varianza explicada acumulada por componente) — notebook 05, sección PCA.")
note(doc, "Insertar scatter plot de los datos proyectados en PC1 vs PC2 con color por clase target.")
note(doc, "Insertar heatmap de loadings de las primeras dos componentes principales.")

heading(doc, "7.1.1 Interpretación de componentes", 2)
body(doc,
    "PC1 está dominada por las variables académicas de puntuación (Midterm_Score, Final_Score, "
    "Assignments_Avg, Total_Score, study_efficiency), lo que la convierte en un índice de "
    "rendimiento global. PC2 recoge la varianza residual de factores comportamentales "
    "(Stress_Level, Sleep_Hours, Study_Hours, Attendance). La separación visual entre clases "
    "en el espacio PC1-PC2 refleja que el rendimiento académico es casi perfectamente "
    "predecible a partir del puntaje total.")

heading(doc, "7.2 Clustering con KMeans", 2)
body(doc,
    "Se aplicó KMeans sobre el espacio PCA 2D para descubrir grupos naturales de estudiantes "
    "sin usar la etiqueta de clase.")
body(doc,
    "La selección del número óptimo de clusters se realizó mediante el Método del Codo "
    "(Elbow Method) y el Silhouette Score evaluados para k = 2 a 10. "
    "El resultado óptimo fue k = 2, con un Silhouette Score de 0.5927.")

simple_table(doc,
    ["Cluster", "N° Estudiantes", "% Alto Rendimiento", "Perfil"],
    [
        ["0 (bajo rendimiento)",  "2.540",  "9.2%",  "Total_Score bajo, mayor estrés"],
        ["1 (alto rendimiento)",  "2.460",  "17.1%", "Total_Score alto, mayor eficiencia de estudio"],
    ]
)
note(doc, "Insertar gráfico Elbow Method — notebook 05.")
note(doc, "Insertar gráfico Silhouette Score vs k — notebook 05.")
note(doc, "Insertar scatter plot de clusters KMeans sobre PC1-PC2 — notebook 05.")
note(doc, "Insertar heatmap de perfil de clusters (media de features por cluster) — notebook 05.")

heading(doc, "7.3 Clustering con DBSCAN", 2)
body(doc,
    "Se implementó DBSCAN como segundo método de clustering. A diferencia de KMeans, DBSCAN "
    "no requiere definir el número de clusters a priori y puede detectar puntos ruido (outliers). "
    "La selección del parámetro epsilon se realizó mediante el K-Distance Plot con k=5.")
body(doc,
    "Se exploró una grilla de parámetros (eps × min_samples). La configuración seleccionada "
    "fue eps=0.3, min_samples=10 por maximizar el Silhouette Score en el espacio 2D de PCA.")

simple_table(doc,
    ["eps", "min_samples", "N° Clusters", "Puntos Ruido", "% Ruido", "Silhouette"],
    [
        ["0.3", "5",  "410", "1.131", "22.6%", "0.5999"],
        ["0.3", "10", "28",  "4.684", "93.7%", "0.8745  ← seleccionado"],
        ["0.5", "5",  "175", "94",    "1.9%",  "-0.0007"],
        ["0.5", "10", "172", "2.404", "48.1%", "0.5758"],
        ["0.8", "5",  "20",  "0",     "0.0%",  "-0.5428"],
        ["1.0", "5",  "1",   "0",     "0.0%",  "0.0000"],
    ]
)
note(doc, "Insertar K-Distance Plot para selección de epsilon — notebook 05.")
note(doc, "Insertar scatter plot de clusters DBSCAN (puntos ruido en gris) sobre PC1-PC2 — notebook 05.")

heading(doc, "7.4 Comparación KMeans vs DBSCAN", 2)
simple_table(doc,
    ["Criterio", "KMeans", "DBSCAN"],
    [
        ["Número de clusters",         "2",         "28"],
        ["Puntos ruido identificados",  "0",         "4.684 (93.7%)"],
        ["Silhouette Score",           "0.5927",    "0.8745"],
        ["Requiere definir k",         "Sí",        "No"],
        ["Detecta outliers",           "No",        "Sí"],
        ["Forma de clusters",          "Esférica",  "Arbitraria"],
    ]
)
body(doc,
    "La alta proporción de ruido en DBSCAN (93.7%) y el elevado número de micro-clusters (28) "
    "sugieren que los datos, una vez proyectados en 2D con PCA, no forman clusters densos "
    "y compactos naturales, salvo por un pequeño grupo altamente concentrado de estudiantes "
    "con puntaje muy alto. KMeans con k=2 es más interpretable en este contexto ya que "
    "divide naturalmente a los estudiantes en dos perfiles de rendimiento.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 8. ANÁLISIS DE SESGO
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "8. Análisis de Sesgo (Bias Analysis)", 1)
body(doc,
    "Se utilizó el dataset 'Students_Grading_Dataset_Biased.csv' que introduce perturbaciones "
    "controladas que simulan condiciones reales de recolección de datos con sesgo sistemático. "
    "Este dataset alternativo presenta un 49.46% de alto rendimiento versus 13.08% en el "
    "dataset imparcial, lo que indica que el sesgo afecta significativamente la distribución "
    "de la variable objetivo.")

heading(doc, "8.1 Naturaleza del sesgo", 2)
body(doc,
    "El dataset sesgado incorpora perturbaciones en la variable Total_Score que favorecen "
    "artificialmente a ciertos grupos socioeconómicos y desfavorecen a otros. Esto simula "
    "situaciones reales donde los datos de entrenamiento reflejan desigualdades históricas "
    "o sistemáticas del sistema educativo.")

heading(doc, "8.2 Impacto del sesgo en el rendimiento del modelo", 2)
body(doc,
    "Se entrenó el mismo Random Forest (n_estimators=100, max_depth=10) con ambos datasets "
    "y se evaluó sobre el 20% de prueba respectivo.")
simple_table(doc,
    ["Métrica", "Dataset Imparcial", "Dataset Sesgado", "Diferencia"],
    [
        ["Accuracy",   "1.0000", "0.7650", "−0.2350"],
        ["Precision",  "1.0000", "0.9221", "−0.0779"],
        ["Recall",     "1.0000", "0.5737", "−0.4263"],
        ["F1-Score",   "1.0000", "0.7073", "−0.2927"],
        ["ROC-AUC",    "1.0000", "0.8409", "−0.1591"],
    ]
)
body(doc,
    "Validación cruzada 5-fold confirmó los resultados: F1 CV imparcial = 0.9992 ± 0.0015 "
    "versus F1 CV sesgado = 0.7128 ± 0.0136. La mayor desviación estándar en el dataset "
    "sesgado (0.0136 vs 0.0015) indica también mayor inestabilidad del modelo.")
note(doc, "Insertar gráfico comparativo de métricas imparcial vs sesgado — notebook 05, sección sesgo.")

heading(doc, "8.3 Reflexión sobre el sesgo", 2)
body(doc,
    "Los resultados demuestran que el sesgo en los datos de entrenamiento degrada "
    "significativamente el rendimiento del modelo (caída de 29.3 puntos en F1). "
    "El modelo entrenado con datos sesgados aprende patrones que reflejan las desigualdades "
    "presentes en el dataset en lugar de las relaciones causales reales entre esfuerzo y rendimiento.")
body(doc,
    "En el contexto educativo, un modelo sesgado podría discriminar injustamente a grupos de "
    "estudiantes basándose en género o nivel socioeconómico, lo cual tiene implicaciones éticas "
    "directas. Herramientas como el análisis de fairness (disparate impact, equal opportunity) "
    "y técnicas de debiasing (reweighting, resampling) son esenciales para mitigar este problema "
    "antes de desplegar modelos en decisiones académicas de alto impacto.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 9. CONCLUSIONES
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "9. Conclusiones", 1)

heading(doc, "9.1 Rendimiento de modelos supervisados", 2)
body(doc,
    "Los modelos de ensemble (Random Forest, Gradient Boosting y Decision Tree) alcanzaron "
    "métricas perfectas (F1 = 1.00) en el dataset imparcial. Esto se explica por la "
    "alta correlación entre Total_Score y la variable objetivo Grade: los árboles aprenden "
    "un umbral único sobre esta variable que separa perfectamente las clases. "
    "En un dataset sin esta característica, el rendimiento sería más diferenciado. "
    "Logistic Regression (F1 = 0.9808) y KNN (F1 = 0.5510) reflejan mejor las limitaciones "
    "de los modelos lineales y los efectos del desbalance de clases respectivamente.")

heading(doc, "9.2 Optimización de hiperparámetros", 2)
body(doc,
    "La mayor ganancia de la optimización se observó en Logistic Regression (+0.0068 en F1 CV), "
    "donde el parámetro C=100 (mayor regularización inversa) y solver=liblinear resultaron óptimos. "
    "Los modelos de árbol ya en baseline alcanzaban el máximo posible, por lo que la optimización "
    "no produjo mejoras adicionales significativas en este caso.")

heading(doc, "9.3 Hallazgos del análisis no supervisado", 2)
body(doc,
    "El PCA confirmó que la mayor parte de la varianza está concentrada en una sola componente "
    "dominada por el puntaje académico. KMeans (k=2) segmentó a los estudiantes en dos perfiles "
    "claros de rendimiento con diferencias en el porcentaje de alto rendimiento (9.2% vs 17.1%). "
    "DBSCAN identificó principalmente ruido (93.7%), lo que indica que los datos no forman "
    "clusters densos en el espacio 2D y que KMeans es más adecuado para este dataset.")

heading(doc, "9.4 Impacto del sesgo", 2)
body(doc,
    "El experimento demostró empíricamente el impacto del sesgo: una caída de 29.3 puntos "
    "en F1-Score y mayor inestabilidad en CV. Esto evidencia que la calidad y equidad de "
    "los datos de entrenamiento son tan críticas como la elección del algoritmo, "
    "especialmente en aplicaciones educativas donde las decisiones afectan directamente "
    "la trayectoria de los estudiantes.")

heading(doc, "9.5 Trabajo futuro", 2)
for w in [
    "Explorar SMOTE o class_weight='balanced' para mejorar el recall de KNN y SVM.",
    "Implementar SHAP para explicar predicciones individuales de Random Forest.",
    "Aplicar métricas de equidad (disparate impact, equal opportunity difference).",
    "Evaluar XGBoost o LightGBM como alternativas a Gradient Boosting estándar.",
    "Recolectar features adicionales que capturen factores causales de rendimiento "
    "no relacionados con puntajes directos.",
]:
    doc.add_paragraph(w, style="List Bullet").paragraph_format.space_after = Pt(2)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 10. REFERENCIAS
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "10. Referencias", 1)
refs = [
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. "
    "Journal of Machine Learning Research, 12, 2825–2830.",
    "Géron, A. (2022). Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow "
    "(3rd ed.). O'Reilly Media.",
    "Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for "
    "discovering clusters in large spatial databases with noise. KDD-96 Proceedings.",
    "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
    "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. "
    "Annals of Statistics, 29(5), 1189–1232.",
    "Kedro Documentation. (2024). Kedro 1.3 — A Python Framework for Reproducible Data "
    "Science Pipelines. Recuperado de https://docs.kedro.org",
]
for r in refs:
    p = doc.add_paragraph(r, style="List Bullet")
    p.paragraph_format.space_after = Pt(3)

# ─── guardar ────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
doc.save(OUTPUT)
print(f"Informe generado: {OUTPUT}")
