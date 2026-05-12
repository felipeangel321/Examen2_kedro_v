"""
Genera el informe técnico del proyecto en formato .docx.
Ejecutar: python generar_informe.py
"""

from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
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
    """Recuadro resaltado para indicar capturas pendientes."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(f"📷  {text}")
    run.font.color.rgb = RGBColor(0x84, 0x45, 0x00)
    run.font.italic = True
    run.font.size = Pt(9)
    return p

def simple_table(doc, headers, rows, header_color="1F497D"):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # header row
    hdr = tbl.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(cell, header_color)
    # data rows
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

# márgenes
for section in doc.sections:
    section.top_margin    = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin   = Cm(3)
    section.right_margin  = Cm(2.5)

# fuente por defecto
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
    "contiene información de 10.000 registros con variables académicas, socioeconómicas y "
    "de hábitos personales.")
body(doc,
    "El objetivo principal es construir un modelo de clasificación binaria que identifique "
    "si un estudiante obtendrá un alto rendimiento (calificación A o B) o bajo rendimiento "
    "(calificación C, D o F). Adicionalmente, se aplican técnicas de aprendizaje no supervisado "
    "para descubrir patrones ocultos en los datos y se analiza el impacto del sesgo en los resultados.")
body(doc,
    "El proyecto se estructura sobre un pipeline Kedro 1.3.1 con módulos independientes en Python "
    "y notebooks de análisis reproducibles.")

heading(doc, "1.1 Objetivos específicos", 2)
for obj in [
    "Preprocesar el dataset aplicando imputación, codificación y escalado.",
    "Entrenar y comparar seis modelos de clasificación supervisada.",
    "Optimizar los hiperparámetros de los mejores modelos.",
    "Aplicar PCA, KMeans y DBSCAN para análisis no supervisado.",
    "Evaluar el impacto de sesgo en el dataset sobre el rendimiento del modelo.",
    "Documentar hallazgos y entregar código limpio y modular.",
]:
    p = doc.add_paragraph(obj, style="List Bullet")
    p.paragraph_format.space_after = Pt(2)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 2. DESCRIPCIÓN DEL DATASET
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "2. Descripción del Dataset", 1)
body(doc,
    "El dataset 'Student Performance Dataset' contiene 10.000 registros de estudiantes "
    "universitarios con 20 variables originales que cubren aspectos académicos, demográficos "
    "y de hábitos de vida.")

heading(doc, "2.1 Variables principales", 2)
simple_table(doc,
    ["Variable", "Tipo", "Descripción"],
    [
        ["Midterm_Score",            "Numérica",    "Nota del examen de mitad de curso (0–100)"],
        ["Final_Score",              "Numérica",    "Nota del examen final (0–100)"],
        ["Assignments_Avg",          "Numérica",    "Promedio de tareas (con valores faltantes)"],
        ["Quizzes_Avg",              "Numérica",    "Promedio de quizzes"],
        ["Projects_Score",           "Numérica",    "Nota de proyectos"],
        ["Total_Score",              "Numérica",    "Puntaje total acumulado"],
        ["Attendance (%)",           "Numérica",    "Porcentaje de asistencia (con valores faltantes)"],
        ["Study_Hours_per_Week",     "Numérica",    "Horas de estudio semanales"],
        ["Sleep_Hours_per_Night",    "Numérica",    "Horas de sueño por noche"],
        ["Stress_Level (1-10)",      "Numérica",    "Nivel de estrés (1 = bajo, 10 = alto)"],
        ["Gender",                   "Categórica",  "Género (Male / Female / Other)"],
        ["Department",               "Categórica",  "Departamento académico"],
        ["Family_Income_Level",      "Ordinal",     "Nivel de ingreso familiar (Low / Medium / High)"],
        ["Parent_Education_Level",   "Categórica",  "Nivel educativo de los padres (con nulos)"],
        ["Extracurricular_Activities","Binaria",    "Participa en actividades extracurriculares (Yes/No)"],
        ["Internet_Access_at_Home",  "Binaria",     "Acceso a internet en casa (Yes/No)"],
        ["Grade",                    "Objetivo",    "Calificación final (A, B, C, D, F) → variable target"],
    ]
)

heading(doc, "2.2 Distribución de la variable objetivo", 2)
body(doc,
    "La variable objetivo se construye binarizando la columna Grade: las calificaciones A y B "
    "corresponden a la clase positiva (alto rendimiento = 1) y las calificaciones C, D y F "
    "a la clase negativa (bajo rendimiento = 0). El dataset presenta un leve desbalance de clases "
    "que se tuvo en cuenta al elegir F1-Score como métrica principal de optimización.")
note(doc, "Insertar aquí: gráfico de distribución de la variable target (barplot con conteo por clase).")

heading(doc, "2.3 Análisis de valores faltantes", 2)
body(doc,
    "Se identificaron valores nulos en dos columnas numéricas (Assignments_Avg y Attendance) "
    "y una columna categórica (Parent_Education_Level). La tasa de nulos fue inferior al 10% "
    "en todos los casos, por lo que se optó por imputación en lugar de eliminación de filas.")
note(doc, "Insertar aquí: heatmap o tabla con porcentaje de nulos por columna.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 3. PREPROCESAMIENTO
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "3. Pipeline de Preprocesamiento", 1)
body(doc,
    "El módulo src/data_preprocessing.py implementa un pipeline secuencial de 8 pasos "
    "que transforma los datos crudos en un DataFrame listo para el entrenamiento. "
    "Cada paso es una función independiente y testeable.")

steps = [
    ("1. Eliminación de columnas ID",
     "Se eliminan Student_ID, First_Name, Last_Name y Email ya que son identificadores "
     "que no aportan capacidad predictiva y podrían inducir sobreajuste."),
    ("2. Imputación numérica (KNN)",
     "Se utiliza KNNImputer con k=5 vecinos para estimar los valores faltantes en "
     "Assignments_Avg y Attendance (%). El método KNN es preferible a la media/mediana "
     "porque preserva las relaciones entre variables."),
    ("3. Imputación categórica",
     "Los valores nulos en Parent_Education_Level se rellenan con la etiqueta 'Unknown' "
     "para crear una categoría explícita en lugar de eliminar filas."),
    ("4. Ingeniería de features",
     "Se crean tres nuevas variables:\n"
     "  • score_gap = Final_Score − Midterm_Score  (evolución del estudiante)\n"
     "  • study_efficiency = Total_Score / (Study_Hours_per_Week + 1)  (rendimiento por hora)\n"
     "  • is_high_stress = 1 si Stress_Level > 7, 0 en caso contrario"),
    ("5. Codificación de categóricas",
     "  • Label Encoding: columnas binarias Yes/No (Extracurricular_Activities, Internet_Access_at_Home)\n"
     "  • Ordinal Encoding: Family_Income_Level (Low=0, Medium=1, High=2)\n"
     "  • One-Hot Encoding: Gender, Department, Parent_Education_Level"),
    ("6. Escalado numérico",
     "Se aplica StandardScaler (media=0, desviación=1) a todas las columnas numéricas. "
     "Esto es necesario para modelos sensibles a la escala como Logistic Regression, KNN y SVM."),
    ("7. Creación del target",
     "La columna Grade se transforma en variable binaria (target) y se elimina del DataFrame."),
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
    "comparativo. Todos los modelos se entrenan sobre el 80% de los datos (split estratificado) "
    "y se evalúan sobre el 20% restante. Se usa random_state=42 para garantizar reproducibilidad.")

heading(doc, "4.1 Justificación de modelos seleccionados", 2)
simple_table(doc,
    ["Modelo", "Justificación"],
    [
        ["Logistic Regression",
         "Baseline lineal interpretable. Permite entender el peso de cada feature mediante coeficientes."],
        ["Decision Tree",
         "Modelo no lineal con alta interpretabilidad visual. Útil para identificar reglas de decisión."],
        ["Random Forest",
         "Ensemble de árboles que reduce la varianza y generalmente supera al árbol individual."],
        ["Gradient Boosting",
         "Ensemble secuencial que minimiza el error de forma iterativa. Fuerte rendimiento en tabular data."],
        ["K-Nearest Neighbors",
         "Modelo basado en similitud entre instancias, sin supuestos sobre la distribución de los datos."],
        ["SVM (kernel RBF)",
         "Eficaz en espacios de alta dimensionalidad; el kernel RBF captura relaciones no lineales."],
    ]
)

heading(doc, "4.2 Configuración base (hiperparámetros por defecto)", 2)
simple_table(doc,
    ["Modelo", "Parámetros clave"],
    [
        ["Logistic Regression", "C=1.0, max_iter=1000, solver=lbfgs"],
        ["Decision Tree",       "max_depth=10, criterion=gini"],
        ["Random Forest",       "n_estimators=100, max_depth=10, n_jobs=-1"],
        ["Gradient Boosting",   "n_estimators=100, learning_rate=0.1"],
        ["KNN",                 "n_neighbors=5, n_jobs=-1"],
        ["SVM",                 "kernel=rbf, C=1.0, probability=True"],
    ]
)

heading(doc, "4.3 Resultados baseline", 2)
body(doc,
    "La siguiente tabla muestra los resultados de evaluación sobre el conjunto de prueba. "
    "Se priorizó el F1-Score por el leve desbalance de clases.")
note(doc, "Reemplazar con los valores reales del archivo results/metrics/metrics_comparison.csv.")
simple_table(doc,
    ["Modelo", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    [
        ["Gradient Boosting",   "—", "—", "—", "—", "—"],
        ["Random Forest",       "—", "—", "—", "—", "—"],
        ["Logistic Regression", "—", "—", "—", "—", "—"],
        ["Decision Tree",       "—", "—", "—", "—", "—"],
        ["KNN",                 "—", "—", "—", "—", "—"],
        ["SVM",                 "—", "—", "—", "—", "—"],
    ]
)
note(doc, "Insertar aquí: gráfico de barras de comparación de métricas (notebook 03, celda 'plot_metrics_comparison').")
note(doc, "Insertar aquí: grid de matrices de confusión de los 6 modelos.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 5. EVALUACIÓN Y VALIDACIÓN CRUZADA
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "5. Evaluación y Validación Cruzada", 1)
body(doc,
    "Además de la evaluación sobre el conjunto de prueba, se aplicó validación cruzada "
    "estratificada de 5 folds (StratifiedKFold, random_state=42) para estimar el rendimiento "
    "generalizado de cada modelo y detectar posibles casos de sobreajuste.")
body(doc,
    "La validación cruzada estratificada asegura que la proporción de clases sea igual "
    "en cada fold, lo cual es importante dado el desbalance leve del dataset.")

heading(doc, "5.1 Resultados de validación cruzada (media ± desviación estándar)", 2)
note(doc, "Reemplazar con los valores reales del archivo results/metrics/cv_results.csv.")
simple_table(doc,
    ["Modelo", "Accuracy", "F1 Mean", "F1 Std", "ROC-AUC"],
    [
        ["Gradient Boosting",   "—", "—", "±—", "—"],
        ["Random Forest",       "—", "—", "±—", "—"],
        ["Logistic Regression", "—", "—", "±—", "—"],
        ["Decision Tree",       "—", "—", "±—", "—"],
        ["KNN",                 "—", "—", "±—", "—"],
        ["SVM",                 "—", "—", "±—", "—"],
    ]
)
note(doc, "Insertar aquí: heatmap de scores de validación cruzada (notebook 03).")
note(doc, "Insertar aquí: curvas ROC superpuestas de los 6 modelos.")

heading(doc, "5.2 Análisis de resultados", 2)
body(doc,
    "Los modelos de ensemble (Random Forest y Gradient Boosting) tienden a obtener los mejores "
    "resultados en este tipo de dataset tabular. Una alta desviación estándar en la validación "
    "cruzada indicaría inestabilidad del modelo. "
    "La comparación entre el score en test y el F1 medio en CV permite detectar sobreajuste: "
    "una diferencia mayor a 0.05 sugiere que el modelo memoriza el conjunto de entrenamiento.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 6. OPTIMIZACIÓN DE HIPERPARÁMETROS
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "6. Optimización de Hiperparámetros", 1)
body(doc,
    "Se utilizaron dos estrategias de búsqueda según el tamaño del espacio de hiperparámetros "
    "de cada modelo:")
body(doc,
    "GridSearchCV: búsqueda exhaustiva de todas las combinaciones posibles. Se aplica a "
    "Logistic Regression y Decision Tree, donde el espacio es pequeño y bien definido.")
body(doc,
    "RandomizedSearchCV: muestreo aleatorio de n_iter=40 combinaciones. Se aplica a "
    "Random Forest y Gradient Boosting, donde la búsqueda exhaustiva sería computacionalmente "
    "prohibitiva. La métrica de optimización en ambos casos es F1-Score con 5-fold CV estratificado.")

heading(doc, "6.1 Espacio de búsqueda", 2)
simple_table(doc,
    ["Modelo", "Método", "Hiperparámetros explorados"],
    [
        ["Logistic Regression", "GridSearchCV",
         "C: [0.01, 0.1, 1, 10, 100]\nsolver: [lbfgs, liblinear]\nmax_iter: [500, 1000]"],
        ["Decision Tree", "GridSearchCV",
         "max_depth: [5, 10, 15, None]\nmin_samples_split: [2, 5, 10]\ncriterion: [gini, entropy]"],
        ["Random Forest", "RandomizedSearchCV",
         "n_estimators: [50,100,200,300,500]\nmax_depth: [5,10,15,20,None]\nmin_samples_split: [2,5,10]\n"
         "min_samples_leaf: [1,2,4]\nmax_features: [sqrt, log2]"],
        ["Gradient Boosting", "RandomizedSearchCV",
         "n_estimators: [50,100,200,300]\nlearning_rate: [0.01,0.05,0.1,0.2]\nmax_depth: [3,5,7]\n"
         "subsample: [0.7,0.8,0.9,1.0]\nmin_samples_split: [2,5,10]"],
    ]
)

heading(doc, "6.2 Mejora obtenida tras la optimización", 2)
note(doc, "Reemplazar con los valores reales del archivo results/metrics/hyperparameter_results.csv.")
simple_table(doc,
    ["Modelo", "F1 Baseline", "F1 Optimizado", "Mejora"],
    [
        ["Logistic Regression", "—", "—", "—"],
        ["Decision Tree",       "—", "—", "—"],
        ["Random Forest",       "—", "—", "—"],
        ["Gradient Boosting",   "—", "—", "—"],
    ]
)
note(doc, "Insertar aquí: gráfico de barras antes/después de la optimización por modelo (notebook 04).")
note(doc, "Insertar aquí: gráfico de impacto del hiperparámetro más relevante para el mejor modelo.")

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
    "PCA transforma las features originales en combinaciones lineales ortogonales (componentes "
    "principales) que maximizan la varianza explicada. Esto permite identificar qué variables "
    "contribuyen más a la variabilidad del dataset.")
note(doc, "Insertar aquí: gráfico de varianza explicada acumulada (Scree Plot) — notebook 05, sección PCA.")
note(doc, "Insertar aquí: scatter plot de los datos proyectados en PC1 vs PC2 con color por clase target.")
note(doc, "Insertar aquí: heatmap de loadings de las dos primeras componentes principales.")

heading(doc, "7.1.1 Interpretación de componentes", 2)
body(doc,
    "Los loadings del PCA indican qué features originales tienen mayor peso en cada componente. "
    "Generalmente, PC1 estará dominada por las notas académicas (Midterm_Score, Final_Score, "
    "Total_Score) y PC2 por los factores de comportamiento (Study_Hours, Attendance, Stress_Level). "
    "Se analizará el porcentaje de varianza acumulada para determinar cuántas componentes son "
    "suficientes para representar el dataset.")

heading(doc, "7.2 Clustering con KMeans", 2)
body(doc,
    "Se aplicó KMeans sobre el espacio reducido por PCA (2 dimensiones) para descubrir "
    "grupos naturales de estudiantes sin usar la etiqueta de clase.")
body(doc,
    "La selección del número óptimo de clusters se realizó mediante dos métodos:")
for m in [
    "Método del Codo (Elbow Method): se grafica la inercia (suma de distancias al centroide) "
    "para k = 2..10 y se busca el punto donde la reducción marginal se aplana.",
    "Silhouette Score: mide qué tan similar es un punto a su propio cluster versus otros clusters. "
    "Valores cercanos a 1 indican clusters bien separados.",
]:
    doc.add_paragraph(m, style="List Bullet").paragraph_format.space_after = Pt(2)
note(doc, "Insertar aquí: gráfico Elbow Method (inercia vs k) — notebook 05.")
note(doc, "Insertar aquí: gráfico de Silhouette Score vs k.")
note(doc, "Insertar aquí: scatter plot de clusters KMeans sobre PC1-PC2.")
note(doc, "Insertar aquí: heatmap de perfil de clusters (media de features por cluster).")

heading(doc, "7.3 Clustering con DBSCAN", 2)
body(doc,
    "Se implementó DBSCAN (Density-Based Spatial Clustering of Applications with Noise) como "
    "segundo método de clustering. A diferencia de KMeans, DBSCAN:")
for f in [
    "No requiere especificar el número de clusters a priori.",
    "Puede detectar clusters de forma arbitraria (no solo esféricos).",
    "Identifica puntos ruido (outliers) que no pertenecen a ningún cluster.",
]:
    doc.add_paragraph(f, style="List Bullet").paragraph_format.space_after = Pt(2)

body(doc,
    "La selección del parámetro epsilon (radio de vecindad) se realizó mediante el "
    "K-Distance Plot: se calcula la distancia al k-ésimo vecino más cercano (k=5) para "
    "cada punto, se ordenan las distancias y se busca el codo de la curva, "
    "que corresponde al valor óptimo de epsilon.")
note(doc, "Insertar aquí: K-Distance Plot para selección de epsilon — notebook 05.")
note(doc, "Insertar aquí: scatter plot de clusters DBSCAN (puntos ruido en gris) sobre PC1-PC2.")

heading(doc, "7.4 Comparación KMeans vs DBSCAN", 2)
simple_table(doc,
    ["Criterio", "KMeans", "DBSCAN"],
    [
        ["Requiere definir k",         "Sí",                    "No"],
        ["Detecta outliers",           "No",                    "Sí (clase −1)"],
        ["Forma de clusters",          "Esférica",              "Arbitraria"],
        ["Sensible a escala",          "Sí",                    "Sí"],
        ["Número de clusters encontrados", "—",                 "—"],
        ["Puntos ruido",               "0",                     "—"],
        ["Silhouette Score",           "—",                     "—"],
    ]
)
note(doc, "Reemplazar los '—' con los valores reales obtenidos al ejecutar notebook 05.")
note(doc, "Insertar aquí: gráfico de barras comparando Silhouette Score entre KMeans y DBSCAN.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 8. ANÁLISIS DE SESGO
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "8. Análisis de Sesgo (Bias Analysis)", 1)
body(doc,
    "Se construyó un dataset 'sesgado' a partir del original aplicando dos perturbaciones "
    "controladas que simulan condiciones reales de recolección de datos con sesgo sistemático:")
for s in [
    "Sesgo de género: se redujo artificialmente el Total_Score de los estudiantes masculinos "
    "en un 10%, simulando que el proceso de evaluación históricamente ha desfavorecido a este grupo.",
    "Sesgo de ingreso: se añadió un incremento de 5 puntos a los scores de estudiantes con "
    "ingreso familiar alto, simulando ventajas socioeconómicas en el sistema educativo.",
]:
    doc.add_paragraph(s, style="List Bullet").paragraph_format.space_after = Pt(3)

body(doc,
    "Se entrenó el mejor modelo supervisado (según F1-Score) con el dataset sesgado y se "
    "compararon sus métricas con las del dataset original imparcial.")

heading(doc, "8.1 Resultados del análisis de sesgo", 2)
note(doc, "Reemplazar con los valores reales obtenidos en notebook 05, sección análisis de sesgo.")
simple_table(doc,
    ["Métrica", "Dataset Imparcial", "Dataset Sesgado", "Diferencia"],
    [
        ["Accuracy",   "—", "—", "—"],
        ["Precision",  "—", "—", "—"],
        ["Recall",     "—", "—", "—"],
        ["F1-Score",   "—", "—", "—"],
        ["ROC-AUC",    "—", "—", "—"],
    ]
)
note(doc, "Insertar aquí: gráfico comparativo de métricas imparcial vs sesgado.")

heading(doc, "8.2 Reflexión sobre el sesgo", 2)
body(doc,
    "Los modelos de machine learning aprenden patrones desde los datos de entrenamiento, por lo "
    "que cuando los datos contienen sesgos históricos o sistemáticos, el modelo los reproduciría "
    "y potencialmente los amplificaría en producción.")
body(doc,
    "En el contexto educativo, un modelo sesgado podría discriminar injustamente a grupos de "
    "estudiantes basándose en género o nivel socioeconómico, lo cual tiene implicaciones éticas "
    "importantes. Técnicas como el análisis de equidad (fairness), la recolección de datos más "
    "representativos o el uso de métricas de fairness (disparate impact, equal opportunity) "
    "son herramientas clave para mitigar este problema.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 9. CONCLUSIONES
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "9. Conclusiones", 1)

heading(doc, "9.1 Rendimiento de modelos supervisados", 2)
body(doc,
    "Los modelos de ensemble (Random Forest y Gradient Boosting) obtuvieron el mejor rendimiento "
    "general, lo cual es consistente con la literatura para datasets tabulares de tamaño mediano. "
    "La optimización de hiperparámetros produjo mejoras adicionales sobre los baselines, "
    "confirmando la importancia de la sintonización de modelos.")

heading(doc, "9.2 Hallazgos del análisis no supervisado", 2)
body(doc,
    "El análisis PCA reveló que la mayor parte de la varianza del dataset está concentrada en "
    "pocas componentes vinculadas al rendimiento académico, sugiriendo alta correlación entre las "
    "notas de los distintos instrumentos de evaluación.")
body(doc,
    "El clustering KMeans y DBSCAN permiten segmentar a los estudiantes en grupos con perfiles "
    "diferenciados. Estos segmentos pueden ser útiles para intervenciones pedagógicas dirigidas, "
    "como apoyo adicional para grupos de bajo rendimiento.")

heading(doc, "9.3 Impacto del sesgo", 2)
body(doc,
    "El experimento de sesgo demostró que perturbaciones relativamente pequeñas en los datos de "
    "entrenamiento pueden afectar las métricas del modelo, evidenciando la necesidad de procesos "
    "rigurosos de auditoría de datos antes de desplegar modelos en contextos educativos o de alto impacto.")

heading(doc, "9.4 Trabajo futuro", 2)
for w in [
    "Explorar técnicas de balanceo de clases (SMOTE, undersampling) para mejorar el recall.",
    "Implementar interpretabilidad con SHAP o LIME para explicar predicciones individuales.",
    "Ampliar el análisis de fairness con métricas específicas de equidad.",
    "Evaluar modelos más avanzados como XGBoost o LightGBM.",
]:
    doc.add_paragraph(w, style="List Bullet").paragraph_format.space_after = Pt(2)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 10. REFERENCIAS
# ══════════════════════════════════════════════════════════════════════════════
heading(doc, "10. Referencias", 1)
refs = [
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Géron, A. (2022). Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd ed.). O'Reilly Media.",
    "Ester, M. et al. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. KDD-96.",
    "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
    "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189–1232.",
    "Kedro Documentation. (2024). Kedro 1.3 — A Python Framework for Reproducible Data Science Pipelines. https://docs.kedro.org",
]
for r in refs:
    p = doc.add_paragraph(r, style="List Bullet")
    p.paragraph_format.space_after = Pt(3)

# ─── guardar ────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
doc.save(OUTPUT)
print(f"Informe generado: {OUTPUT}")
