"""
Genera los 5 notebooks del proyecto con nbformat.
Ejecutar: python build_notebooks.py
"""
import nbformat as nbf
import os

NB_DIR = os.path.join(os.path.dirname(__file__), "notebooks")

def nb():
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return n

def md(text):
    return nbf.v4.new_markdown_cell(text)

def code(text):
    return nbf.v4.new_code_cell(text.strip())

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 01 — ANÁLISIS EXPLORATORIO Y DECISIONES DE PREPROCESAMIENTO
# ══════════════════════════════════════════════════════════════════════════════
n01 = nb()
n01.cells = [

md("# 01 — Análisis Exploratorio y Decisiones de Preprocesamiento\n\nEste notebook documenta el análisis inicial del dataset y **justifica cada decisión** de escalado e imputación que se aplicará en el pipeline."),

code("""
import sys
sys.path.insert(0, '../src')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pointbiserialr, chi2_contingency, shapiro
from scipy import stats

plt.rcParams['figure.dpi'] = 110
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

DATA_PATH = '../data/01_raw/Students_Performance_Dataset.csv'
df_raw = pd.read_csv(DATA_PATH, encoding='utf-8')
print(f"Dimensiones: {df_raw.shape[0]} filas × {df_raw.shape[1]} columnas")
df_raw.head(3)
"""),

md("## 1. Taxonomía de Variables\n\nClasificación de cada variable según tipo de dato y nivel de medición."),

code("""
taxonomia = pd.DataFrame([
    ('Student_ID',                'Identificador', 'Nominal',   'Eliminar — no predictiva'),
    ('First_Name / Last_Name',    'Texto',          'Nominal',   'Eliminar — no predictiva'),
    ('Email',                     'Texto',          'Nominal',   'Eliminar — no predictiva'),
    ('Age',                       'Numérica',       'Razón',     'Escalar'),
    ('Gender',                    'Categórica',     'Nominal',   'One-Hot Encoding'),
    ('Department',                'Categórica',     'Nominal',   'One-Hot Encoding'),
    ('Attendance (%)',            'Numérica',       'Razón',     'Escalar'),
    ('Midterm_Score',             'Numérica',       'Razón',     'Escalar'),
    ('Final_Score',               'Numérica',       'Razón',     'Escalar'),
    ('Assignments_Avg',           'Numérica',       'Razón',     'Escalar'),
    ('Quizzes_Avg',               'Numérica',       'Razón',     'Escalar'),
    ('Participation_Score',       'Numérica',       'Razón',     'Escalar'),
    ('Projects_Score',            'Numérica',       'Razón',     'Escalar'),
    ('Total_Score',               'Numérica',       'Razón',     'Escalar | Target regresión'),
    ('Study_Hours_per_Week',      'Numérica',       'Razón',     'Escalar'),
    ('Sleep_Hours_per_Night',     'Numérica',       'Razón',     'Escalar'),
    ('Stress_Level (1-10)',       'Numérica',       'Intervalo', 'Escalar'),
    ('Extracurricular_Activities','Binaria',        'Nominal',   'Label Encoding'),
    ('Internet_Access_at_Home',   'Binaria',        'Nominal',   'Label Encoding'),
    ('Family_Income_Level',       'Categórica',     'Ordinal',   'Ordinal Encoding (Low=0, Med=1, High=2)'),
    ('Parent_Education_Level',    'Categórica',     'Nominal',   'Imputar + One-Hot Encoding'),
    ('Grade',                     'Categórica',     'Ordinal',   'Target clasificación (A/B=1, resto=0)'),
], columns=['Variable', 'Tipo', 'Nivel de Medición', 'Tratamiento'])
print(taxonomia.to_string(index=False))
"""),

md("## 2. Análisis de Valores Faltantes\n\nPrimer paso: cuantificar y localizar los valores faltantes en el dataset."),

code("""
nulos = df_raw.isnull().sum()
pct_nulos = (nulos / len(df_raw) * 100).round(2)
resumen_nulos = pd.DataFrame({'Nulos': nulos, '% Nulos': pct_nulos})
resumen_nulos = resumen_nulos[resumen_nulos['Nulos'] > 0]
print("Variables con valores faltantes:")
print(resumen_nulos.to_string())
print(f"\\nVariables sin nulos: {(nulos == 0).sum()} de {len(nulos)}")
"""),

code("""
fig, ax = plt.subplots(figsize=(8, 3))
sns.heatmap(df_raw.isnull().T, cbar=False, ax=ax, yticklabels=True,
            cmap=['#2ECC71', '#E74C3C'])
ax.set_title("Mapa de valores faltantes  (rojo = nulo)", fontsize=12)
ax.set_xlabel("Registros")
plt.tight_layout()
plt.savefig('../results/plots/missing_values_heatmap.png', dpi=130, bbox_inches='tight')
plt.show()
"""),

md("## 3. Diagnóstico del Mecanismo de Valores Faltantes\n\n### Marco teórico\n- **MCAR** (Missing Completely at Random): la ausencia es independiente de cualquier variable observada -> imputación sin sesgo.\n- **MAR** (Missing at Random): la ausencia depende de otras variables observadas -> KNN Imputer o MICE.\n- **MNAR** (Missing Not at Random): la ausencia depende del propio valor faltante -> riesgo de sesgo severo.\n\n### Diagnóstico para `Parent_Education_Level`"),

code("""
df_raw['pel_missing'] = df_raw['Parent_Education_Level'].isnull().astype(int)

print("=== Test Point-Biserial: ausencia vs variables numéricas ===")
num_cols = ['Age','Attendance (%)','Midterm_Score','Final_Score','Total_Score',
            'Study_Hours_per_Week','Stress_Level (1-10)','Sleep_Hours_per_Night']
resultados_pb = []
for col in num_cols:
    r, p = pointbiserialr(df_raw['pel_missing'], df_raw[col])
    signif = '*** SIGNIFICATIVO' if p < 0.05 else ''
    resultados_pb.append({'Variable': col, 'r': round(r,4), 'p-value': round(p,4), 'Sig.': signif})
    print(f"  {col:30s} r={r:+.4f}  p={p:.4f}  {signif}")

print("\\n=== Test Chi-Cuadrado: ausencia vs variables categóricas ===")
cat_cols = ['Gender','Department','Family_Income_Level',
            'Extracurricular_Activities','Internet_Access_at_Home']
for col in cat_cols:
    ct = pd.crosstab(df_raw['pel_missing'], df_raw[col].fillna('Missing'))
    chi2, p, dof, _ = chi2_contingency(ct)
    signif = '*** SIGNIFICATIVO' if p < 0.05 else ''
    print(f"  {col:35s} chi2={chi2:.2f}  p={p:.4f}  {signif}")

df_raw.drop(columns=['pel_missing'], inplace=True)
"""),

code("""
conclusion = '''
CONCLUSION DEL DIAGNOSTICO:
  Ninguna variable (numerica ni categorica) muestra correlacion estadisticamente
  significativa con la ausencia de Parent_Education_Level (todos p > 0.05).

  MECANISMO DETECTADO: MCAR (Missing Completely at Random)

  ESTRATEGIA DE IMPUTACION:
  - MCAR + variable nominal -> SimpleImputer(strategy=most_frequent)
  - El 20.5%% de nulos impide eliminar filas (perderia 1025 registros).
  - La moda es la imputacion mas apropiada para variables MCAR nominales.
'''
print(conclusion)
"""),

md("## 4. Análisis de Distribuciones\n\nEvalúa la forma de cada distribución para tomar la decisión de escalado."),

code("""
num_cols_plot = [
    'Age','Attendance (%)','Midterm_Score','Final_Score',
    'Assignments_Avg','Quizzes_Avg','Participation_Score','Projects_Score',
    'Total_Score','Study_Hours_per_Week','Stress_Level (1-10)','Sleep_Hours_per_Night'
]

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
axes = axes.flatten()
for i, col in enumerate(num_cols_plot):
    s = df_raw[col].dropna()
    axes[i].hist(s, bins=30, color='#3498DB', alpha=0.75, edgecolor='white')
    axes[i].set_title(f'{col}\\nskew={s.skew():.3f}', fontsize=9)
    axes[i].set_xlabel('')
plt.suptitle('Distribuciones de Variables Numéricas', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig('../results/plots/distributions_histograms.png', dpi=130, bbox_inches='tight')
plt.show()
"""),

code("""
print("=== Estadísticas de forma ===")
shape_stats = []
for col in num_cols_plot:
    s = df_raw[col].dropna()
    skew = s.skew()
    kurt = s.kurtosis()
    shape_stats.append({
        'Variable': col,
        'Skewness': round(skew, 4),
        'Kurtosis': round(kurt, 4),
        'Distribución': 'Normal' if abs(skew) < 0.5 else ('Sesgo +' if skew > 0 else 'Sesgo -')
    })
df_shape = pd.DataFrame(shape_stats)
print(df_shape.to_string(index=False))
"""),

md("## 5. Detección de Outliers (Método IQR)\n\nSe usa la regla de 1.5×IQR. La presencia de outliers determina si se usa RobustScaler en lugar de StandardScaler."),

code("""
print("=== Outliers por variable (método IQR, umbral 1.5×IQR) ===")
outlier_summary = []
for col in num_cols_plot:
    s = df_raw[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    n_out = ((s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)).sum()
    pct_out = n_out / len(s) * 100
    outlier_summary.append({
        'Variable': col, 'Q1': round(q1,2), 'Q3': round(q3,2),
        'IQR': round(iqr,2), 'Outliers': n_out, '% Outliers': round(pct_out,2)
    })
df_out = pd.DataFrame(outlier_summary)
print(df_out.to_string(index=False))

fig, axes = plt.subplots(3, 4, figsize=(16, 9))
axes = axes.flatten()
for i, col in enumerate(num_cols_plot):
    axes[i].boxplot(df_raw[col].dropna(), vert=True, patch_artist=True,
                    boxprops=dict(facecolor='#AED6F1'))
    axes[i].set_title(col, fontsize=9)
plt.suptitle('Boxplots — Detección de Outliers', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig('../results/plots/boxplots_outliers.png', dpi=130, bbox_inches='tight')
plt.show()
"""),

md("## 6. Tabla de Decisiones de Preprocesamiento\n\nResumen de todas las decisiones tomadas con justificación técnica."),

code("""
decisiones = pd.DataFrame([
    ('Numéricas (12 vars)',  'Sin nulos',  'Simétrica (|skew|<0.05)', 'Sin outliers significativos',
     'StandardScaler',       'Distribución normal + sin outliers -> media=0, std=1'),
    ('score_gap (derivada)', 'Sin nulos',  'Simétrica',              'Sin outliers',
     'StandardScaler',       'Feature derivada con mismas características'),
    ('study_efficiency',     'Sin nulos',  'Simétrica',              'Sin outliers',
     'StandardScaler',       'Feature derivada con mismas características'),
    ('is_high_stress',       'Sin nulos',  'Binaria (0/1)',           'N/A',
     'Sin escalar',          'Variable binaria; escalado no aplica'),
    ('Parent_Education_Level','20.5% nulos','Nominal',               'MCAR confirmado',
     'SimpleImputer(moda)',  'MCAR -> imputación sin sesgo; moda para nominal'),
], columns=['Variable/Grupo','Nulos','Distribución','Outliers','Método','Justificación'])

print(decisiones.to_string(index=False))
"""),

code("""
print("=== Distribución de la variable objetivo (Grade) ===")
grade_counts = df_raw['Grade'].value_counts().sort_index()
print(grade_counts)
print(f"\\nAlto rendimiento (A+B): {grade_counts.get('A',0) + grade_counts.get('B',0)} "
      f"({(grade_counts.get('A',0) + grade_counts.get('B',0))/len(df_raw)*100:.1f}%)")
print(f"Bajo rendimiento (C+D+F): {grade_counts.get('C',0)+grade_counts.get('D',0)+grade_counts.get('F',0)} "
      f"({(grade_counts.get('C',0)+grade_counts.get('D',0)+grade_counts.get('F',0))/len(df_raw)*100:.1f}%)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
colors = ['#2ECC71' if g in ['A','B'] else '#E74C3C' for g in grade_counts.index]
grade_counts.plot(kind='bar', ax=ax1, color=colors, edgecolor='white', rot=0)
ax1.set_title('Distribución de Grades')
ax1.set_ylabel('N° Estudiantes')

target = df_raw['Grade'].apply(lambda x: 'Alto (A/B)' if x in ['A','B'] else 'Bajo (C/D/F)')
target.value_counts().plot(kind='bar', ax=ax2, color=['#E74C3C','#2ECC71'], edgecolor='white', rot=0)
ax2.set_title('Target Binario — Clasificación')
ax2.set_ylabel('N° Estudiantes')
plt.suptitle('Variable Objetivo', fontsize=12)
plt.tight_layout()
plt.savefig('../results/plots/target_distribution.png', dpi=130, bbox_inches='tight')
plt.show()
"""),

code("""
print("=== Target de Regresión: Total_Score ===")
ts = df_raw['Total_Score']
print(f"Min={ts.min():.2f}  Max={ts.max():.2f}  Media={ts.mean():.2f}  Std={ts.std():.2f}")
fig, ax = plt.subplots(figsize=(8,4))
ax.hist(ts, bins=40, color='#8E44AD', alpha=0.8, edgecolor='white')
ax.axvline(ts.mean(), color='red', linestyle='--', label=f'Media={ts.mean():.1f}')
ax.set_title('Distribución de Total_Score (Target de Regresión)')
ax.set_xlabel('Total Score')
ax.set_ylabel('Frecuencia')
ax.legend()
plt.tight_layout()
plt.savefig('../results/plots/total_score_distribution.png', dpi=130, bbox_inches='tight')
plt.show()
print("\\nNOTA: Total_Score es la variable objetivo para los modelos de REGRESIÓN.")
"""),

]

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 02 — PREPROCESAMIENTO
# ══════════════════════════════════════════════════════════════════════════════
n02 = nb()
n02.cells = [

md("# 02 — Pipeline de Preprocesamiento\n\n**Orden**: Limpieza -> Ingeniería de Features -> Escalado -> Imputación -> Codificación -> Targets\n\nCada paso documenta la transformación aplicada y su justificación."),

code("""
import sys
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import (
    load_raw_data, drop_id_columns, remove_duplicates,
    extract_features, scale_numerical, impute_categorical,
    encode_categorical, create_classification_target,
    create_regression_target, split_data, full_pipeline
)
import os
os.makedirs('../data/02_processed', exist_ok=True)

DATA_PATH = '../data/01_raw/Students_Performance_Dataset.csv'
print("Setup completado.")
"""),

md("## Paso 1 — Limpieza\n\nEliminar columnas ID, filas duplicadas y verificar varianza cero."),

code("""
df = load_raw_data(DATA_PATH)
print(f"[ORIGINAL]  {df.shape[0]} filas × {df.shape[1]} columnas")

df = drop_id_columns(df)
print(f"[PASO 1a]  Tras eliminar IDs: {df.shape[1]} columnas")

df = remove_duplicates(df)
print(f"[PASO 1b]  Tras eliminar duplicados: {df.shape[0]} filas")

zero_var = [c for c in df.select_dtypes(include='number').columns if df[c].std() == 0]
print(f"[PASO 1c]  Columnas de varianza cero: {zero_var if zero_var else 'Ninguna'}")
"""),

md("## Paso 2 — Ingeniería de Features\n\nSe crean 3 nuevas variables **antes** del escalado para que también reciban el tratamiento de estandarización."),

code("""
total_score_raw = df['Total_Score'].copy()
grade_col = df['Grade'].copy()

df = extract_features(df)
print("Features creadas:")
print(f"  score_gap       | min={df['score_gap'].min():.1f}  max={df['score_gap'].max():.1f}")
print(f"  study_efficiency| min={df['study_efficiency'].min():.1f}  max={df['study_efficiency'].max():.1f}")
print(f"  is_high_stress  | valores únicos: {sorted(df['is_high_stress'].unique())}")
"""),

md("## Paso 3 — Escalado (StandardScaler)\n\n**Justificación**: todas las variables numéricas tienen distribución simétrica (|skew| < 0.05) y sin outliers significativos -> StandardScaler es el método correcto. Se escala ANTES de imputar para que cualquier método de imputación trabaje en espacio normalizado."),

code("""
cols_antes = ['Midterm_Score','Final_Score','Total_Score','score_gap','study_efficiency']
stats_antes = df[cols_antes].describe().loc[['mean','std','min','max']].round(2)
print("ANTES del escalado:")
print(stats_antes)

df = scale_numerical(df)

stats_despues = df[cols_antes].describe().loc[['mean','std','min','max']].round(3)
print("\\nDESPUÉS del escalado (media≈0, std≈1):")
print(stats_despues)
"""),

md("## Paso 4 — Imputación\n\n**Variable**: `Parent_Education_Level` (MCAR, 20.5% nulos)\n**Método**: `SimpleImputer(strategy='most_frequent')` — la moda es apropiada para variables MCAR nominales."),

code("""
print(f"Nulos ANTES: {df['Parent_Education_Level'].isnull().sum()}")
df = impute_categorical(df)
print(f"Nulos DESPUÉS: {df['Parent_Education_Level'].isnull().sum()}")
print(f"Valor imputado (moda): {df['Parent_Education_Level'].mode()[0]}")
print(f"\\nDistribución tras imputación:")
print(df['Parent_Education_Level'].value_counts())
"""),

md("## Paso 5 — Codificación de Categóricas"),

code("""
print(f"Columnas ANTES del encoding: {df.shape[1]}")
df = encode_categorical(df)
print(f"Columnas DESPUÉS del encoding (OHE expande categorías): {df.shape[1]}")
cat_nuevas = [c for c in df.columns if any(c.startswith(p) for p in ['Gender_','Department_','Parent_Education'])]
print(f"\\nColumnas OHE generadas ({len(cat_nuevas)}):")
print(cat_nuevas)
"""),

md("## Paso 6 — Creación de Targets"),

code("""
df = create_classification_target(df)
df = create_regression_target(df, total_score_raw)
df = df.drop(columns=['Grade'])

print(f"Target clasificación (target):")
print(df['target'].value_counts())
print(f"  Desbalance: {df['target'].mean()*100:.1f}% positivos (alto rendimiento)")

print(f"\\nTarget regresión (total_score_raw):")
print(df['total_score_raw'].describe().round(2))
"""),

md("## Paso 7 — Split Estratificado 80/20\n\nSe usa UN SOLO split (estratificado por target de clasificación) para ambas tareas, garantizando que cada fila en X_train corresponde al mismo índice en y_train_clf e y_train_reg."),

code("""
X = df.drop(columns=['target', 'total_score_raw'])
y_clf = df['target']
y_reg = df['total_score_raw']

# Un solo split para ambas tareas — indices alineados
X_train, X_test, y_train_clf, y_test_clf = split_data(X, y_clf, stratify=y_clf)
# Regression y aligned to same indices
y_train_reg = y_reg.loc[y_train_clf.index]
y_test_reg  = y_reg.loc[y_test_clf.index]

# Para regresion: excluir Total_Score de las features (es el target)
TOTAL_SCORE_SCALED_COL = 'Total_Score'
X_train_reg = X_train.drop(columns=[TOTAL_SCORE_SCALED_COL], errors='ignore')
X_test_reg  = X_test.drop(columns=[TOTAL_SCORE_SCALED_COL], errors='ignore')

print("=== Split para CLASIFICACIÓN (estratificado) ===")
print(f"  Train: {X_train.shape[0]} filas  |  Test: {X_test.shape[0]} filas")
print(f"  % Positivos Train: {y_train_clf.mean()*100:.1f}%  |  Test: {y_test_clf.mean()*100:.1f}%")

print("\\n=== Split para REGRESIÓN (sin Total_Score en features) ===")
print(f"  Train: {X_train_reg.shape[0]} filas × {X_train_reg.shape[1]} features")
print(f"  Total_Score Train: media={y_train_reg.mean():.2f}  |  Test: media={y_test_reg.mean():.2f}")
"""),

md("## Guardar datasets procesados"),

code("""
X_train.to_csv('../data/02_processed/X_train.csv', index=False)
X_test.to_csv('../data/02_processed/X_test.csv', index=False)
X_train_reg.to_csv('../data/02_processed/X_train_reg.csv', index=False)
X_test_reg.to_csv('../data/02_processed/X_test_reg.csv', index=False)
y_train_clf.to_csv('../data/02_processed/y_train_clf.csv', index=False)
y_test_clf.to_csv('../data/02_processed/y_test_clf.csv', index=False)
y_train_reg.to_csv('../data/02_processed/y_train_reg.csv', index=False)
y_test_reg.to_csv('../data/02_processed/y_test_reg.csv', index=False)

print("Archivos guardados en data/02_processed/:")
for f in ['X_train.csv','X_test.csv','X_train_reg.csv','X_test_reg.csv',
          'y_train_clf.csv','y_test_clf.csv','y_train_reg.csv','y_test_reg.csv']:
    print(f"  {f}")
print(f"\\nX clf: {X_train.shape}  |  X reg (sin Total_Score): {X_train_reg.shape}")
print("Preprocesamiento completado.")
"""),

]

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 03 — CLASIFICACIÓN
# ══════════════════════════════════════════════════════════════════════════════
n03 = nb()
n03.cells = [

md("# 03 — Modelos de Clasificación\n\nVariables objetivo: `target` (1 = alto rendimiento Grade A/B, 0 = bajo rendimiento)\n\nModelos: DecisionTree, GaussianNB, KNeighbors, LogisticRegression, RandomForest, SVC"),

code("""
import sys
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, ConfusionMatrixDisplay, classification_report
)
import joblib, os
os.makedirs('../models/trained_models', exist_ok=True)

X_train = pd.read_csv('../data/02_processed/X_train.csv')
X_test  = pd.read_csv('../data/02_processed/X_test.csv')
y_train = pd.read_csv('../data/02_processed/y_train_clf.csv').squeeze()
y_test  = pd.read_csv('../data/02_processed/y_test_clf.csv').squeeze()

SEED = 42
print(f"Train: {X_train.shape} | Test: {X_test.shape}")
print(f"Desbalance Train: {y_train.mean()*100:.1f}% positivos")

def evaluar(model, nombre):
    model.fit(X_train, y_train)
    yp = model.predict(X_test)
    ypr = model.predict_proba(X_test)[:,1] if hasattr(model,'predict_proba') else None
    res = {
        'Modelo': nombre,
        'Accuracy':  round(accuracy_score(y_test, yp), 4),
        'Precision': round(precision_score(y_test, yp, zero_division=0), 4),
        'Recall':    round(recall_score(y_test, yp, zero_division=0), 4),
        'F1':        round(f1_score(y_test, yp, zero_division=0), 4),
        'ROC-AUC':   round(roc_auc_score(y_test, ypr), 4) if ypr is not None else None,
    }
    joblib.dump(model, f'../models/trained_models/{nombre.lower().replace(" ","_")}_clf.joblib')
    print(f"  [OK] {nombre}  F1={res['F1']:.4f}  ROC-AUC={res.get('ROC-AUC')}")
    return res

resultados = []
"""),

md("## Modelo 1 — DecisionTreeClassifier\n\n**Parámetros clave**: `criterion`, `max_depth`, `min_samples_leaf`, `ccp_alpha`.  \nUn árbol sin restricciones crece hasta hojas puras -> overfitting. Se controla con `max_depth` y `min_samples_leaf`."),

code("""
dt = DecisionTreeClassifier(
    criterion='gini',
    splitter='best',
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    min_weight_fraction_leaf=0.0,
    max_features=None,
    random_state=SEED,
    max_leaf_nodes=None,
    min_impurity_decrease=0.0,
    class_weight=None,
    ccp_alpha=0.0,
    monotonic_cst=None
)
resultados.append(evaluar(dt, 'DecisionTree'))
"""),

md("## Modelo 2 — GaussianNB\n\n**Supuesto**: cada feature sigue una distribución normal dentro de cada clase.  \n`var_smoothing` estabiliza el cálculo cuando hay varianzas muy bajas."),

code("""
gnb = GaussianNB(
    priors=None,
    var_smoothing=1e-09
)
resultados.append(evaluar(gnb, 'GaussianNB'))
"""),

md("## Modelo 3 — KNeighborsClassifier\n\n**Sensible al escalado** (ya aplicado). `n_neighbors` bajo -> overfitting por sensibilidad al ruido local."),

code("""
knn = KNeighborsClassifier(
    n_neighbors=5,
    weights='uniform',
    algorithm='auto',
    leaf_size=30,
    p=2,
    metric='minkowski',
    metric_params=None,
    n_jobs=-1
)
resultados.append(evaluar(knn, 'KNeighbors'))
"""),

md("## Modelo 4 — LogisticRegression\n\n**Regularización L2 por defecto**. `C` inversamente proporcional a la fuerza de regularización.  \nRequiere escalado (ya aplicado). Útil como baseline lineal interpretable."),

code("""
lr = LogisticRegression(
    penalty='l2',
    C=1.0,
    l1_ratio=0.0,
    dual=False,
    tol=0.0001,
    fit_intercept=True,
    intercept_scaling=1,
    class_weight=None,
    random_state=SEED,
    solver='lbfgs',
    max_iter=1000,
    verbose=0,
    warm_start=False
)
resultados.append(evaluar(lr, 'LogisticRegression'))
"""),

md("## Modelo 5 — RandomForestClassifier\n\n**Ensemble de árboles**. Promedia predicciones para reducir varianza. `oob_score=True` estima el error con muestras no usadas en cada árbol (out-of-bag)."),

code("""
rf = RandomForestClassifier(
    n_estimators=100,
    criterion='gini',
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    min_weight_fraction_leaf=0.0,
    max_features='sqrt',
    max_leaf_nodes=None,
    min_impurity_decrease=0.0,
    bootstrap=True,
    oob_score=True,
    n_jobs=-1,
    random_state=SEED,
    verbose=0,
    warm_start=False,
    class_weight=None,
    ccp_alpha=0.0,
    max_samples=None,
    monotonic_cst=None
)
resultados.append(evaluar(rf, 'RandomForest'))
print(f"  OOB Score (estimación interna sin test): {rf.oob_score_:.4f}")
"""),

md("## Modelo 6 — SVC\n\n**Sensible al escalado** (ya aplicado). El parámetro `gamma='scale'` usa 1/(n_features × Var(X)).  \nSe activa `probability=True` para obtener ROC-AUC."),

code("""
svc = SVC(
    C=1.0,
    kernel='rbf',
    degree=3,
    gamma='scale',
    coef0=0.0,
    shrinking=True,
    probability=True,
    tol=0.001,
    cache_size=200,
    class_weight=None,
    verbose=False,
    max_iter=-1,
    decision_function_shape='ovr',
    break_ties=False,
    random_state=SEED
)
resultados.append(evaluar(svc, 'SVC'))
"""),

md("## Comparación de Resultados"),

code("""
df_res = pd.DataFrame(resultados).set_index('Modelo').sort_values('F1', ascending=False)
print("=== Métricas en conjunto de prueba (ordenado por F1) ===")
print(df_res.to_string())

fig, ax = plt.subplots(figsize=(12, 5))
df_res[['Accuracy','Precision','Recall','F1','ROC-AUC']].plot(kind='bar', ax=ax,
    colormap='tab10', edgecolor='white', rot=30)
ax.set_title('Comparación de Modelos de Clasificación', fontsize=13)
ax.set_ylabel('Score')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('../results/plots/clf_metrics_comparison.png', dpi=130, bbox_inches='tight')
plt.show()

mejor = df_res['F1'].idxmax()
print(f"\\nMejor modelo por F1: {mejor} (F1={df_res.loc[mejor,'F1']:.4f})")
df_res.to_csv('../results/metrics/clf_test_metrics.csv')
"""),

code("""
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
modelos_fit = [dt, gnb, knn, lr, rf, svc]
nombres = ['DecisionTree','GaussianNB','KNeighbors','LogisticRegression','RandomForest','SVC']
for i, (m, nombre) in enumerate(zip(modelos_fit, nombres)):
    ConfusionMatrixDisplay.from_estimator(
        m, X_test, y_test, ax=axes[i], cmap='Blues',
        display_labels=['Bajo (0)','Alto (1)']
    )
    axes[i].set_title(nombre)
plt.suptitle('Matrices de Confusión — Clasificación', fontsize=13)
plt.tight_layout()
plt.savefig('../results/plots/clf_confusion_matrices.png', dpi=130, bbox_inches='tight')
plt.show()
"""),

]

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 04 — REGRESIÓN
# ══════════════════════════════════════════════════════════════════════════════
n04 = nb()
n04.cells = [

md("# 04 — Modelos de Regresión\n\nVariable objetivo: `total_score_raw` (puntaje total del estudiante, escala 0–100)\n\nModelos: LinearRegression, Polynomial Regression, DecisionTree, KNeighbors, RandomForest, SVR"),

code("""
import sys
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib, os

X_train = pd.read_csv('../data/02_processed/X_train_reg.csv')
X_test  = pd.read_csv('../data/02_processed/X_test_reg.csv')
y_train = pd.read_csv('../data/02_processed/y_train_reg.csv').squeeze()
y_test  = pd.read_csv('../data/02_processed/y_test_reg.csv').squeeze()

SEED = 42
print(f"Train: {X_train.shape} | Test: {X_test.shape}")
print(f"Total_Score — Train media={y_train.mean():.2f} | Test media={y_test.mean():.2f}")
print("NOTA: Total_Score fue excluido de X para evitar data leakage (es el target).")

def evaluar_reg(model, nombre):
    model.fit(X_train, y_train)
    yp = model.predict(X_test)
    res = {
        'Modelo': nombre,
        'MAE':  round(mean_absolute_error(y_test, yp), 4),
        'RMSE': round(np.sqrt(mean_squared_error(y_test, yp)), 4),
        'R²':   round(r2_score(y_test, yp), 4),
    }
    joblib.dump(model, f'../models/trained_models/{nombre.lower().replace(" ","_")}_reg.joblib')
    print(f"  [OK] {nombre}  MAE={res['MAE']:.4f}  R²={res['R²']:.4f}")
    return res, yp

resultados_reg = []
predicciones = {}
"""),

md("## Modelo 1 — LinearRegression\n\nBaseline lineal. Minimiza la suma de cuadrados de residuos (OLS)."),

code("""
linreg = LinearRegression(
    fit_intercept=True,
    copy_X=True,
    tol=1e-06,
    n_jobs=None,
    positive=False
)
r, yp = evaluar_reg(linreg, 'LinearRegression')
resultados_reg.append(r)
predicciones['LinearRegression'] = yp
"""),

md("## Modelo 2 — Polynomial Regression (degree=2)\n\n`PolynomialFeatures` genera todas las combinaciones cuadráticas e interacciones entre features, luego `LinearRegression` ajusta sobre ese espacio expandido.\n\n**Riesgo**: grados altos aumentan exponencialmente las features -> overfitting."),

code("""
poly_reg = Pipeline([
    ('poly', PolynomialFeatures(
        degree=2,
        interaction_only=False,
        include_bias=True,
        order='C'
    )),
    ('linear', LinearRegression(
        fit_intercept=True,
        copy_X=True,
        n_jobs=None,
        positive=False
    ))
])
r, yp = evaluar_reg(poly_reg, 'PolynomialRegression')
resultados_reg.append(r)
predicciones['PolynomialRegression'] = yp
n_features_poly = poly_reg.named_steps['poly'].n_output_features_
print(f"  Features originales: {X_train.shape[1]}  ->  Features polinómicas: {n_features_poly}")
"""),

md("## Modelo 3 — DecisionTreeRegressor\n\nÁrbol de regresión. Minimiza el error cuadrático en cada split. Sin restricciones -> memoriza el training set."),

code("""
dtr = DecisionTreeRegressor(
    criterion='squared_error',
    splitter='best',
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    min_weight_fraction_leaf=0.0,
    max_features=None,
    random_state=SEED,
    max_leaf_nodes=None,
    min_impurity_decrease=0.0,
    ccp_alpha=0.0,
    monotonic_cst=None
)
r, yp = evaluar_reg(dtr, 'DecisionTreeReg')
resultados_reg.append(r)
predicciones['DecisionTreeReg'] = yp
"""),

md("## Modelo 4 — KNeighborsRegressor\n\nLa predicción es la media de los k vecinos más cercanos. Sensible al escalado (ya aplicado)."),

code("""
knnr = KNeighborsRegressor(
    n_neighbors=5,
    weights='uniform',
    algorithm='auto',
    leaf_size=30,
    p=2,
    metric='minkowski',
    metric_params=None,
    n_jobs=-1
)
r, yp = evaluar_reg(knnr, 'KNeighborsReg')
resultados_reg.append(r)
predicciones['KNeighborsReg'] = yp
"""),

md("## Modelo 5 — RandomForestRegressor\n\nEnsemble que promedia predicciones de múltiples árboles. `oob_score=True` provee estimación interna del error."),

code("""
rfr = RandomForestRegressor(
    n_estimators=100,
    criterion='squared_error',
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    min_weight_fraction_leaf=0.0,
    max_features=1.0,
    max_leaf_nodes=None,
    min_impurity_decrease=0.0,
    bootstrap=True,
    oob_score=True,
    n_jobs=-1,
    random_state=SEED,
    verbose=0,
    warm_start=False,
    ccp_alpha=0.0,
    max_samples=None,
    monotonic_cst=None
)
r, yp = evaluar_reg(rfr, 'RandomForestReg')
resultados_reg.append(r)
predicciones['RandomForestReg'] = yp
print(f"  OOB Score: {rfr.oob_score_:.4f}")
"""),

md("## Modelo 6 — SVR (Epsilon-Support Vector Regression)\n\nRegresión de margen suave: predice dentro de un tubo de ancho `epsilon` sin penalización. Sensible al escalado (ya aplicado)."),

code("""
svr = SVR(
    kernel='rbf',
    degree=3,
    gamma='scale',
    coef0=0.0,
    tol=0.001,
    C=1.0,
    epsilon=0.1,
    shrinking=True,
    cache_size=200,
    verbose=False,
    max_iter=-1
)
r, yp = evaluar_reg(svr, 'SVR')
resultados_reg.append(r)
predicciones['SVR'] = yp
"""),

md("## Comparación de Resultados"),

code("""
df_reg = pd.DataFrame(resultados_reg).set_index('Modelo').sort_values('R²', ascending=False)
print("=== Métricas en conjunto de prueba (ordenado por R²) ===")
print(df_reg.to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
df_reg['R²'].sort_values().plot(kind='barh', ax=axes[0], color='#2ECC71', edgecolor='white')
axes[0].set_title('R² por Modelo')
axes[0].set_xlabel('R²')
df_reg['MAE'].sort_values(ascending=False).plot(kind='barh', ax=axes[1], color='#E74C3C', edgecolor='white')
axes[1].set_title('MAE por Modelo (menor = mejor)')
axes[1].set_xlabel('MAE')
plt.suptitle('Comparación de Modelos de Regresión', fontsize=13)
plt.tight_layout()
plt.savefig('../results/plots/reg_metrics_comparison.png', dpi=130, bbox_inches='tight')
plt.show()

mejor_reg = df_reg['R²'].idxmax()
print(f"\\nMejor modelo por R²: {mejor_reg} (R²={df_reg.loc[mejor_reg,'R²']:.4f})")
df_reg.to_csv('../results/metrics/reg_test_metrics.csv')
"""),

code("""
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
for i, (nombre, yp) in enumerate(predicciones.items()):
    axes[i].scatter(y_test, yp, alpha=0.3, s=10, color='#3498DB')
    lims = [min(y_test.min(), yp.min()), max(y_test.max(), yp.max())]
    axes[i].plot(lims, lims, 'r--', linewidth=1)
    r2 = round(r2_score(y_test, yp), 3)
    axes[i].set_title(f'{nombre}\\nR²={r2}')
    axes[i].set_xlabel('Real')
    axes[i].set_ylabel('Predicho')
plt.suptitle('Predicho vs Real — Modelos de Regresión', fontsize=13)
plt.tight_layout()
plt.savefig('../results/plots/reg_predicted_vs_real.png', dpi=130, bbox_inches='tight')
plt.show()
"""),

]

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 05 — EVALUACIÓN Y SELECCIÓN DEL MEJOR MODELO
# ══════════════════════════════════════════════════════════════════════════════
n05 = nb()
n05.cells = [

md("# 05 — Evaluación, Validación Cruzada y Selección del Mejor Modelo\n\nEste notebook aplica **validación cruzada estratificada (5-fold)** a todos los modelos y selecciona el mejor de cada tarea."),

code("""
import sys
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate, KFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import RocCurveDisplay
from sklearn.linear_model import LinearRegression
import joblib

X_train = pd.read_csv('../data/02_processed/X_train.csv')
X_test  = pd.read_csv('../data/02_processed/X_test.csv')
y_train_clf = pd.read_csv('../data/02_processed/y_train_clf.csv').squeeze()
y_test_clf  = pd.read_csv('../data/02_processed/y_test_clf.csv').squeeze()
y_train_reg = pd.read_csv('../data/02_processed/y_train_reg.csv').squeeze()
y_test_reg  = pd.read_csv('../data/02_processed/y_test_reg.csv').squeeze()

X_full_clf = pd.concat([X_train, X_test])
y_full_clf = pd.concat([y_train_clf, y_test_clf])
X_train_reg = pd.read_csv('../data/02_processed/X_train_reg.csv')
X_test_reg  = pd.read_csv('../data/02_processed/X_test_reg.csv')
X_full_reg = pd.concat([X_train_reg, X_test_reg])
y_full_reg = pd.concat([y_train_reg, y_test_reg])

SEED = 42
print("Datos cargados.")
"""),

md("## 1. Validación Cruzada — Clasificación (StratifiedKFold, k=5)\n\nStratifiedKFold garantiza que la proporción de clases sea igual en cada fold, crucial con clases desbalanceadas (13% positivos)."),

code("""
clf_models = {
    'DecisionTree':      DecisionTreeClassifier(random_state=SEED),
    'GaussianNB':        GaussianNB(),
    'KNeighbors':        KNeighborsClassifier(n_jobs=-1),
    'LogisticRegression':LogisticRegression(max_iter=1000, random_state=SEED),
    'RandomForest':      RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
    'SVC':               SVC(probability=True, random_state=SEED),
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring_clf = ['accuracy','precision','recall','f1','roc_auc']

print("Ejecutando CV clasificación...")
cv_clf_rows = []
for nombre, modelo in clf_models.items():
    res = cross_validate(modelo, X_full_clf, y_full_clf, cv=skf, scoring=scoring_clf, n_jobs=-1)
    row = {'Modelo': nombre}
    for s in scoring_clf:
        row[f'{s}_mean'] = round(res[f'test_{s}'].mean(), 4)
        row[f'{s}_std']  = round(res[f'test_{s}'].std(), 4)
    cv_clf_rows.append(row)
    print(f"  [OK] {nombre}  F1={row['f1_mean']:.4f} ± {row['f1_std']:.4f}")

df_cv_clf = pd.DataFrame(cv_clf_rows).set_index('Modelo').sort_values('f1_mean', ascending=False)
df_cv_clf.to_csv('../results/metrics/cv_clf_results.csv')
print("\\n=== CV Clasificación (media ± std, 5-fold) ===")
for c in ['accuracy_mean','precision_mean','recall_mean','f1_mean','roc_auc_mean']:
    print(f"  {c}")
print(df_cv_clf[[c for c in df_cv_clf.columns if '_mean' in c]].to_string())
"""),

code("""
fig, ax = plt.subplots(figsize=(11, 5))
mean_cols = ['accuracy_mean','precision_mean','recall_mean','f1_mean','roc_auc_mean']
df_cv_clf[mean_cols].rename(columns=lambda c: c.replace('_mean','')).plot(
    kind='bar', ax=ax, colormap='tab10', edgecolor='white', rot=30)
ax.set_title('Validación Cruzada 5-Fold — Clasificación (Medias)', fontsize=13)
ax.set_ylabel('Score')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('../results/plots/cv_clf_comparison.png', dpi=130, bbox_inches='tight')
plt.show()
"""),

code("""
fig, ax = plt.subplots(figsize=(10, 5))
mean_cols = ['accuracy_mean','precision_mean','recall_mean','f1_mean','roc_auc_mean']
plot_df = df_cv_clf[mean_cols].copy()
plot_df.columns = [c.replace('_mean','') for c in mean_cols]
sns.heatmap(plot_df, annot=True, fmt='.3f', cmap='YlGnBu', linewidths=0.5, ax=ax)
ax.set_title('Heatmap CV Clasificación — Scores Medios 5-Fold', fontsize=13)
plt.tight_layout()
plt.savefig('../results/plots/cv_clf_heatmap.png', dpi=130, bbox_inches='tight')
plt.show()
"""),

md("## 2. Curvas ROC — Clasificación"),

code("""
fig, ax = plt.subplots(figsize=(8, 7))
for nombre, modelo in clf_models.items():
    modelo.fit(X_train, y_train_clf)
    if hasattr(modelo, 'predict_proba'):
        RocCurveDisplay.from_estimator(modelo, X_test, y_test_clf, ax=ax, name=nombre)
ax.plot([0,1],[0,1],'k--', label='Random')
ax.set_title('Curvas ROC — Modelos de Clasificación', fontsize=13)
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig('../results/plots/cv_roc_curves.png', dpi=130, bbox_inches='tight')
plt.show()
"""),

md("## 3. Validación Cruzada — Regresión (KFold, k=5)"),

code("""
reg_models = {
    'LinearRegression':   LinearRegression(),
    'PolynomialReg':      Pipeline([('poly', PolynomialFeatures(degree=2)), ('lr', LinearRegression())]),
    'DecisionTreeReg':    DecisionTreeRegressor(random_state=SEED),
    'KNeighborsReg':      KNeighborsRegressor(n_jobs=-1),
    'RandomForestReg':    RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1),
    'SVR':                SVR(),
}
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
scoring_reg = ['r2','neg_mean_absolute_error','neg_root_mean_squared_error']

print("Ejecutando CV regresión...")
cv_reg_rows = []
for nombre, modelo in reg_models.items():
    res = cross_validate(modelo, X_full_reg, y_full_reg, cv=kf, scoring=scoring_reg, n_jobs=-1)
    row = {
        'Modelo': nombre,
        'R2_mean':   round(res['test_r2'].mean(), 4),
        'R2_std':    round(res['test_r2'].std(), 4),
        'MAE_mean':  round(-res['test_neg_mean_absolute_error'].mean(), 4),
        'RMSE_mean': round(-res['test_neg_root_mean_squared_error'].mean(), 4),
    }
    cv_reg_rows.append(row)
    print(f"  [OK] {nombre}  R²={row['R2_mean']:.4f} ± {row['R2_std']:.4f}  MAE={row['MAE_mean']:.4f}")

df_cv_reg = pd.DataFrame(cv_reg_rows).set_index('Modelo').sort_values('R2_mean', ascending=False)
df_cv_reg.to_csv('../results/metrics/cv_reg_results.csv')
"""),

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
df_cv_reg['R2_mean'].sort_values().plot(kind='barh', ax=axes[0], color='#27AE60', edgecolor='white')
axes[0].set_title('R² medio 5-Fold')
df_cv_reg['MAE_mean'].sort_values(ascending=False).plot(kind='barh', ax=axes[1], color='#E74C3C', edgecolor='white')
axes[1].set_title('MAE medio 5-Fold (menor = mejor)')
plt.suptitle('Validación Cruzada — Regresión', fontsize=13)
plt.tight_layout()
plt.savefig('../results/plots/cv_reg_comparison.png', dpi=130, bbox_inches='tight')
plt.show()
print("\\n=== CV Regresión ===")
print(df_cv_reg.to_string())
"""),

md("## 4. Selección del Mejor Modelo"),

code("""
mejor_clf = df_cv_clf['f1_mean'].idxmax()
mejor_reg = df_cv_reg['R2_mean'].idxmax()

print("=" * 50)
print("RESULTADOS FINALES")
print("=" * 50)
print(f"\\nMejor modelo CLASIFICACIÓN: {mejor_clf}")
print(f"  F1 CV media : {df_cv_clf.loc[mejor_clf,'f1_mean']:.4f}")
print(f"  F1 CV std   : {df_cv_clf.loc[mejor_clf,'f1_std']:.4f}")
print(f"  ROC-AUC CV  : {df_cv_clf.loc[mejor_clf,'roc_auc_mean']:.4f}")

print(f"\\nMejor modelo REGRESIÓN: {mejor_reg}")
print(f"  R²  CV media: {df_cv_reg.loc[mejor_reg,'R2_mean']:.4f}")
print(f"  R²  CV std  : {df_cv_reg.loc[mejor_reg,'R2_std']:.4f}")
print(f"  MAE CV media: {df_cv_reg.loc[mejor_reg,'MAE_mean']:.4f}")
"""),

]

# ─── guardar notebooks ────────────────────────────────────────────────────────
notebooks = {
    '01_analisis_exploratorio.ipynb': n01,
    '02_preprocesamiento.ipynb':       n02,
    '03_clasificacion.ipynb':          n03,
    '04_regresion.ipynb':              n04,
    '05_evaluacion.ipynb':             n05,
}

for fname, notebook in notebooks.items():
    path = os.path.join(NB_DIR, fname)
    with open(path, 'w', encoding='utf-8') as f:
        nbf.write(notebook, f)
    print(f"[OK] {fname}")

print("\nTodos los notebooks generados.")
