"""
Genera los 4 notebooks profesionales del proyecto.
Ejecutar desde la raiz del proyecto:
    .venv\Scripts\python.exe tools\create_notebooks.py
"""
import json
from pathlib import Path

NB_DIR = Path(__file__).parents[1] / "notebooks"
NB_DIR.mkdir(exist_ok=True)


def notebook(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"}
        },
        "cells": cells
    }


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


# ══════════════════════════════════════════════════════════════════════
# NOTEBOOK 1 — EDA + Diagnóstico de Valores Faltantes
# ══════════════════════════════════════════════════════════════════════
nb1 = notebook([
    md("# 01 · Análisis Exploratorio y Diagnóstico de Datos Faltantes\n\n"
       "**Objetivo:** Catalogar variables, diagnosticar mecanismos de datos faltantes "
       "(MCAR/MAR/MNAR) y determinar el método de escalamiento. "
       "Todas las decisiones quedan documentadas aquí.\n\n"
       "**Orden de flujo:** `Limpieza → Normalización/Escalamiento → Imputación`"),

    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
         "import seaborn as sns\nfrom scipy import stats\nfrom scipy.stats import "
         "pointbiserialr, chi2_contingency, normaltest, skew\nimport warnings\n"
         "warnings.filterwarnings('ignore')\n\n"
         "plt.style.use('seaborn-v0_8-whitegrid')\nsns.set_palette('husl')\n"
         "pd.set_option('display.float_format', '{:.4f}'.format)\n\n"
         "df = pd.read_csv('../data/01_raw/Students_Performance_Dataset.csv')\n"
         "print(f'Shape: {df.shape}')"),

    md("## 1. Inventario de Variables y Taxonomía\n\n"
       "Clasificación según tipo de dato, nivel de medición y rol en el modelo."),

    code("taxonomia = pd.DataFrame({\n"
         "    'Variable': df.columns.tolist(),\n"
         "    'Tipo': ['Cualit.','Cualit.','Cualit.','Cualit.','Cualit.','Cuant.',\n"
         "             'Cualit.','Cuant.','Cuant.','Cuant.','Cuant.','Cuant.',\n"
         "             'Cuant.','Cuant.','Cuant.','Cualit.','Cuant.','Cualit.',\n"
         "             'Cualit.','Cualit.','Cualit.','Cuant.','Cuant.'],\n"
         "    'Nivel': ['Nominal','Nominal','Nominal','Nominal','Nominal','Razon',\n"
         "              'Nominal','Razon','Razon','Razon','Razon','Razon',\n"
         "              'Razon','Razon','Razon','Ordinal','Razon','Binario',\n"
         "              'Binario','Ordinal','Ordinal','Intervalo','Razon'],\n"
         "    'Rol': ['ID','ID','ID','ID','Feature','Feature','Feature','Feature',\n"
         "            'Feature','Feature','Feature','Feature','Feature',\n"
         "            'Feature','Derivado/Leakage','Target Clf','Feature',\n"
         "            'Feature','Feature','Feature','Feature','Feature','Feature']\n"
         "})\nprint('=== INVENTARIO DE VARIABLES ===')\ntaxonomia"),

    code("print('=== ESTADÍSTICAS DESCRIPTIVAS ===')\ndf.describe().round(2)"),

    md("## 2. Análisis de Valores Faltantes\n\n### 2.1 Conteo y porcentaje por variable"),

    code("mv = pd.DataFrame({\n"
         "    'Nulos': df.isnull().sum(),\n"
         "    'Porcentaje (%)': (df.isnull().sum() / len(df) * 100).round(2)\n"
         "}).query('Nulos > 0').sort_values('Porcentaje (%)', ascending=False)\n\n"
         "print('=== VARIABLES CON DATOS FALTANTES ===')\nprint(mv.to_string())\n\n"
         "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n"
         "sns.heatmap(df.isnull().T, ax=axes[0], cbar=False, cmap='viridis',\n"
         "            yticklabels=True, xticklabels=False)\n"
         "axes[0].set_title('Mapa de Calor — Valores Faltantes', fontweight='bold')\n"
         "mv['Porcentaje (%)'].plot(kind='bar', ax=axes[1], color='coral', edgecolor='black')\n"
         "axes[1].set_title('Porcentaje de MV por Variable', fontweight='bold')\n"
         "axes[1].set_ylabel('Porcentaje (%)')\n"
         "for i, v in enumerate(mv['Porcentaje (%)']):\n"
         "    axes[1].text(i, v + 0.05, f'{v:.2f}%', ha='center', fontsize=9)\n"
         "plt.tight_layout()\n"
         "plt.savefig('../results/plots/01_missing_values.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()"),

    md("### 2.2 Diagnóstico MCAR / MAR / MNAR\n\n"
       "**Marco teórico:**\n"
       "- **MCAR** *(Missing Completely at Random)*: ausencia independiente de todo. "
       "Tratamiento: eliminación o imputación simple sin sesgo.\n"
       "- **MAR** *(Missing at Random)*: ausencia correlacionada con otras variables observadas. "
       "Tratamiento: KNN o MICE son efectivos.\n"
       "- **MNAR** *(Missing Not at Random)*: ausencia causada por el propio valor faltante. "
       "Riesgo de sesgo sistémico.\n\n"
       "**Metodología:** se crea un indicador binario de ausencia y se calcula la "
       "correlación punto-biserial con todas las variables numéricas. "
       "Correlación significativa (|r|>0.1, p<0.05) → MAR."),

    code("num_cols = df.select_dtypes(include=[np.number]).columns.tolist()\n"
         "cols_mv = mv.index.tolist()\ndiagnostico = {}\n\n"
         "print('=' * 70)\nprint('DIAGNÓSTICO DE MECANISMO DE DATOS FALTANTES')\nprint('=' * 70)\n\n"
         "for col_mv in cols_mv:\n"
         "    indicador = df[col_mv].isnull().astype(int)\n"
         "    corrs = {}\n"
         "    for nc in num_cols:\n"
         "        if nc != col_mv and df[nc].isnull().sum() == 0:\n"
         "            try:\n"
         "                r, p = pointbiserialr(indicador, df[nc])\n"
         "                if abs(r) > 0.1 and p < 0.05:\n"
         "                    corrs[nc] = (round(r, 3), round(p, 5))\n"
         "            except: pass\n\n"
         "    tipo = df[col_mv].dtype\n"
         "    pct  = mv.loc[col_mv, 'Porcentaje (%)']\n"
         "    print(f'\\n Variable: {col_mv}  |  Tipo: {tipo}  |  MV: {pct:.2f}%')\n"
         "    if corrs:\n"
         "        print(f'   Correlaciones significativas: {corrs}')\n"
         "        print(f'   → DIAGNÓSTICO: MAR')\n"
         "        print(f'   → La ausencia se explica por otras variables observadas.')\n"
         "        mecanismo = 'MAR'\n"
         "    else:\n"
         "        print(f'   Sin correlaciones significativas detectadas.')\n"
         "        print(f'   → DIAGNÓSTICO: MCAR (probable)')\n"
         "        mecanismo = 'MCAR'\n"
         "    \n"
         "    if tipo == object:\n"
         "        metodo = \"Categoría 'Unknown' (preserva información de ausencia)\"\n"
         "    else:\n"
         "        metodo = 'KNN Imputer k=5 — aplicar DESPUÉS del escalado'\n"
         "    print(f'   → Método de imputación: {metodo}')\n"
         "    diagnostico[col_mv] = {'mecanismo': mecanismo, 'metodo': metodo, 'pct': pct}\n\n"
         "print('\\n' + '=' * 70)\nprint('RESUMEN')\nprint('=' * 70)\n"
         "for col, d in diagnostico.items():\n"
         "    print(f'  {col:35s} | {d[\"mecanismo\"]:4s} | {d[\"pct\"]:5.2f}% | {d[\"metodo\"]}')"),

    md("## 3. Análisis de Distribuciones y Decisión de Escalamiento\n\n"
       "**Criterios del guía metodológico:**\n"
       "- **StandardScaler**: distribuciones normales o quasi-normales. "
       "Requerido por SVM, KNN y modelos lineales con regularización.\n"
       "- **RobustScaler**: cuando hay outliers significativos (>5% fuera del IQR×1.5). "
       "Usa mediana e IQR, insensible a valores extremos.\n"
       "- **MinMaxScaler**: redes neuronales o cuando se requiere rango [0,1]."),

    code("cols_num = ['Midterm_Score','Final_Score','Assignments_Avg','Quizzes_Avg',\n"
         "            'Participation_Score','Projects_Score','Total_Score',\n"
         "            'Study_Hours_per_Week','Attendance (%)','Stress_Level (1-10)',\n"
         "            'Sleep_Hours_per_Night','Age']\n\n"
         "votos = {'standard': 0, 'robust': 0}\nresults = []\n\n"
         "print(f\"{'Variable':<25} {'Sesgo':>8} {'p-normal':>10} {'%Outliers':>10} {'Decisión':>14}\")\n"
         "print('-' * 72)\n\n"
         "for col in cols_num:\n"
         "    s = df[col].dropna()\n"
         "    sk = skew(s)\n"
         "    _, p_norm = normaltest(s)\n"
         "    Q1, Q3 = s.quantile(0.25), s.quantile(0.75)\n"
         "    IQR = Q3 - Q1\n"
         "    pct_out = ((s < Q1 - 1.5*IQR) | (s > Q3 + 1.5*IQR)).mean() * 100\n"
         "    rec = 'RobustScaler' if (pct_out > 5 or abs(sk) > 1) else 'StandardScaler'\n"
         "    if rec == 'RobustScaler': votos['robust'] += 1\n"
         "    else: votos['standard'] += 1\n"
         "    results.append({'Variable': col, 'Sesgo': round(sk,3),\n"
         "                    'p_normal': round(p_norm,4), 'Pct_Outliers': round(pct_out,2),\n"
         "                    'Recomendacion': rec})\n"
         "    print(f'{col:<25} {sk:>8.3f} {p_norm:>10.4f} {pct_out:>9.2f}% {rec:>14}')\n\n"
         "df_dist = pd.DataFrame(results)\n"
         "SCALER_FINAL = 'standard' if votos['standard'] >= votos['robust'] else 'robust'\n"
         "print(f'\\nVotos → StandardScaler: {votos[\"standard\"]} | RobustScaler: {votos[\"robust\"]}')\n"
         "print(f'>>> DECISIÓN FINAL: scaler_type = \"{SCALER_FINAL}\" <<<')\n"
         "print(f'>>> Actualizar conf/base/parameters.yml: scaler_type: {SCALER_FINAL} <<<')"),

    code("fig, axes = plt.subplots(3, 4, figsize=(18, 12))\naxes = axes.ravel()\n"
         "for i, col in enumerate(cols_num):\n"
         "    ax = axes[i]\n"
         "    s = df[col].dropna()\n"
         "    ax.hist(s, bins=30, color='steelblue', alpha=0.7, edgecolor='white')\n"
         "    ax.axvline(s.mean(), color='red', ls='--', lw=1.5, label=f'μ={s.mean():.1f}')\n"
         "    ax.axvline(s.median(), color='orange', ls='--', lw=1.5, label=f'M={s.median():.1f}')\n"
         "    ax.set_title(f'{col}\\nSesgo={skew(s):.2f}', fontsize=9, fontweight='bold')\n"
         "    ax.legend(fontsize=7)\nplt.suptitle('Distribuciones de Variables Numéricas',\n"
         "             fontsize=14, fontweight='bold')\n"
         "plt.tight_layout()\n"
         "plt.savefig('../results/plots/01_distributions.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()"),

    md("## 4. Análisis de Correlaciones\n\n### 4.1 Pearson (Numéricas)"),

    code("corr = df[cols_num].corr()\nfig, ax = plt.subplots(figsize=(13, 10))\n"
         "mask = np.triu(np.ones_like(corr, dtype=bool))\n"
         "sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',\n"
         "            center=0, vmin=-1, vmax=1, ax=ax, annot_kws={'size': 8})\n"
         "ax.set_title('Correlación de Pearson — Variables Numéricas', fontsize=13, fontweight='bold')\n"
         "plt.tight_layout()\n"
         "plt.savefig('../results/plots/01_pearson_corr.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()\n\n"
         "print('Correlaciones altas |r| > 0.7:')\n"
         "for i in range(len(corr.columns)):\n"
         "    for j in range(i+1, len(corr.columns)):\n"
         "        r = corr.iloc[i, j]\n"
         "        if abs(r) > 0.7:\n"
         "            print(f'  {corr.columns[i]} ↔ {corr.columns[j]}: r={r:.3f}')"),

    md("### 4.2 V de Cramér (Categóricas)"),

    code("def cramers_v(x, y):\n"
         "    cm = pd.crosstab(x.dropna(), y.dropna())\n"
         "    if cm.shape[0] < 2 or cm.shape[1] < 2: return 0\n"
         "    chi2, _, _, _ = chi2_contingency(cm)\n"
         "    n = cm.values.sum()\n"
         "    return np.sqrt(chi2 / (n * (min(cm.shape) - 1)))\n\n"
         "cat_cols = ['Gender','Department','Extracurricular_Activities',\n"
         "            'Internet_Access_at_Home','Family_Income_Level','Grade']\n"
         "mat = pd.DataFrame([[cramers_v(df[c1], df[c2]) for c2 in cat_cols]\n"
         "                     for c1 in cat_cols], index=cat_cols, columns=cat_cols)\n"
         "fig, ax = plt.subplots(figsize=(8, 6))\n"
         "sns.heatmap(mat.astype(float), annot=True, fmt='.2f', cmap='Blues',\n"
         "            vmin=0, vmax=1, ax=ax)\n"
         "ax.set_title('V de Cramér — Asociación entre Categóricas', fontsize=12, fontweight='bold')\n"
         "plt.tight_layout()\n"
         "plt.savefig('../results/plots/01_cramers_v.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()"),

    md("## 5. Resumen de Decisiones Metodológicas\n\n"
       "| Decisión | Método | Justificación |\n"
       "|----------|--------|---------------|\n"
       "| Escalamiento | Ver output sección 3 | Basado en análisis de distribuciones y outliers |\n"
       "| MV Numéricos | KNN Imputer k=5 (DESPUÉS del escalado) | MAR/MCAR — KNN efectivo para ambos |\n"
       "| MV Categórico (Parent_Education_Level) | Categoría 'Unknown' | Preserva información de ausencia |\n"
       "| Outliers | Mantener | Datos reales de rendimiento; eliminar sesgaría el análisis |\n"
       "| Encoding Nominal (Gender, Dept) | One-Hot Encoding | Sin jerarquía natural |\n"
       "| Encoding Ordinal (Family_Income) | Ordinal (Low=0, Med=1, High=2) | Jerarquía inherente |\n"
       "| Target Clasificación | Grade binario (A/B=1, resto=0) | Definición del problema |\n"
       "| Target Regresión | Final_Score (escala original) | Predecir desde Midterm + hábitos |"),
])

# ══════════════════════════════════════════════════════════════════════
# NOTEBOOK 2 — Limpieza, Escalamiento e Imputación
# ══════════════════════════════════════════════════════════════════════
nb2 = notebook([
    md("# 02 · Limpieza, Escalamiento e Imputación\n\n"
       "**Orden documentado:** `Limpieza → Escalamiento → Imputación KNN`\n\n"
       "Este notebook implementa el flujo de preprocesamiento justificado en el notebook 01."),

    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
         "import seaborn as sns\nfrom sklearn.preprocessing import StandardScaler, RobustScaler\n"
         "from sklearn.impute import KNNImputer\nimport warnings\nwarnings.filterwarnings('ignore')\n\n"
         "df_raw = pd.read_csv('../data/01_raw/Students_Performance_Dataset.csv')\n"
         "print(f'Shape original: {df_raw.shape}')"),

    md("## Paso 1 — Limpieza\n\n### 1.1 Eliminar columnas identificadoras"),

    code("cols_drop = ['Student_ID', 'First_Name', 'Last_Name', 'Email']\n"
         "df = df_raw.drop(columns=cols_drop)\n"
         "print(f'Columnas eliminadas: {cols_drop}')\nprint(f'Shape: {df.shape}')"),

    md("### 1.2 Detección de duplicados"),

    code("n_dup = df.duplicated().sum()\nprint(f'Registros duplicados: {n_dup}')\n"
         "if n_dup > 0:\n    df = df.drop_duplicates()\n    print(f'Duplicados eliminados. Shape: {df.shape}')"),

    md("### 1.3 Imputación categórica\n\n"
       "`Parent_Education_Level`: diagnóstico MCAR/MAR en NB01. "
       "Se asigna categoría `Unknown` para preservar la información de ausencia "
       "sin introducir sesgos de imputación en una variable ordinal."),

    code("df['Parent_Education_Level'] = df['Parent_Education_Level'].fillna('Unknown')\n"
         "print('Parent_Education_Level nulos restantes:', df['Parent_Education_Level'].isnull().sum())"),

    md("## Paso 2 — Escalamiento\n\n"
       "**Decisión documentada en NB01:** ver salida de sección 3 (análisis de distribuciones).\n\n"
       "Según el guía metodológico:\n"
       "- `StandardScaler`: para distribuciones normales; requerido por SVM, KNN, LR.\n"
       "- `RobustScaler`: cuando los outliers son significativos (>5% o sesgo >1)."),

    code("# Cambiar a 'robust' si el análisis del NB01 lo indica\nSCALER_TYPE = 'standard'\n\n"
         "numerical_cols_scale = [\n"
         "    'Midterm_Score', 'Final_Score', 'Assignments_Avg', 'Quizzes_Avg',\n"
         "    'Projects_Score', 'Total_Score', 'Attendance (%)', 'Study_Hours_per_Week',\n"
         "    'Sleep_Hours_per_Night', 'Stress_Level (1-10)'\n"
         "]\n\n"
         "existing = [c for c in numerical_cols_scale if c in df.columns]\n\n"
         "if SCALER_TYPE == 'robust':\n"
         "    scaler = RobustScaler()\n    print('Aplicando RobustScaler (mediana + IQR)')\n"
         "else:\n"
         "    scaler = StandardScaler()\n    print('Aplicando StandardScaler (media + std)')\n\n"
         "df_scaled = df.copy()\ndf_scaled[existing] = scaler.fit_transform(df[existing])\n"
         "print(f'\\nEstadísticas post-escalado:')\ndf_scaled[existing].describe().round(4)"),

    code("# Verificación visual: las distribuciones escaladas deben ser comparables\n"
         "fig, axes = plt.subplots(2, 4, figsize=(16, 8))\naxes = axes.ravel()\n"
         "for i, col in enumerate(existing[:8]):\n"
         "    axes[i].hist(df_scaled[col].dropna(), bins=30, color='teal', alpha=0.7)\n"
         "    axes[i].set_title(f'{col} (escalada)', fontsize=9)\nplt.suptitle(\n"
         "    f'Distribuciones post-{SCALER_TYPE.title()}Scaler', fontsize=13, fontweight='bold')\n"
         "plt.tight_layout()\n"
         "plt.savefig('../results/plots/02_scaled_distributions.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()"),

    md("## Paso 3 — Imputación KNN (sobre datos escalados)\n\n"
       "**Justificación:** KNN imputer utiliza distancias euclídeas entre registros para "
       "encontrar los k vecinos más similares. Al aplicarse DESPUÉS del escalado, todos "
       "los features contribuyen equitativamente al cálculo de similitud. Si se aplicara "
       "antes, las variables de mayor escala (ej. Total_Score 0-100 vs Stress_Level 1-10) "
       "dominarían el cálculo, introduciendo un sesgo en la imputación.\n\n"
       "Columnas imputadas: `Assignments_Avg`, `Attendance (%)`"),

    code("cols_impute = ['Assignments_Avg', 'Attendance (%)']\n\n"
         "print('Nulos ANTES de imputación:')\nprint(df_scaled[cols_impute].isnull().sum())\n\n"
         "imputer = KNNImputer(n_neighbors=5)\ndf_final = df_scaled.copy()\n"
         "df_final[cols_impute] = imputer.fit_transform(df_scaled[cols_impute])\n\n"
         "print('\\nNulos DESPUÉS de imputación:')\nprint(df_final[cols_impute].isnull().sum())\n"
         "print(f'\\nNulos totales restantes: {df_final.isnull().sum().sum()}')"),

    code("# Verificar que la distribución de los valores imputados sea coherente\n"
         "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
         "for i, col in enumerate(cols_impute):\n"
         "    mask_original = df[col].notna()\n"
         "    mask_imputed  = df[col].isna()\n"
         "    axes[i].hist(df_final.loc[mask_original, col], bins=30,\n"
         "                  alpha=0.6, label='Original', color='steelblue')\n"
         "    axes[i].hist(df_final.loc[mask_imputed, col], bins=30,\n"
         "                  alpha=0.6, label='Imputado', color='coral')\n"
         "    axes[i].set_title(f'{col}\\nOriginal vs Imputado', fontweight='bold')\n"
         "    axes[i].legend()\nplt.tight_layout()\n"
         "plt.savefig('../results/plots/02_imputation_check.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()"),

    md("## Resultado: dataset procesado listo para modelado"),

    code("print(f'Shape final: {df_final.shape}')\n"
         "print(f'Nulos totales: {df_final.isnull().sum().sum()}')\n"
         "print('\\nPrimeras 3 filas:')\ndf_final.head(3)"),
])

# ══════════════════════════════════════════════════════════════════════
# NOTEBOOK 3 — Modelos de Clasificación
# ══════════════════════════════════════════════════════════════════════
nb3 = notebook([
    md("# 03 · Modelos de Clasificación\n\n"
       "**Objetivo:** Entrenar y comparar 6 clasificadores para predecir si un estudiante "
       "obtendrá calificación A o B (clase positiva = 1).\n\n"
       "**Modelos:** DecisionTree · GaussianNB · KNN · LogisticRegression · RandomForest · SVC"),

    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
         "import seaborn as sns\nfrom sklearn.model_selection import train_test_split, "
         "StratifiedKFold, cross_validate\nfrom sklearn.pipeline import Pipeline\n"
         "from sklearn.preprocessing import LabelEncoder\n"
         "from sklearn.tree import DecisionTreeClassifier\n"
         "from sklearn.naive_bayes import GaussianNB\n"
         "from sklearn.neighbors import KNeighborsClassifier\n"
         "from sklearn.linear_model import LogisticRegression\n"
         "from sklearn.ensemble import RandomForestClassifier\n"
         "from sklearn.svm import SVC\n"
         "from sklearn.metrics import (accuracy_score, f1_score, precision_score,\n"
         "    recall_score, roc_auc_score, classification_report, ConfusionMatrixDisplay)\n"
         "import warnings\nwarnings.filterwarnings('ignore')\n\nRS = 42"),

    md("## 1. Preparación del Dataset\n\n"
       "> **Requisito:** este notebook debe abrirse con `kedro jupyter notebook` "
       "para que el objeto `catalog` esté disponible.\n\n"
       "> **Paso previo:** ejecutar `kedro run --pipeline data_preprocessing` "
       "para generar los splits en `data/02_processed/`."),

    code("# Los datos vienen del pipeline data_preprocessing (kedro run --pipeline data_preprocessing)\n"
         "# catalog es inyectado automáticamente por kedro jupyter notebook\n"
         "X_train = catalog.load('X_train')\n"
         "X_test  = catalog.load('X_test')\n"
         "y_train = catalog.load('y_train_clf').squeeze()\n"
         "y_test  = catalog.load('y_test_clf').squeeze()\n\n"
         "print(f'X_train: {X_train.shape}  X_test: {X_test.shape}')\n"
         "print(f'Distribución target train: {y_train.value_counts().to_dict()}')\n"
         "print(f'Tasa positiva train: {y_train.mean():.3f} | test: {y_test.mean():.3f}')"),

    md("## 2. Definición de Modelos\n\nParámetros según **Guía Maestra de Arquitectura sklearn 1.8.0**."),

    code("modelos = {\n"
         "    'DecisionTree': Pipeline([('clf', DecisionTreeClassifier(\n"
         "        criterion='gini', splitter='best', max_depth=None,\n"
         "        min_samples_split=2, min_samples_leaf=1, max_features=None,\n"
         "        class_weight=None, ccp_alpha=0.0, random_state=RS\n"
         "    ))]),\n"
         "    'GaussianNB': Pipeline([('clf', GaussianNB(var_smoothing=1e-9))]),\n"
         "    'KNN': Pipeline([('clf', KNeighborsClassifier(\n"
         "        n_neighbors=5, weights='uniform', algorithm='auto', p=2\n"
         "    ))]),\n"
         "    'LogisticRegression': Pipeline([('clf', LogisticRegression(\n"
         "        penalty='l2', C=1.0, solver='lbfgs', max_iter=1000,\n"
         "        class_weight=None, random_state=RS\n"
         "    ))]),\n"
         "    'RandomForest': Pipeline([('clf', RandomForestClassifier(\n"
         "        n_estimators=100, criterion='gini', max_depth=None,\n"
         "        min_samples_split=2, min_samples_leaf=1, max_features='sqrt',\n"
         "        bootstrap=True, class_weight=None, ccp_alpha=0.0,\n"
         "        n_jobs=-1, random_state=RS\n"
         "    ))]),\n"
         "    'SVC': Pipeline([('clf', SVC(\n"
         "        C=1.0, kernel='rbf', gamma='scale', degree=3,\n"
         "        class_weight='balanced', probability=True, random_state=RS\n"
         "    ))]),\n"
         "}"),

    md("## 3. Entrenamiento y Evaluación en Test Set"),

    code("resultados = []\nfor nombre, modelo in modelos.items():\n"
         "    modelo.fit(X_train, y_train)\n"
         "    y_pred = modelo.predict(X_test)\n"
         "    y_prob = modelo.predict_proba(X_test)[:, 1]\n"
         "    resultados.append({\n"
         "        'Modelo': nombre,\n"
         "        'Accuracy':  round(accuracy_score(y_test, y_pred), 4),\n"
         "        'F1':        round(f1_score(y_test, y_pred, zero_division=0), 4),\n"
         "        'Precision': round(precision_score(y_test, y_pred, zero_division=0), 4),\n"
         "        'Recall':    round(recall_score(y_test, y_pred, zero_division=0), 4),\n"
         "        'ROC_AUC':   round(roc_auc_score(y_test, y_prob), 4),\n"
         "    })\n\n"
         "df_res = pd.DataFrame(resultados).sort_values('F1', ascending=False)\n"
         "print('=== MÉTRICAS EN TEST SET (ordenado por F1) ===')\ndf_res"),

    code("fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n"
         "metricas = ['Accuracy', 'F1', 'Precision', 'Recall', 'ROC_AUC']\n"
         "df_plot = df_res.set_index('Modelo')[metricas]\n"
         "df_plot.plot(kind='bar', ax=axes[0], edgecolor='black', alpha=0.85)\n"
         "axes[0].set_title('Métricas por Modelo — Test Set', fontweight='bold')\n"
         "axes[0].set_ylim(0, 1.05)\naxes[0].tick_params(axis='x', rotation=30)\n"
         "axes[0].legend(loc='lower right', fontsize=8)\n\n"
         "df_plot['F1'].plot(kind='barh', ax=axes[1], color='steelblue', edgecolor='black')\n"
         "axes[1].set_title('F1-Score por Modelo', fontweight='bold')\n"
         "axes[1].set_xlim(0, 1.05)\n"
         "for i, v in enumerate(df_plot['F1'].values):\n"
         "    axes[1].text(v + 0.005, i, f'{v:.4f}', va='center', fontsize=9)\n"
         "plt.tight_layout()\n"
         "plt.savefig('../results/plots/03_clf_test_metrics.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()"),

    md("## 4. Validación Cruzada — StratifiedKFold k=5\n\n"
       "**Justificación:** la clase positiva es minoritaria (~13%). "
       "StratifiedKFold garantiza la misma proporción de positivos en cada fold, "
       "evitando folds donde el modelo no vea la clase positiva."),

    code("skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)\n"
         "scoring = {'f1': 'f1', 'accuracy': 'accuracy',\n"
         "           'roc_auc': 'roc_auc', 'precision': 'precision', 'recall': 'recall'}\n"
         "cv_rows = []\nfor nombre, modelo in modelos.items():\n"
         "    scores = cross_validate(modelo, X_train, y_train,\n"
         "                            cv=skf, scoring=scoring, n_jobs=-1)\n"
         "    cv_rows.append({\n"
         "        'Modelo':       nombre,\n"
         "        'F1 CV':        f'{scores[\"test_f1\"].mean():.4f} ± {scores[\"test_f1\"].std():.4f}',\n"
         "        'Accuracy CV':  f'{scores[\"test_accuracy\"].mean():.4f}',\n"
         "        'ROC_AUC CV':   f'{scores[\"test_roc_auc\"].mean():.4f}',\n"
         "    })\ndf_cv = pd.DataFrame(cv_rows)\n"
         "print('=== RESULTADOS CROSS-VALIDATION (StratifiedKFold k=5) ===')\ndf_cv"),

    md("## 5. Matrices de Confusión — Top 3 Modelos"),

    code("top3 = df_res.head(3)['Modelo'].tolist()\n"
         "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n"
         "for i, nombre in enumerate(top3):\n"
         "    modelos[nombre].fit(X_train, y_train)\n"
         "    y_pred = modelos[nombre].predict(X_test)\n"
         "    ConfusionMatrixDisplay.from_predictions(\n"
         "        y_test, y_pred, ax=axes[i],\n"
         "        colorbar=False, cmap='Blues'\n"
         "    )\n"
         "    axes[i].set_title(f'{nombre}\\nF1={f1_score(y_test, y_pred, zero_division=0):.4f}',\n"
         "                       fontweight='bold')\n"
         "plt.tight_layout()\n"
         "plt.savefig('../results/plots/03_confusion_matrices.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()"),

    md("## 6. Conclusión — Mejor Modelo"),

    code("mejor = df_res.iloc[0]\n"
         "print('=' * 55)\nprint('MEJOR MODELO DE CLASIFICACIÓN')\nprint('=' * 55)\n"
         "print(f'Modelo:    {mejor[\"Modelo\"]}')\n"
         "print(f'F1:        {mejor[\"F1\"]}')\n"
         "print(f'Accuracy:  {mejor[\"Accuracy\"]}')\n"
         "print(f'ROC-AUC:   {mejor[\"ROC_AUC\"]}')\n"
         "print()\nprint('Justificación: el F1-Score es la métrica principal en este')\n"
         "print('problema porque existe desbalance de clases (~13% positivos).')\n"
         "print('Un modelo con alto accuracy pero bajo F1 estaría prediciendo')\n"
         "print('casi todo como negativo (mayoría).')"),

    md("## 7. Guardar Resultados y Mejor Modelo\n\n"
       "Guarda la tabla comparativa en `results/metrics/` y el mejor modelo "
       "como `.joblib` en `models/trained_models/`.\n\n"
       "Luego actualiza `conf/base/parameters.yml`:\n"
       "```yaml\nbest_clf_model: <nombre_del_mejor>\n```"),

    code("import joblib\nfrom pathlib import Path\n\n"
         "# Guardar tabla comparativa\n"
         "Path('../results/metrics').mkdir(parents=True, exist_ok=True)\n"
         "df_res.to_csv('../results/metrics/nb_clf_comparison.csv', index=False)\n"
         "df_cv.to_csv('../results/metrics/nb_clf_cv_results.csv', index=False)\n"
         "print('Tablas guardadas en results/metrics/')\n\n"
         "# Entrenar y guardar el mejor modelo\n"
         "Path('../models/trained_models').mkdir(parents=True, exist_ok=True)\n"
         "mejor_nombre = df_res.iloc[0]['Modelo']\n"
         "mejor_pipeline = modelos[mejor_nombre]\n"
         "mejor_pipeline.fit(X_train, y_train)\n"
         "joblib.dump(mejor_pipeline, f'../models/trained_models/{mejor_nombre.lower()}_best_clf.joblib')\n"
         "print(f'Modelo guardado: {mejor_nombre}_best_clf.joblib')\n"
         "print(f'\\n>>> Actualiza parameters.yml: best_clf_model: {mejor_nombre} <<<')"),
])

# ══════════════════════════════════════════════════════════════════════
# NOTEBOOK 4 — Modelos de Regresión
# ══════════════════════════════════════════════════════════════════════
nb4 = notebook([
    md("# 04 · Modelos de Regresión\n\n"
       "**Objetivo:** Entrenar y comparar 6 regresores para predecir `Final_Score` "
       "a partir de `Midterm_Score`, assignments, quizzes, proyectos y features "
       "conductuales/demográficas.\n\n"
       "**Modelos:** LinearRegression · PolynomialRegression · DecisionTree · "
       "KNN · RandomForest · SVR\n\n"
       "**Métrica principal:** MAE (Mean Absolute Error) según guía metodológica."),

    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
         "import seaborn as sns\nfrom sklearn.model_selection import KFold, cross_validate\n"
         "from sklearn.pipeline import Pipeline\nfrom sklearn.preprocessing import PolynomialFeatures\n"
         "from sklearn.linear_model import LinearRegression\n"
         "from sklearn.tree import DecisionTreeRegressor\n"
         "from sklearn.neighbors import KNeighborsRegressor\n"
         "from sklearn.ensemble import RandomForestRegressor\n"
         "from sklearn.svm import SVR\n"
         "from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error\n"
         "import warnings\nwarnings.filterwarnings('ignore')\nRS = 42"),

    md("## 1. Carga de Datos\n\n"
       "> **Requisito:** este notebook debe abrirse con `kedro jupyter notebook`.\n\n"
       "> **Paso previo:** ejecutar `kedro run --pipeline data_preprocessing`."),

    code("# catalog es inyectado por kedro jupyter notebook\n"
         "X_train = catalog.load('X_train_reg')\n"
         "X_test  = catalog.load('X_test_reg')\n"
         "y_train = catalog.load('y_train_reg').squeeze()\n"
         "y_test  = catalog.load('y_test_reg').squeeze()\n\n"
         "print(f'X_train: {X_train.shape}  X_test: {X_test.shape}')\n"
         "print(f'y_train rango: {y_train.min():.1f} – {y_train.max():.1f}')\n"
         "print(f'y_train media: {y_train.mean():.2f}  std: {y_train.std():.2f}')\n"
         "print(f'\\nFeatures disponibles en X_reg:')\nprint(X_train.columns.tolist())"),

    md("## 2. Definición de Modelos\n\nParámetros según **Guía Maestra de Arquitectura sklearn 1.8.0**."),

    code("modelos_reg = {\n"
         "    'LinearRegression': Pipeline([('reg', LinearRegression(\n"
         "        fit_intercept=True\n"
         "    ))]),\n"
         "    'PolynomialRegression': Pipeline([\n"
         "        ('poly', PolynomialFeatures(\n"
         "            degree=2, interaction_only=False, include_bias=True\n"
         "        )),\n"
         "        ('reg', LinearRegression(fit_intercept=True))\n"
         "    ]),\n"
         "    'DecisionTree': Pipeline([('reg', DecisionTreeRegressor(\n"
         "        criterion='squared_error', splitter='best', max_depth=None,\n"
         "        min_samples_split=2, min_samples_leaf=1, ccp_alpha=0.0,\n"
         "        random_state=RS\n"
         "    ))]),\n"
         "    'KNN': Pipeline([('reg', KNeighborsRegressor(\n"
         "        n_neighbors=5, weights='uniform', algorithm='auto', p=2\n"
         "    ))]),\n"
         "    'RandomForest': Pipeline([('reg', RandomForestRegressor(\n"
         "        n_estimators=100, criterion='squared_error', max_depth=None,\n"
         "        min_samples_split=2, min_samples_leaf=1, max_features=1.0,\n"
         "        bootstrap=True, ccp_alpha=0.0, n_jobs=-1, random_state=RS\n"
         "    ))]),\n"
         "    'SVR': Pipeline([('reg', SVR(\n"
         "        kernel='rbf', gamma='scale', C=1.0, epsilon=0.1, degree=3\n"
         "    ))]),\n"
         "}"),

    md("## 3. Entrenamiento y Evaluación en Test Set"),

    code("resultados_reg = []\nfor nombre, modelo in modelos_reg.items():\n"
         "    modelo.fit(X_train, y_train)\n"
         "    y_pred = modelo.predict(X_test)\n"
         "    resultados_reg.append({\n"
         "        'Modelo': nombre,\n"
         "        'R2':   round(r2_score(y_test, y_pred), 4),\n"
         "        'MAE':  round(mean_absolute_error(y_test, y_pred), 4),\n"
         "        'RMSE': round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),\n"
         "    })\n\n"
         "df_reg = pd.DataFrame(resultados_reg).sort_values('MAE')\n"
         "print('=== MÉTRICAS EN TEST SET (ordenado por MAE — menor es mejor) ===')\ndf_reg"),

    code("fig, axes = plt.subplots(1, 3, figsize=(16, 5))\n"
         "for i, (col, titulo, asc) in enumerate([('R2','R²',False),('MAE','MAE',True),('RMSE','RMSE',True)]):\n"
         "    data = df_reg.sort_values(col, ascending=asc)\n"
         "    color = 'steelblue' if not asc else 'coral'\n"
         "    axes[i].barh(data['Modelo'], data[col], color=color, edgecolor='black', alpha=0.85)\n"
         "    axes[i].set_title(f'{titulo} por Modelo', fontweight='bold')\n"
         "    for j, v in enumerate(data[col].values):\n"
         "        axes[i].text(v, j, f' {v:.4f}', va='center', fontsize=8)\n"
         "plt.tight_layout()\n"
         "plt.savefig('../results/plots/04_reg_test_metrics.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()"),

    md("## 4. Validación Cruzada — KFold k=5\n\n"
       "**Justificación:** target continuo (Final_Score). KFold estándar es apropiado; "
       "no se requiere estratificación para regresión."),

    code("kf = KFold(n_splits=5, shuffle=True, random_state=RS)\n"
         "scoring_reg = {\n"
         "    'r2':       'r2',\n"
         "    'neg_mae':  'neg_mean_absolute_error',\n"
         "    'neg_rmse': 'neg_root_mean_squared_error'\n"
         "}\ncv_reg_rows = []\nfor nombre, modelo in modelos_reg.items():\n"
         "    scores = cross_validate(modelo, X_train, y_train,\n"
         "                            cv=kf, scoring=scoring_reg, n_jobs=-1)\n"
         "    cv_reg_rows.append({\n"
         "        'Modelo':    nombre,\n"
         "        'R2 CV':     f'{scores[\"test_r2\"].mean():.4f} ± {scores[\"test_r2\"].std():.4f}',\n"
         "        'MAE CV':    f'{-scores[\"test_neg_mae\"].mean():.4f}',\n"
         "        'RMSE CV':   f'{-scores[\"test_neg_rmse\"].mean():.4f}',\n"
         "    })\ndf_cv_reg = pd.DataFrame(cv_reg_rows)\n"
         "print('=== CROSS-VALIDATION (KFold k=5) ===')\ndf_cv_reg"),

    md("## 5. Real vs Predicho — Top 3 Modelos"),

    code("top3_reg = df_reg.head(3)['Modelo'].tolist()\n"
         "fig, axes = plt.subplots(1, 3, figsize=(15, 5))\n"
         "for i, nombre in enumerate(top3_reg):\n"
         "    modelos_reg[nombre].fit(X_train, y_train)\n"
         "    y_pred = modelos_reg[nombre].predict(X_test)\n"
         "    r2 = r2_score(y_test, y_pred)\n"
         "    mae = mean_absolute_error(y_test, y_pred)\n"
         "    axes[i].scatter(y_test, y_pred, alpha=0.4, s=15, color='steelblue')\n"
         "    lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]\n"
         "    axes[i].plot(lim, lim, 'r--', lw=1.5)\n"
         "    axes[i].set_xlabel('Real')\naxes[0].set_ylabel('Predicho')\n"
         "    axes[i].set_title(f'{nombre}\\nR²={r2:.4f}  MAE={mae:.4f}', fontweight='bold')\n"
         "plt.suptitle('Real vs Predicho — Top 3 Regresores', fontsize=13, fontweight='bold')\n"
         "plt.tight_layout()\n"
         "plt.savefig('../results/plots/04_real_vs_pred.png', dpi=150, bbox_inches='tight')\n"
         "plt.show()"),

    md("## 6. Conclusión — Mejor Modelo"),

    code("mejor_reg = df_reg.iloc[0]\n"
         "print('=' * 55)\nprint('MEJOR MODELO DE REGRESIÓN')\nprint('=' * 55)\n"
         "print(f'Modelo:  {mejor_reg[\"Modelo\"]}')\n"
         "print(f'MAE:     {mejor_reg[\"MAE\"]}  (métrica principal)')\n"
         "print(f'RMSE:    {mejor_reg[\"RMSE\"]}')\n"
         "print(f'R²:      {mejor_reg[\"R2\"]}')\n"
         "print()\nprint('Métrica principal: MAE (Mean Absolute Error) — mide en promedio')\n"
         "print('cuántos puntos se equivoca el modelo en la predicción de Final_Score.')\n"
         "print('Es interpretable en la misma unidad que el target (0-100).')"),

    md("## 7. Guardar Resultados y Mejor Modelo\n\n"
       "Luego actualiza `conf/base/parameters.yml`:\n"
       "```yaml\nbest_reg_model: <nombre_del_mejor>\n```"),

    code("import joblib\nfrom pathlib import Path\n\n"
         "# Guardar tabla comparativa\n"
         "Path('../results/metrics').mkdir(parents=True, exist_ok=True)\n"
         "df_reg.to_csv('../results/metrics/nb_reg_comparison.csv', index=False)\n"
         "df_cv_reg.to_csv('../results/metrics/nb_reg_cv_results.csv', index=False)\n"
         "print('Tablas guardadas en results/metrics/')\n\n"
         "# Entrenar y guardar el mejor modelo\n"
         "Path('../models/trained_models').mkdir(parents=True, exist_ok=True)\n"
         "mejor_nombre_reg = df_reg.iloc[0]['Modelo']\n"
         "mejor_pipeline_reg = modelos_reg[mejor_nombre_reg]\n"
         "mejor_pipeline_reg.fit(X_train, y_train)\n"
         "joblib.dump(mejor_pipeline_reg, f'../models/trained_models/{mejor_nombre_reg.lower()}_best_reg.joblib')\n"
         "print(f'Modelo guardado: {mejor_nombre_reg}_best_reg.joblib')\n"
         "print(f'\\n>>> Actualiza parameters.yml: best_reg_model: {mejor_nombre_reg} <<<')"),
])

# ══════════════════════════════════════════════════════════════════════
# Guardar notebooks
# ══════════════════════════════════════════════════════════════════════
for nb_obj, nombre in [
    (nb1, "01_eda_analisis_exploratorio.ipynb"),
    (nb2, "02_limpieza_escalado_imputacion.ipynb"),
    (nb3, "03_modelos_clasificacion.ipynb"),
    (nb4, "04_modelos_regresion.ipynb"),
]:
    path = NB_DIR / nombre
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb_obj, f, ensure_ascii=False, indent=1)
    print(f"Creado: {path}")

print("\nTodos los notebooks generados correctamente.")
