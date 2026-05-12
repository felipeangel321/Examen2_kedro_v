# Análisis de Rendimiento Estudiantil con Machine Learning

Proyecto de ciencia de datos para predecir y analizar el rendimiento académico de estudiantes
usando técnicas de aprendizaje supervisado y no supervisado.

## Descripción

El dataset contiene información de estudiantes (notas, horas de estudio, asistencia,
factores socioeconómicos, etc.). El objetivo principal es predecir si un estudiante
obtiene alto rendimiento (Grado A o B = 1) o bajo rendimiento (C, D, F = 0).

El proyecto está organizado como un pipeline Kedro con módulos reutilizables en `src/`
y notebooks de análisis en `notebooks/`.

## Estructura del proyecto

```
prueba2/
├── conf/                   # Configuración Kedro (catalog.yml, parameters.yml)
├── data/
│   └── 01_raw/             # Dataset original (Student_performance_data.csv)
├── models/
│   └── trained_models/     # Modelos entrenados (.joblib)
├── notebooks/
│   ├── Data_Cleaning.ipynb         # Limpieza inicial de datos
│   ├── Exploring_Data.ipynb        # Análisis exploratorio
│   ├── Transform_Data.ipynb        # Transformaciones
│   ├── Training_Data.ipynb         # Entrenamiento básico
│   ├── 02_supervised_modeling.ipynb     # Modelos supervisados
│   ├── 03_model_evaluation.ipynb        # Evaluación y comparación
│   ├── 04_hyperparameter_optimization.ipynb  # Optimización de hiperparámetros
│   └── 05_final_analysis.ipynb          # PCA, clustering y análisis final
├── results/
│   ├── metrics/            # CSV con métricas exportadas
│   └── plots/              # Gráficos generados
├── src/
│   ├── data_preprocessing.py   # Pipeline de preprocesamiento
│   ├── model_training.py       # Entrenamiento y serialización de modelos
│   ├── model_evaluation.py     # Métricas, validación cruzada y gráficos
│   └── hyperparameter_tuning.py    # GridSearchCV y RandomizedSearchCV
└── requirements.txt
```

## Instalación

```bash
pip install -r requirements.txt
```

Dependencias principales: `scikit-learn`, `pandas`, `numpy`, `matplotlib`,
`seaborn`, `joblib`, `kedro~=1.3.1`, `jupyterlab`.

## Orden de ejecución de notebooks

Ejecutar en el siguiente orden para reproducir todos los resultados:

1. `Data_Cleaning.ipynb` — limpieza y validación del CSV original
2. `Exploring_Data.ipynb` — análisis exploratorio (distribuciones, correlaciones)
3. `Transform_Data.ipynb` — transformaciones y feature engineering
4. `Training_Data.ipynb` — entrenamiento inicial con Kedro
5. `02_supervised_modeling.ipynb` — entrena 6 modelos y guarda `.joblib`
6. `03_model_evaluation.ipynb` — evalúa modelos, genera matrices de confusión y curvas ROC
7. `04_hyperparameter_optimization.ipynb` — GridSearch / RandomizedSearch, guarda modelos optimizados
8. `05_final_analysis.ipynb` — PCA, KMeans, DBSCAN, análisis de sesgo y conclusiones

## Modelos implementados

| Modelo | Tipo de búsqueda |
|---|---|
| Logistic Regression | GridSearchCV |
| Decision Tree | GridSearchCV |
| Random Forest | RandomizedSearchCV |
| Gradient Boosting | RandomizedSearchCV |
| K-Nearest Neighbors | — |
| SVM (kernel RBF) | — |

## Pipeline de preprocesamiento

`src/data_preprocessing.py` expone `full_pipeline(filepath)` que aplica:

1. Eliminación de columnas ID (Student_ID, nombre, email)
2. Imputación KNN para valores numéricos faltantes
3. Imputación por placeholder para variables categóricas
4. Ingeniería de features: `score_gap`, `study_efficiency`, `is_high_stress`
5. Codificación: Label Encoding (binarias), Ordinal (ingreso), One-Hot (género, departamento)
6. Escalado con StandardScaler
7. Creación de variable objetivo binaria desde columna `Grade`

## Análisis no supervisado

- **PCA**: reducción de dimensionalidad con análisis de varianza explicada y loadings
- **KMeans**: método del codo + Silhouette Score para selección de k
- **DBSCAN**: K-Distance Plot para selección de epsilon, comparación con KMeans

## Cómo ejecutar el pipeline Kedro

```bash
kedro run
```
