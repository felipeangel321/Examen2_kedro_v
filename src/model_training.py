"""
Definición, entrenamiento y serialización de modelos de clasificación.
"""

import joblib
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
MODELS_DIR = Path(__file__).parent.parent / "models" / "trained_models"


def get_models() -> dict:
    """
    Retorna un diccionario con los seis modelos de clasificación configurados.

    Todos los modelos usan random_state=42 para garantizar reproducibilidad.
    Los modelos incluidos son: Logistic Regression, Decision Tree, Random Forest,
    Gradient Boosting, KNN y SVM.

    Returns:
        Diccionario {nombre: estimador_sklearn_sin_entrenar}.
    """
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, C=1.0
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=10, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE
        ),
        "knn": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "svm": SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE),
    }


def split_data(df: pd.DataFrame, target_col: str = "target", test_size: float = 0.2):
    """
    Divide el dataset en conjuntos de entrenamiento y prueba de forma estratificada.

    La estratificación garantiza que la proporción de clases se mantenga
    igual en ambos conjuntos.

    Args:
        df: DataFrame con features y columna objetivo.
        target_col: Nombre de la columna objetivo (por defecto 'target').
        test_size: Proporción del conjunto de prueba (por defecto 0.2).

    Returns:
        Tupla (X_train, X_test, y_train, y_test).
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )


def train_model(model, X_train, y_train):
    """
    Entrena un modelo sklearn y lo retorna ajustado.

    Args:
        model: Estimador sklearn sin entrenar.
        X_train: Features de entrenamiento.
        y_train: Etiquetas de entrenamiento.

    Returns:
        Estimador ajustado.
    """
    return model.fit(X_train, y_train)


def train_all_models(models: dict, X_train, y_train) -> dict:
    """
    Entrena todos los modelos del diccionario y retorna los estimadores ajustados.

    Args:
        models: Diccionario {nombre: estimador_sin_entrenar}.
        X_train: Features de entrenamiento.
        y_train: Etiquetas de entrenamiento.

    Returns:
        Diccionario {nombre: estimador_entrenado}.
    """
    trained = {}
    for name, model in models.items():
        trained[name] = train_model(model, X_train, y_train)
        print(f"  [OK] {name}")
    return trained


def save_model(model, name: str, directory: Path = MODELS_DIR) -> str:
    """
    Serializa un modelo entrenado a disco usando joblib.

    Args:
        model: Estimador sklearn entrenado.
        name: Nombre del archivo (sin extensión).
        directory: Directorio de destino (por defecto models/trained_models/).

    Returns:
        Ruta absoluta del archivo guardado como string.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.joblib"
    joblib.dump(model, path)
    return str(path)


def load_model(name: str, directory: Path = MODELS_DIR):
    """
    Carga un modelo serializado desde disco.

    Args:
        name: Nombre del modelo (sin extensión .joblib).
        directory: Directorio donde buscar el modelo.

    Returns:
        Estimador sklearn deserializado.

    Raises:
        FileNotFoundError: Si el archivo .joblib no existe.
    """
    path = directory / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Modelo '{name}' no encontrado en {path}")
    return joblib.load(path)


def save_all_models(trained_models: dict, directory: Path = MODELS_DIR) -> dict:
    """
    Guarda todos los modelos entrenados en el directorio indicado.

    Args:
        trained_models: Diccionario {nombre: estimador_entrenado}.
        directory: Directorio de destino.

    Returns:
        Diccionario {nombre: ruta_guardada}.
    """
    paths = {}
    for name, model in trained_models.items():
        paths[name] = save_model(model, name, directory)
    return paths
