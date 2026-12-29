"""Script para o cálculo de métricas gerais
para as tarefas de regressão e classificação"""

from typing import Any

import numpy as np
from sklearn.metrics import (
    # Classificação
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    # Regressão
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from contracts.base import Data, Evaluator


class ClassificationEvaluator(Evaluator):
    """Classe para a avaliação de modelos
    em tarefas de classficação"""

    def evaluate(self, target: Data, estimated: Data) -> dict[str, Any]:
        metrics: dict[str, float] = {
            "accuracy": accuracy_score(y_true=target, y_pred=estimated),
            "precision": precision_score(y_true=target, y_pred=estimated),
            "recall": recall_score(y_true=target, y_pred=estimated),
            "F1 Score": f1_score(y_true=target, y_pred=estimated),
        }

        confusion = confusion_matrix(y_true=target, y_pred=estimated)
        report = classification_report(y_true=target, y_pred=estimated)

        return {"metrics": metrics, "confusion_matrix": confusion, "report": report}


class RegressionEvaluator(Evaluator):
    """Classe para a avaliação de modelos
    em tarefas de regressão"""

    def evaluate(self, target: Data, estimated: Data) -> dict[str, float]:
        return {
            "RMSE": np.sqrt(mean_squared_error(y_true=target, y_pred=estimated)),
            "MAE": mean_absolute_error(y_true=target, y_pred=estimated),
            "R²": r2_score(y_true=target, y_pred=estimated),
        }
