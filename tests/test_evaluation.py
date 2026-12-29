"""Testes do avaliador de classificação."""

import numpy as np

from evaluation.metric import ClassificationEvaluator


def test_classification_evaluator_retorna_dict_de_metrics():
    res = ClassificationEvaluator().evaluate(
        np.array([1, -1, 1, -1]),
        np.array([1, -1, -1, -1]),
    )
    assert isinstance(res, dict)
    # O ponto da regressão: "metrics" deve ser dict (e não tuple)
    assert isinstance(res["metrics"], dict)
    assert res["metrics"]["accuracy"] == 0.75
    assert "confusion_matrix" in res
    assert "report" in res
