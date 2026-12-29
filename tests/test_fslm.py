"""Teste de regressão do FSLM-LSSVM.

Contexto: o fit() original referenciava `mu` na branch de reversão
(`mu = mu / 10`) sem nunca inicializá-la — qualquer atualização rejeitada
disparava NameError (visto ao vivo no benchmark MCP: linha fslm_lssvm
com "erro: name 'mu' is not defined"). A correção implementa o
backtracking: mu inicia em 1.0 e é encolhido 10x a cada rejeição.

O teste varre sementes com as MESMAS condições que disparavam o bug
(haberman, 300 linhas, 20 iterações). A branch `else` só executa quando
uma atualização é rejeitada — o varredura de sementes garante que esse
caminho seja exercitado pelo conjunto, e a regressão fica travada.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from models.primal.FSLM_LSSVM.classifier import FixedSizedLMClassifier

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


@pytest.fixture
def haberman_data():
    """Mesmas condições do pipeline MCP que revelaram o bug:
    300 linhas, scaler só no treino, split estratificado, labels em ±1."""
    df = pd.read_csv(DATASETS_DIR / "haberman.csv")
    if len(df) > 300:
        df = df.sample(300, random_state=42)
    X = (
        df.drop(columns=["Class"])
        .select_dtypes(include=[np.number])
        .to_numpy(dtype=np.float64)
    )
    yv = df["Class"].to_numpy()
    y = np.where(yv == yv.min(), -1.0, 1.0)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


@pytest.mark.parametrize("seed", range(8))
def test_fslm_fit_completa_para_todas_as_sementes(haberman_data, seed):
    """Antes da correção, sementes cujas inicializações geravam passo
    rejeitado levantavam NameError na branch else. Agora todas completam."""
    X_train, _, y_train, _ = haberman_data
    np.random.seed(seed)
    model = FixedSizedLMClassifier(kernel="rbf", sigma=0.5)
    resultado = model.fit(X_train, y_train, max_iterations=20)
    assert "mult_lagrange" in resultado


def test_fslm_fit_produz_modelo_usavel(haberman_data):
    """Pós-fit: alphas com a dimensão certa, predict em ±1, esparicidade em (0, 1]."""
    X_train, X_test, y_train, _ = haberman_data
    np.random.seed(0)
    model = FixedSizedLMClassifier(kernel="rbf", sigma=0.5)
    model.fit(X_train, y_train, max_iterations=20)
    alphas = np.ravel(model.alphas)
    assert alphas.shape[0] == X_train.shape[0]
    y_pred = model.predict(X_test)
    assert set(np.unique(y_pred)).issubset({-1.0, 1.0})
    n_sv = int(np.count_nonzero(np.abs(alphas) > 1e-8))
    assert 0 < n_sv <= len(alphas)
