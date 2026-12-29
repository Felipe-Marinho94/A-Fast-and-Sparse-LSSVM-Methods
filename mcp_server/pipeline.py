"""Lógica de treino/avaliação, SEM dependência do framework MCP.

Princípio de camadas: as tools (mcp_server/tools/) são adaptadores finos
que traduzem MCP <-> lib. Toda regra de negócio fica aqui, em funções
testáveis isoladamente. Exceções saem com mensagens legíveis; a tool as
converte em ToolError (que o agente lê e se corrige).
"""

import inspect
import os
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import papalegus
from contracts.base import DataSourceConfig
from data.loaders import PandasDataLoader
from evaluation.metric import ClassificationEvaluator
from mcp_server.schemas import (
    ColumnInfo,
    ComparisonReport,
    ComparisonRow,
    DatasetInfo,
    TrainingReport,
)

SPARSITY_EPS = 1e-8


def datasets_dir() -> Path:
    """Diretório dos datasets UCI.

    Hosts (Claude Desktop, VS Code...) lançam o servidor a partir do SEU
    diretório de trabalho, não do nosso. Por isso NÃO usar Path.cwd():
    o padrão é ancorado na localização do pacote instalado (em modo
    editável, aponta para a raiz do repositório) e pode ser sobrescrito
    por PAPALEGUS_DATASETS_DIR.
    """
    env = os.environ.get("PAPALEGUS_DATASETS_DIR")
    if env:
        return Path(env)
    repo_root = Path(papalegus.__file__).resolve().parent.parent
    return repo_root / "datasets"


def _load_df(name: str):
    path = datasets_dir() / f"{name}.csv"
    if not path.is_file():
        raise ValueError(
            f"Dataset '{name}' não encontrado. Disponíveis: {list_dataset_names()}"
        )
    return PandasDataLoader().load_data(DataSourceConfig(path=str(path)))


def list_dataset_names() -> list[str]:
    d = datasets_dir()
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.csv"))


def dataset_info(name: str) -> DatasetInfo:
    df = _load_df(name)
    columns = [
        ColumnInfo(
            name=str(col),
            dtype=str(df[col].dtype),
            n_unique=int(df[col].nunique()),
            n_missing=int(df[col].isna().sum()),
        )
        for col in df.columns
    ]
    binary = [str(col) for col in df.columns if df[col].nunique() == 2]
    return DatasetInfo(
        name=name,
        n_rows=len(df),
        n_columns=int(df.shape[1]),
        columns=columns,
        binary_targets=binary,
    )


def run_training(
    model: str,
    dataset: str,
    target_column: str,
    kernel: str = "rbf",
    kernel_params: dict | None = None,
    tikhonov_regularization: float | None = None,
    algorithm_params: dict | None = None,
    test_size: float = 0.3,
    max_rows: int = 5000,
    random_state: int = 42,
) -> TrainingReport:
    """Carrega, prepara, treina e avalia um modelo.

    Lança ValueError (ou outra) com mensagem legível quando algo é
    inválido; a camada de tool traduz para ToolError.
    """
    # 1) Dados (teto de amostragem para iterações rápidas do agente)
    df = _load_df(dataset)
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=random_state)

    # 2) Features numéricas + alvo
    if target_column not in df.columns:
        raise ValueError(
            f"Coluna '{target_column}' não existe. Colunas: {list(df.columns)}"
        )
    features = df.drop(columns=[target_column]).select_dtypes(include=[np.number])
    dropped = [
        str(c) for c in df.columns if c != target_column and c not in features.columns
    ]
    if features.shape[1] == 0:
        raise ValueError("Nenhuma coluna numérica de feature encontrada.")
    X = features.to_numpy(dtype=np.float64)
    y_raw = df[target_column].to_numpy()

    # 3) Labels: os modelos assumem classes em -1/+1
    classes = np.unique(y_raw)
    if len(classes) != 2:
        raise ValueError(
            f"Alvo '{target_column}' não é binário (valores: {classes.tolist()}). "
            "Esta versão suporta apenas classificação binária."
        )
    label_map = {str(classes[0]): "-1", str(classes[1]): "1"}
    y = np.where(y_raw == classes[0], -1.0, 1.0)

    # 4) Split estratificado + escala (o scaler aprende SÓ com o treino)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    # 5) Construção pela API pública (registry do M0)
    constructor_kwargs: dict = {}
    if tikhonov_regularization is not None:
        constructor_kwargs["tikhonov_regularization"] = tikhonov_regularization
    constructor_kwargs.update(kernel_params or {})
    model_obj = papalegus.build_model(model, kernel=kernel, **constructor_kwargs)

    # 6) fit: introspecção da assinatura — cada modelo aceita params próprios
    fit_params = set(inspect.signature(model_obj.fit).parameters)
    usable = {k: v for k, v in (algorithm_params or {}).items() if k in fit_params}
    ignored = sorted(set(algorithm_params or {}) - set(usable))

    t0 = time.perf_counter()
    model_obj.fit(X_train, y_train, **usable)
    train_time = time.perf_counter() - t0

    # 7) Esparsidade: todos os 5 modelos expõem self.alphas após o fit
    n_support = None
    sparsity = None
    alphas = getattr(model_obj, "alphas", None)
    if alphas is not None:
        alphas = np.ravel(np.asarray(alphas, dtype=np.float64))
        n_support = int(np.count_nonzero(np.abs(alphas) > SPARSITY_EPS))
        sparsity = n_support / len(alphas) if len(alphas) else None

    # 8) Avaliação (NaN não é JSON -> None)
    y_pred = model_obj.predict(X_test)
    metrics_raw = ClassificationEvaluator().evaluate(y_test, y_pred)["metrics"]
    metrics = {k: (None if v != v else float(v)) for k, v in metrics_raw.items()}

    return TrainingReport(
        model=model,
        dataset=dataset,
        kernel=kernel,
        n_samples=len(df),
        n_features=int(features.shape[1]),
        dropped_columns=dropped,
        label_map=label_map,
        n_support=n_support,
        sparsity=sparsity,
        train_time_seconds=float(train_time),
        metrics=metrics,
        ignored_algorithm_params=ignored,
    )


def run_comparison(
    models: list[str] | None,
    dataset: str,
    target_column: str,
    **train_kwargs,
) -> ComparisonReport:
    """Benchmark: cada modelo em try/except ISOLADO — a falha de um
    (ex.: o bug conhecido do FSLM) vira uma linha "erro: ..." sem
    interromper os demais."""
    model_names = models or sorted(papalegus.MODEL_REGISTRY)
    rows: list[ComparisonRow] = []
    n_samples = 0
    for name in model_names:
        try:
            report = run_training(
                model=name,
                dataset=dataset,
                target_column=target_column,
                **train_kwargs,
            )
            n_samples = n_samples or report.n_samples
            rows.append(
                ComparisonRow(
                    model=name,
                    status="ok",
                    accuracy=report.metrics.get("accuracy"),
                    train_time_seconds=report.train_time_seconds,
                    sparsity=report.sparsity,
                    n_support=report.n_support,
                )
            )
        except Exception as e:  # isolamento intencional de falhas por modelo
            rows.append(ComparisonRow(model=name, status=f"erro: {e}"))
    return ComparisonReport(
        dataset=dataset,
        kernel=str(train_kwargs.get("kernel", "rbf")),
        n_samples=n_samples,
        rows=rows,
    )
