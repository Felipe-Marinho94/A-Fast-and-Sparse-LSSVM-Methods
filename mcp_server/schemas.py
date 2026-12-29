"""Modelos Pydantic de saída (structured output) do servidor.

A anotação de RETORNO de uma tool (ex.: -> TrainingReport) é o que o SDK
usa para gerar o output_schema publicado no tools/list e para validar o
resultado antes de enviá-lo. Por isso os campos devem ser JSON-safe:
sem NDArray, sem NaN (JSON não tem NaN).
"""

from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    n_unique: int
    n_missing: int


class DatasetInfo(BaseModel):
    name: str
    n_rows: int
    n_columns: int
    columns: list[ColumnInfo]
    binary_targets: list[str] = Field(
        description="Colunas com exatamente 2 valores únicos (candidatas a alvo de classificação)"
    )


class TrainingReport(BaseModel):
    model: str
    dataset: str
    kernel: str
    n_samples: int = Field(description="Linhas efetivamente usadas (após max_rows)")
    n_features: int
    dropped_columns: list[str] = Field(description="Colunas não numéricas ignoradas")
    label_map: dict[str, str] = Field(
        description="Mapeamento das labels originais para -1/+1"
    )
    n_support: int | None = Field(description="Nº de vetores de suporte após o treino")
    sparsity: float | None = Field(
        description="Fração do treino que virou vetor de suporte"
    )
    train_time_seconds: float
    metrics: dict[str, float | None]
    ignored_algorithm_params: list[str] = Field(
        description="Parâmetros de fit informados mas não aceitos por este modelo"
    )


class ComparisonRow(BaseModel):
    model: str
    status: str = Field(description="'ok' ou 'erro: <mensagem>'")
    accuracy: float | None = None
    train_time_seconds: float | None = None
    sparsity: float | None = None
    n_support: int | None = None


class ComparisonReport(BaseModel):
    dataset: str
    kernel: str
    n_samples: int
    rows: list[ComparisonRow]
