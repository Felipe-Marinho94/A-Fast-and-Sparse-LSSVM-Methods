"""Script para desenvolvimento de abstrações/contratos
dos elementos do projeto"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, TypeVar

Data = TypeVar("Data")
Output = TypeVar("Output")


class Model(ABC):
    """Abstração/Contrato para modelos"""

    @abstractmethod
    def fit(self, X: Data, y: Data) -> Output: ...

    @abstractmethod
    def predict(self, X: Data, y: Data) -> Output: ...


class Evaluator(ABC):
    """Abstração/Contrato para Avaliador"""

    @abstractmethod
    def evaluate(self, target: Data, estimated: Data) -> Output: ...


@dataclass
class DataSourceConfig:
    """Classe para configuração carregamento de dados"""

    path: str
    storage_options: dict[str, Any] | None = None


class DataLoader(ABC):
    """Abstração/Contrato para carregamento de dados"""

    @abstractmethod
    def load_data(self, config: DataSourceConfig) -> Data: ...


class Optimizer(ABC):
    """Abstração/Contrato para implementação de otimizadores"""

    @abstractmethod
    def optimize(self, optimize_options: dict[str, Any] | None = None) -> Output: ...


class Factorizer(ABC):
    """Abstração/Contrato para fatoração de matrizes"""

    @abstractmethod
    def factorize(self, matrix: Data) -> Output: ...
