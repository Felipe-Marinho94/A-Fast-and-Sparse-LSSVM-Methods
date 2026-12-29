"""Script para implementação do cálculo de produtos internos
utilizando o kernel linear"""

import numpy.typing as nptype

from kernel.base import Kernel


class LinearKernel(Kernel):
    """Classe concreta para o cálculo de
    produtos internos em kernel linear"""

    def __init__(self, kernel_params: dict[str, float] | None = None) -> None:
        """O kernel linear não possui parâmetros próprios, mas mantém a
        mesma assinatura de construção dos demais kernels (uniformidade
        do contrato: Kernel(kernel_params=...) funciona para todos)"""
        super().__init__()
        self.kernel_params = kernel_params or {}

    def compute(
        self,
        X: nptype.NDArray,
        Y: nptype.NDArray = None,
        kernel_params: dict[str, float] | None = None,
    ) -> nptype.NDArray:
        if Y is None:
            Y = X
        return X @ Y.T
