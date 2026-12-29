"""Pacote de topo da lib papalegus.

Reexporta a API pública para que o usuário não precise conhecer
a estrutura interna (models.dual.TCSMO_LSSVM.classifier etc.):

    from papalegus import TCSMOLSSVM
    from papalegus import build_model
"""

__version__ = "0.1.0"

from kernel.registry import KERNEL_REGISTRY, build_kernel
from models.dual.SCG_LSSVM.classifier import (
    SpectralGradientConjugateClassifier as SCGLSSVM,
)
from models.dual.TCSMO_LSSVM.classifier import (
    ThreeTermConjugateSMOClassifier as TCSMOLSSVM,
)
from models.primal.FSLM_LSSVM.classifier import FixedSizedLMClassifier as FSLMLSSVM
from models.primal.LSSVM_ADMM.classifier import PrimalLassoClassifier as LSSVMADMM
from models.primal.RFSLM_LSSVM.classifier import (
    ReducedFixedSizedLMClassifier as RFSLMLSSVM,
)
from models.registry import MODEL_REGISTRY, build_model

__all__ = [
    "FSLMLSSVM",
    "KERNEL_REGISTRY",
    "LSSVMADMM",
    "MODEL_REGISTRY",
    "RFSLMLSSVM",
    "SCGLSSVM",
    "TCSMOLSSVM",
    "__version__",
    "build_kernel",
    "build_model",
]
