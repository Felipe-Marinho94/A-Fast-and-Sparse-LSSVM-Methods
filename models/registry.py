"""Script para registry dos tipos de modelos,
espelhando o padrão de kernel/registry.py"""

from contracts.base import Model
from models.dual.SCG_LSSVM.classifier import SpectralGradientConjugateClassifier
from models.dual.TCSMO_LSSVM.classifier import ThreeTermConjugateSMOClassifier
from models.primal.FSLM_LSSVM.classifier import FixedSizedLMClassifier
from models.primal.LSSVM_ADMM.classifier import PrimalLassoClassifier
from models.primal.RFSLM_LSSVM.classifier import ReducedFixedSizedLMClassifier

MODEL_REGISTRY = {
    "tcsmo_lssvm": ThreeTermConjugateSMOClassifier,
    "scg_lssvm": SpectralGradientConjugateClassifier,
    "fslm_lssvm": FixedSizedLMClassifier,
    "rfslm_lssvm": ReducedFixedSizedLMClassifier,
    "lssvm_admm": PrimalLassoClassifier,
}


def build_model(model: str, **model_params) -> Model:
    """Função de construção de modelos a partir do registro.

    Os parâmetros são repassados diretamente ao construtor da classe:
    ex.: build_model('scg_lssvm', kernel='rbf', gamma=0.5)
    """
    if model.lower() not in list(MODEL_REGISTRY.keys()):
        raise ValueError(
            f"Modelo {model} não registrado. Disponíveis: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[model.lower()](**model_params)
