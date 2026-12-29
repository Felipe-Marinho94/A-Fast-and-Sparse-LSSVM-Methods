"""Testes da API pública: registry de modelos e exports de topo"""

import pytest
from papalegus import (
    FSLMLSSVM,
    KERNEL_REGISTRY,
    LSSVMADMM,
    MODEL_REGISTRY,
    RFSLMLSSVM,
    SCGLSSVM,
    TCSMOLSSVM,
    build_model,
)

from contracts.base import Model
from models.dual.TCSMO_LSSVM.classifier import ThreeTermConjugateSMOClassifier
from models.primal.LSSVM_ADMM.classifier import PrimalLassoClassifier


def test_registry_tem_cinco_modelos():
    """O registro deve conter exatamente os 5 algoritmos implementados"""
    assert set(MODEL_REGISTRY) == {
        "tcsmo_lssvm",
        "scg_lssvm",
        "fslm_lssvm",
        "rfslm_lssvm",
        "lssvm_admm",
    }


def test_build_model_retorna_classe_registrada():
    """build_model deve instanciar a classe correspondente à chave"""
    model = build_model("tcsmo_lssvm")
    assert isinstance(model, ThreeTermConjugateSMOClassifier)


def test_build_model_nao_distingue_caixa():
    """A busca no registro deve ser case-insensitive, como no build_kernel"""
    model = build_model("TCSMO_LSSVM")
    assert isinstance(model, ThreeTermConjugateSMOClassifier)


def test_build_model_repassa_parametros_ao_construtor():
    """kernel= e **kernel_params devem chegar ao construtor da classe"""
    model = build_model("scg_lssvm", kernel="linear", tikhonov_regularization=0.5)
    assert model.tikhonov_regularization == 0.5
    assert model.kernel.__class__.__name__ == "LinearKernel"


def test_build_model_invalido_lanca_value_error():
    """Nome desconhecido deve falhar com mensagem listando os disponíveis"""
    with pytest.raises(ValueError, match="não registrado"):
        build_model("nao_existe")


def test_aliases_de_topo_pontam_para_as_mesmas_clases():
    """Os exports de topo devem ser AS MESMAS classes (identidade, não cópia)"""
    assert TCSMOLSSVM is ThreeTermConjugateSMOClassifier
    assert LSSVMADMM is PrimalLassoClassifier
    for cls in (TCSMOLSSVM, SCGLSSVM, FSLMLSSVM, RFSLMLSSVM, LSSVMADMM):
        assert isinstance(cls, type)


@pytest.mark.parametrize("kernel_name", sorted(KERNEL_REGISTRY))
@pytest.mark.parametrize("model_name", sorted(MODEL_REGISTRY))
def test_toda_combinacao_modelo_kernel_construi(model_name, kernel_name):
    """Matriz completa: todo modelo deve aceitar todo kernel na construção.

    É o teste que impede a regressão do bug em que kernel='linear'
    quebrava (LinearKernel não tinha __init__).
    """
    model = build_model(model_name, kernel=kernel_name)
    assert isinstance(model, Model)
    assert isinstance(model.kernel, object) and model.kernel is not None
