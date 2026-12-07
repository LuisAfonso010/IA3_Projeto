"""Testes do sistema multiagente (CrewAI, modo offline sem LLM real)."""
import pytest

from src.agents import tools
from src.agents.agents import Orquestrador
from src.agents.llm import TemplateBackend
from src.agents.simulator import cenario
from src.agents.skills import carregar_skills


@pytest.fixture(scope="module")
def orq():
    return Orquestrador(backend=TemplateBackend())


def test_skills_carregadas_com_descricao():
    s = carregar_skills()
    assert {"classificar_transacao", "analisar_lote", "relatorio_diario"} <= set(s)
    assert all(v["descricao"] for v in s.values())


def test_ataque_gera_mais_alertas_que_dia_normal(orq):
    normal = orq.processar_lote(cenario("dia_normal", 1500), guardar=False)["factos"]["n_alertas"]
    ataque = orq.processar_lote(cenario("ataque", 1500), guardar=False)["factos"]["n_alertas"]
    assert ataque > normal


def test_relatorio_contem_factos_verificados(orq):
    r = orq.processar_lote(cenario("ataque", 1500), guardar=False)
    assert str(r["factos"]["n_transacoes"]) in r["relatorio"] and "Factos (verificados" in r["relatorio"]
    assert "Foram analisadas" in r["relatorio"]


def test_gravidade_limiares():
    assert (tools.gravidade(0.95), tools.gravidade(0.75), tools.gravidade(0.55)) == ("CRÍTICO", "ALTO", "MÉDIO")
