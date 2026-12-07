"""Sistema multiagente com CrewAI + Hugging Face.

O Flow controla a ordem Classificador -> Analista -> Relator. A classificação e as contas são
Python determinístico; o Relator é um agente CrewAI que usa o LLM local para redigir o resumo.
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

import pandas as pd
from crewai import Agent, BaseLLM, Crew, Task
from crewai.flow.flow import Flow, listen, start

from src.config import PROJECT_ROOT
from src.agents import tools
from src.agents.llm import SYSTEM_PROMPT, LLMBackend, TemplateBackend, get_backend
from src.agents.output import emitir
from src.agents.skills import carregar_skills

REPORTS = PROJECT_ROOT / "reports"


class LLMLocal(BaseLLM):
    """Liga o CrewAI ao backend local (Hugging Face Transformers ou modo offline)."""

    def __init__(self, backend: LLMBackend):
        super().__init__(model=backend.nome)
        object.__setattr__(self, "_backend", backend)

    def call(self, messages, *args, **kwargs) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        prompt = "\n".join(m["content"] for m in messages if m["role"] != "system")
        return self._backend.gerar(prompt, system=f"{SYSTEM_PROMPT}\n{system}")


def _tabela(factos: dict) -> str:
    return "\n".join(f"| {k} | {v} |" for k, v in factos.items() if k not in ("top_alertas", "simulacao"))


def _top(factos: dict) -> str:
    linhas = [f"- #{a['id']}: {a['prob_%']}% | {a['valor']} EUR | {a['hora']}h | {a['gravidade']}"
              for a in factos["top_alertas"]]
    return "\n".join(linhas) or "- sem alertas"


def _numeros_ok(texto: str, factos: dict) -> bool:
    """Guardrail: rejeita moeda errada ou números que não existem nos factos."""
    def nums(t):
        return {float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", t)}
    validos = nums(json.dumps(factos, ensure_ascii=False)) | {1.0, 2.0, 3.0}
    return "R$" not in texto and "$" not in texto and nums(texto) <= validos


class FluxoFraude(Flow):
    def __init__(self, df: pd.DataFrame, backend: LLMBackend, saida=()):
        super().__init__(suppress_flow_events=True)
        object.__setattr__(self, "_ctx", {"df": df, "backend": backend, "saida": saida, "trace": {}})

    @start()
    def classificar(self):
        c = self._ctx
        c["modelo"] = tools.cartao_modelo()
        res = tools.classificar_lote(c["df"])
        c["trace"]["Classificador"] = f"classificou {len(res)} transações ({int(res['previsao'].sum())} alertas)"
        emitir("Classificador", f"- {c['trace']['Classificador']}\n- Modelo: {c['modelo']['modelo']['nome']} "
                                f"(limiar {c['modelo']['limiar']})", c["saida"], 1)
        return res

    @listen(classificar)
    def analisar(self, res):
        c = self._ctx
        factos = tools.analisar_lote(res)
        c["factos"] = factos
        c["trace"]["Analista"] = f"gerou factos: {factos['n_alertas']} alertas, {factos['valor_em_risco']} EUR em risco"
        emitir("Analista", f"| Métrica | Valor |\n|---|---|\n{_tabela(factos)}\n\nTop alertas:\n{_top(factos)}",
               c["saida"], 2)
        return factos

    @listen(analisar)
    def relatar(self, factos):
        c = self._ctx
        dados = json.dumps({k: v for k, v in factos.items() if k != "top_alertas"}, ensure_ascii=False)
        relator = Agent(role="Relator de fraude", goal="Resumir os factos em português europeu",
                        backstory="Analista de fraude de um banco.", llm=LLMLocal(c["backend"]),
                        allow_delegation=False, max_iter=1, verbose=False)
        # as chavetas vão por input para o CrewAI não as tratar como variáveis
        tarefa = Task(description="Escreve 3 frases curtas a resumir estes factos. Copia os números EXATAMENTE, "
                                  "a moeda é sempre euros (nunca R$ nem dólares), não faças contas nem inventes valores.\n{linhas}\nJSON: {dados}",
                      expected_output="Resumo curto em português europeu.", agent=relator)
        linhas = "\n".join([f"- Transações analisadas: {factos['n_transacoes']}",
                            f"- Alertas de fraude: {factos['n_alertas']}",
                            f"- Valor total movimentado: {factos['valor_total']} euros",
                            f"- Valor em risco nos alertas: {factos['valor_em_risco']} euros",
                            f"- Hora com mais alertas: {factos['hora_pico_alertas']}h"])
        narrativa = Crew(agents=[relator], tasks=[tarefa], verbose=False).kickoff(
            inputs={"dados": dados, "linhas": linhas}).raw
        autor = c["backend"].nome
        if not _numeros_ok(narrativa, factos):
            narrativa = TemplateBackend().gerar(dados)
            autor = "template-offline (texto do LLM rejeitado: números ou moeda errados)"
        md = (f"# Relatório diário de fraude - {date.today().isoformat()}\n\n"
              f"*Modelo: {c['modelo']['modelo']['nome']} | Gerado por: CrewAI + {autor}*\n\n"
              f"## Resumo\n{narrativa}\n\n## Factos (verificados, não gerados pelo LLM)\n| Métrica | Valor |\n|---|---|\n"
              f"{_tabela(factos)}\n\n## Top alertas\n{_top(factos)}\n")
        c["trace"]["Relator"] = f"relatório gerado com CrewAI + {autor}"
        emitir("Relator", md, c["saida"], 3)
        return md


class Orquestrador:
    def __init__(self, backend: LLMBackend | None = None):
        self.skills = carregar_skills()
        self.backend = backend or get_backend()

    def processar_lote(self, df: pd.DataFrame, guardar: bool = True, saida=()) -> dict:
        """saida: destinos dos relatórios de cada agente, ex.: ("terminal", "ficheiro")."""
        fluxo = FluxoFraude(df, self.backend, saida)
        with ThreadPoolExecutor(1) as ex:  # o Jupyter já tem um event loop ativo
            relatorio = ex.submit(fluxo.kickoff).result()
        if guardar:
            REPORTS.mkdir(exist_ok=True)
            (REPORTS / f"relatorio_{date.today().isoformat()}.md").write_text(relatorio, encoding="utf-8")
        return {"factos": fluxo._ctx["factos"], "relatorio": relatorio, "trace": fluxo._ctx["trace"]}
