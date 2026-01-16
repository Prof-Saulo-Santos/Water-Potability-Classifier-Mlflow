# Water Potability Classifier (MLOps Edition) 🌊

> **Projeto de Engenharia de Machine Learning** demonstrando o ciclo completo de desenvolvimento, da exploração ao deploy profissional com MLflow.

![MLflow](https://img.shields.io/badge/MLflow-Tracking_%26_Registry-blue)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Poetry](https://img.shields.io/badge/Poetry-Dependency_Manager-blueviolet)
![Ruff](https://img.shields.io/badge/Ruff-Linter-black)

---
# 1. Visão Geral da Arquitetura

O projeto **Water Potability Classifier** foi desenhado seguindo princípios de **Engenharia de Machine Learning (MLOps)** e **Code Quality**. Ele não é apenas um script de treinamento, mas uma aplicação modular, testável e pronta para escalar.

A arquitetura separa claramente responsabilidades:

*   **Configuração (`src.config`):** Centraliza todos os parâmetros (hiperparâmetros, caminhos, configurações de MLflow) usando `Pydantic` e arquivos `YAML`. Isso elimina "números mágicos" no código.
*   **Camada de Dados (`src.data_loader`):** Responsável por carregar, validar e limpar os dados brutos. Isolamento que facilita a substituição da fonte de dados no futuro.
*   **Camada de Treinamento (`src.trainer`):** Encapsula a lógica de Machine Learning e a integração com o MLflow (Tracking e Registry).
*   **Orquestração (`main.py`):** O ponto de entrada que une os componentes.

## 1.1 Fluxo Operacional (Diagrama)
O diagrama abaixo ilustra como os scripts interagem e como o MLflow captura o ciclo de vida do modelo.

![Fluxo Operacional](docs/img/diagrama.png)

**Tecnologias Utilizadas:**
*   **Linguagem:** Python 3.10+
*   **Gerenciador de Dependências:** Poetry
*   **MLOps:** MLflow (Tracking + Registry com SQLite)
*   **Qualidade:** Ruff (Linter/Formatter), Pre-commit, Pytest
*   **Versionamento:** Bump2version

---


## 📋 Fase 1: Entendimento do Problema
**Objetivo:** Classificar se uma amostra de água é potável ou não com base em propriedades físico-químicas.

*   **Entrada:** Dataset com pH, Dureza, Sólidos, Clorabinas, etc.
*   **Saída:** Binária (0 = Não Potável, 1 = Potável).
*   **Métrica de Sucesso:** Acurácia > 60% e estabilidade do pipeline.

### 🧪 Fase 2: Exploração e Validação (O Lab)
**Objetivo:** Testar hipóteses rapidamente em um ambiente flexível.

Nesta fase, utilizei Jupyter Notebooks para:
1.  Analisar correlações e distribuição dos dados.
2.  Comparar algoritmos (Logistic Regression vs Random Forest).
3.  Validar a qualidade dos dados (missing values em pH).

📂 **Artefato Gerado:** [`notebooks/01_exploracao.ipynb`](notebooks/01_exploracao.ipynb)
> *Conclusão:* O algoritmo **Random Forest** foi selecionado como candidato oficial.

### 🎯 Fase 3: Decisão Técnica
**Decisão:** Abandonar o notebook como ferramenta de produção.
**Motivo:** Notebooks são difíceis de testar, versionar e integrar em pipelines de CI/CD.

A solução migrou para uma estrutura de **Pacote Python** modular.

### 🏭 Fase 4: Industrialização e Produtização
**Objetivo:** Criar um pipeline robusto, auditável e reprodutível.

Estrutura do projeto com:
*   **Gestão de Dependências:** `poetry` (garantia de ambiente).
*   **Configuração:** `config.yml` + Pydantic (validação de tipos).
*   **Rastreabilidade:** **MLflow Tracking** para logs de experimentos.
*   **Governança:** **MLflow Model Registry** (com SQLite) para versionamento de modelos (v1, v2...).
*   **Qualidade:** Testes unitários (`pytest`) e Linting (`ruff`).

### 🔭 Fase 5: Este projeto reproduz, em escala didática, práticas utilizadas em ambientes profissionais.
O projeto está configurado para permitir a evolução segura.
Qualquer alteração nos hiperparâmetros (via `config.yml`) gera automaticamente uma nova versão no Registry, permitindo comparações históricas sem perder o passado.


### 📚 Reproducibilidade Didática
Quer recriar este projeto do zero para aprender?
Preparei um guia detalhado explicando cada comando, desde o `poetry init` até o deploy.

👉 **[Acesse o Guia Passo a Passo](docs/passo_a_passo.md)**

---

## 🛠️ Como Executar o Projeto (Fase 4)

### 1. Instalação
```bash
cd agua_potavel
poetry install
```

### 2. Configuração (Opcional)
Edite o arquivo `config.yml` para ajustar hiperparâmetros:
```yaml
model:
  n_estimators: 100
  max_depth: 20
```

### 3. Execução do Pipeline
```bash
poetry run python main.py
```
*Isso treinará o modelo e registrará uma nova versão no MLflow.*

### 4. Visualização (MLflow UI)
```bash
# Nota: Uso /tmp no tracking_uri para compatibilidade WSL
poetry run mlflow ui --backend-store-uri sqlite:////tmp/mlflow_agua.db
```

---

## 📂 Estrutura do Repositório

```text
agua_potavel/
├── notebooks/              # (Fase 2) Análises exploratórias
│   └── 01_exploracao.ipynb
├── src/                    # (Fase 4) Código de Produção
│   ├── config.py           # Validação de Configuração
│   ├── data_loader.py      # Ingestão de Dados
│   └── trainer.py          # Pipeline de Treinamento
├── tests/                  # Garantia de Qualidade
├── config.yml              # Controle de Hiperparâmetros
├── main.py                 # Ponto de Entrada
└── docs/                   # Documentação Estendida
    └── passo_a_passo.md    # Manual Técnico Detalhado
```

---
**Author:** Prof. Saulo Santos 
