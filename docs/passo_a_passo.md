# 1. Visão Geral da Arquitetura

O projeto **Water Potability Classifier** foi desenhado seguindo princípios de **Engenharia de Machine Learning (MLOps)** e **Code Quality**. Ele não é apenas um script de treinamento, mas uma aplicação modular, testável e pronta para escalar.

A arquitetura separa claramente responsabilidades:

*   **Configuração (`src.config`):** Centraliza todos os parâmetros (hiperparâmetros, caminhos, configurações de MLflow) usando `Pydantic` e arquivos `YAML`. Isso elimina "números mágicos" no código.
*   **Camada de Dados (`src.data_loader`):** Responsável por carregar, validar e limpar os dados brutos. Isolamento que facilita a substituição da fonte de dados no futuro.
*   **Camada de Treinamento (`src.trainer`):** Encapsula a lógica de Machine Learning e a integração com o MLflow (Tracking e Registry).
*   **Orquestração (`main.py`):** O ponto de entrada que une os componentes.

## 1.1 Fluxo Operacional (Diagrama)
O diagrama abaixo ilustra como os scripts interagem e como o MLflow captura o ciclo de vida do modelo.

![Fluxo Operacional](img/diagrama.png)

**Tecnologias Utilizadas:**
*   **Linguagem:** Python 3.10+
*   **Gerenciador de Dependências:** Poetry
*   **MLOps:** MLflow (Tracking + Registry com SQLite)
*   **Qualidade:** Ruff (Linter/Formatter), Pre-commit, Pytest
*   **Versionamento:** Bump2version

---

# 2. Estratégia MLOps e WSL

## 2.1 MLflow Registry Local
Para simular um ambiente profissional de produção sem a necessidade de servidores externos, utilizamos o **MLflow Registry** com um backend **SQLite** local.

Isso nos permite:
1.  **Versionar Modelos:** Criar versões (v1, v2) imutáveis do modelo.
2.  **Gerenciar Estágios:** Promover modelos para "Staging" ou "Production".

## 2.2 Desafio WSL (Windows Subsystem for Linux)
O SQLite possui limitações conhecidas de *file locking* ao operar em sistemas de arquivos montados do Windows (`/mnt/c`, `/mnt/f`) através do WSL. Isso causa `sqlite3.OperationalError: disk I/O error`.

**Solução Arquitetural:**
Configuramos a `tracking_uri` para apontar para o sistema de arquivos nativo do Linux (ex: `/tmp/` ou `/home/`), garantindo performance e integridade dos dados durante o treinamento.

---

# 3. Contrato de Dados

## 3.1 Input (Dataset)
O sistema espera um arquivo CSV (`water_potability.csv`) contendo colunas físico-químicas da água.

| Coluna | Tipo | Descrição |
| :--- | :--- | :--- |
| `ph` | float | pH da água (0-14) |
| `Hardness` | float | Dureza da água |
| `Solids` | float | Total de sólidos dissolvidos |
| `Chloramines` | float | Quantidade de cloraminas |
| `Sulfate` | float | Quantidade de sulfatos |
| `Conductivity` | float | Condutividade elétrica |
| `Organic_carbon` | float | Carbono orgânico |
| `Trihalomethanes` | float | Trihalometanos |
| `Turbidity` | float | Turbidez |
| `Potability` | int (Target) | 0 (Não Potável) ou 1 (Potável) |

## 3.2 Output (MLflow Artifacts)
Cada execução bem-sucedida gera no MLflow:
1.  **Parâmetros:** Configurações usadas (`n_estimators`, `random_state`, etc).
2.  **Métricas:** `accuracy`, `precision`, `recall`, `f1_score`.
3.  **Modelo:** Arquivo `model.pkl` (formato pickle) com a Assinatura (Signature) e Exemplo de Entrada (Input Example).
4.  **Registro:** Uma nova versão no Model Registry ("WaterPotabilityModel").

---

# 4. Estrutura de Diretórios

```text
agua_potavel/
├── .bumpversion.cfg        # Configuração de versionamento automático
├── .pre-commit-config.yaml # Hooks de git para qualidade de código
├── config.yml              # Arquivo de configuração (Parâmetros)
├── Makefile                # Automação de comandos (install, test, run)
├── pyproject.toml          # Dependências do Poetry
├── README.md               # Documentação rápida
├── main.py                 # Orquestrador principal
├── data/                   # Pasta para o dataset (ignorada no git)
│   └── water_potability.csv
├── docs/                   # Documentação detalhada
│   ├── enunciado.md
│   └── passo_a_passo.md
├── src/                    # Código Fonte
│   ├── __init__.py
│   ├── config.py           # Modelos Pydantic
│   ├── data_loader.py      # Carregamento de dados
│   └── trainer.py          # Lógica de ML
└── tests/                  # Testes Unitários
    ├── __init__.py
    └── test_pipeline.py
```

### 5.1 config.yml
Este arquivo controla todo o experimento. **Para testar novos cenários, altere a seção `model`**.

```yaml
project:
  name: "water-potability-classifier"
  description: "MLflow Registry with SQLite backend"

mlflow:
  # WSL Fix: Usamos /tmp para evitar file locking do SQLite no Windows
  tracking_uri: "sqlite:////tmp/mlflow_agua.db"
  experiment_name: "water_potability_experiment"
  registered_model_name: "WaterPotabilityModel"

data:
  filepath: "data/water_potability.csv"
  test_size: 0.2        # % do dataset usado para teste (ex: 0.2 = 20%)
  random_state: 42      # Semente para reprodutibilidade

# --- HIPERPARÂMETROS DO MODELO ---
# Altere estes valores para tentar melhorar a acurácia!
model:
  n_estimators: 100     # Número de árvores na floresta (ex: tente 200, 500)
  max_depth: 10         # Profundidade máxima das árvores (ex: tente 20, None)
```

### 5.2 pyproject.toml
Define as dependências do projeto. Note o uso de versões estritas.

```toml
[tool.poetry]
name = "agua-potavel"
version = "0.1.0"
description = "Water Potability Classification with MLflow Registry and SQLite"
authors = ["Prof Saulo Santos"]
package-mode = false

[tool.poetry.dependencies]
python = ">=3.10,<4.0"
pandas = "^2.0.0"
scikit-learn = "^1.3.0"
mlflow = ">=2.8.1,<3.0.0"
pydantic = "^2.0.0"
pyyaml = "^6.0"
omegaconf = "^2.3.0"

[tool.poetry.group.dev.dependencies]
pytest = "^8.0.0"
ruff = "^0.1.0"
pre-commit = "^3.5.0"
bump2version = "^1.0.1"
ipykernel = "^6.29.0"

[tool.ruff]
line-length = 88
target-version = "py310"
```

### 5.2 Makefile
Automação de tarefas repetitivas.

```makefile
.PHONY: install test lint clean format

install:
	poetry install

test:
	poetry run pytest

lint:
	poetry run ruff check .
	poetry run ruff format . --check

format:
	poetry run ruff format .

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ mlruns
```

---

# 6. Código-Fonte Detalhado

### 6.1 src/config.py
Define a estrutura esperada do arquivo YAML usando Pydantic. Isso valida os tipos (int, float, str) antes da execução começar.

```python
from pydantic import BaseModel
import yaml

class ProjectConfig(BaseModel):
    name: str
    description: str

class MLflowConfig(BaseModel):
    tracking_uri: str
    experiment_name: str
    registered_model_name: str

class DataConfig(BaseModel):
    filepath: str
    test_size: float
    random_state: int

class ModelConfig(BaseModel):
    n_estimators: int
    max_depth: int

class AppConfig(BaseModel):
    project: ProjectConfig
    mlflow: MLflowConfig
    data: DataConfig
    model: ModelConfig

def load_config(config_path: str = "config.yml") -> AppConfig:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)
    return AppConfig(**config_dict)
```

### 6.2 src/data_loader.py
Responsável por interagir com o sistema de arquivos e limpar os dados. Aqui implementamos uma limpeza básica (drop rows), mas poderia ser expandido para incluir Imputação ou Feature Engineering.

```python
import pandas as pd
import os
from src.config import DataConfig

class DataLoader:
    def __init__(self, config: DataConfig):
        self.config = config

    def load_data(self) -> pd.DataFrame:
        if not os.path.exists(self.config.filepath):
            raise FileNotFoundError(
                f"Dataset not found at: {self.config.filepath}\n"
                "Please download 'water_potability.csv' from Kaggle."
            )
        
        print(f"Loading data from {self.config.filepath}...")
        df = pd.read_csv(self.config.filepath)
        
        # Estratégia simples: Remover linhas com valores nulos
        df = df.dropna()
        
        return df
```

### 6.3 src/trainer.py
O coração do projeto. Responsável por:
1.  Configurar o MLflow.
2.  Dividir dados em treino/teste.
3.  Treinar o modelo.
4.  Logar métricas e registrar o modelo.
5.  **Inferência de Assinatura**: Crucial para evitar warnings e garantir contratos de input no MLflow.

```python
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.config import AppConfig

class ModelTrainer:
    def __init__(self, config: AppConfig):
        self.config = config

    def train(self, df):
        print("Configuring MLflow...")
        mlflow.set_tracking_uri(self.config.mlflow.tracking_uri)
        mlflow.set_experiment(self.config.mlflow.experiment_name)

        if "Potability" not in df.columns:
             raise ValueError("Column 'Potability' not found in dataset")
             
        X = df.drop("Potability", axis=1)
        y = df["Potability"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config.data.test_size,
            random_state=self.config.data.random_state
        )

        print(f"Starting MLflow run: {self.config.mlflow.experiment_name}")
        with mlflow.start_run():
            # 1. Log Parametros
            mlflow.log_params(self.config.model.model_dump())
            mlflow.log_param("test_size", self.config.data.test_size)

            # 2. Treinar Modelo
            model = RandomForestClassifier(
                n_estimators=self.config.model.n_estimators,
                max_depth=self.config.model.max_depth,
                random_state=self.config.data.random_state
            )
            model.fit(X_train, y_train)

            # 3. Métricas
            y_pred = model.predict(X_test)
            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1_score": f1_score(y_test, y_pred)
            }
            mlflow.log_metrics(metrics)

            # 4. Registrar Modelo com Assinatura
            print(f"Registering model as: {self.config.mlflow.registered_model_name}")
            
            signature = infer_signature(X_train, y_pred)
            input_example = X_train.head(5)

            mlflow.sklearn.log_model(
                model, 
                "model",
                registered_model_name=self.config.mlflow.registered_model_name,
                signature=signature,
                input_example=input_example
            )
```

### 6.4 main.py
Ponto de entrada simples e direto.

```python
from src.config import load_config
from src.data_loader import DataLoader
from src.trainer import ModelTrainer

def main():
    try:
        config = load_config("config.yml")
        loader = DataLoader(config.data)
        df = loader.load_data()
        
        trainer = ModelTrainer(config)
        trainer.train(df)

    except Exception as e:
        print(f"An error occurred: {e}")
        exit(1)

if __name__ == "__main__":
    main()
```

### 6.5 tests/test_pipeline.py
Garante a qualidade do código testando:
1.  **Carregamento de Config:** Se o YAML respeita o schema Pydantic.
2.  **Data Loader:** Se carrega corretamente um CSV mockado e falha graciosamente se o arquivo não existir.

```python
import pytest
import pandas as pd
import os
from src.config import load_config, AppConfig
from src.data_loader import DataLoader


# 1. Test Configuration Loading
def test_load_config():
    """Ensure config.yml is loaded correctly and matches Pydantic schema."""
    config = load_config("config.yml")
    assert isinstance(config, AppConfig)
    assert config.project.name == "water-potability-classifier"
    assert config.model.n_estimators > 0


# 2. Test Data Loader (Mocking)
@pytest.fixture
def mock_csv(tmp_path):
    """Create a dummy CSV file for testing."""
    df = pd.DataFrame(
        {"ph": [7.0, 8.1, 6.5], "Hardness": [200, 210, 190], "Potability": [0, 1, 0]}
    )
    filepath = tmp_path / "test_data.csv"
    df.to_csv(filepath, index=False)
    return str(filepath)


def test_data_loader(mock_csv):
    """Ensure DataLoader reads and cleans data correctly."""
    # Create a mock config with the temporary file path
    config = load_config("config.yml")
    config.data.filepath = mock_csv

    loader = DataLoader(config.data)
    df = loader.load_data()

    assert not df.empty
    assert "Potability" in df.columns
    assert len(df) == 3


# 3. Test Missing File Error
def test_data_loader_missing_file():
    """Ensure DataLoader raises FileNotFoundError for non-existent files."""
    config = load_config("config.yml")
    config.data.filepath = "non_existent_file.csv"

    loader = DataLoader(config.data)

    with pytest.raises(FileNotFoundError):
        loader.load_data()
```

---

# 7. Guia Operacional

### 7.1 Instalação
Garanta que seu ambiente está pronto.

```bash
# 1. Clonar/Entrar na pasta
cd agua_potavel

# 2. Instalar dependências
poetry install
```

### 7.2 Dataset
O dataset deve ser baixado manualmente e colocado em `data/water_potability.csv`.

### 7.3 Execução
Para treinar e registrar o modelo:

```bash
poetry run python main.py
```

### 7.4 Verificação (Testes)
Para rodar os testes unitários criados em `tests/test_pipeline.py`:

```bash
make test
# output esperado: 3 passed
```

### 7.5 Visualização (MLflow UI)
Para ver os resultados e o Model Registry:

```bash
# Lembre-se de apontar para o banco correto conforme seu config.yml
# Se estiver no WSL (usando /tmp):
poetry run mlflow ui --backend-store-uri sqlite:////tmp/mlflow_agua.db
```
Acesse `http://127.0.0.1:5000` no navegador.
