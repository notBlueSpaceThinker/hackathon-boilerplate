from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_DIR = SERVICE_DIR.parent
SRC_DIR = SERVICE_DIR / "src"
TESTS_DIR = SERVICE_DIR / "tests"
SCRIPTS_DIR = SERVICE_DIR / "scripts"
DATA_DIR = SERVICE_DIR / "data"
CONFIG_DIR = SRC_DIR / "config"

ENV_PATH = SERVICE_DIR / ".env"
MODELS_YAML_PATH = CONFIG_DIR / "models.yaml"
