import pathlib

ROOT_DIR = pathlib.Path(__file__).parent.parent.parent

BACKEND_DIR = ROOT_DIR / "backend"
SRC_DIR = BACKEND_DIR / "src"
CONFIG_DIR = SRC_DIR / "config"
APP_DIR = SRC_DIR / "app"

DATA_DIR = ROOT_DIR / "data"
