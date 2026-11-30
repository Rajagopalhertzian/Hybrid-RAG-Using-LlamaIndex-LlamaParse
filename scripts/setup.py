#!/usr/bin/env python3
"""
RAG Document Q&A Platform — Bootstrap / Setup Script.

This script automates the initial setup of the development environment:
  1. Checks the Python version (>= 3.11 required).
  2. Creates a virtual environment (.venv).
  3. Installs project dependencies (including dev extras).
  4. Copies .env.example → .env if .env does not already exist.
  5. Starts Qdrant via Docker if it is not already running.
  6. Initialises the Qdrant vector-store collection.
  7. Prints a summary with next steps.

Usage:
    python scripts/setup.py
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REQUIRED_PYTHON = (3, 10)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_DIR = PROJECT_ROOT / ".venv"
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"
ENV_FILE = PROJECT_ROOT / ".env"
QDRANT_CONTAINER_NAME = "rag-qdrant-dev"
QDRANT_PORT = 6333
QDRANT_COLLECTION = "documents"
EMBEDDING_DIMENSION = 384


# ---------------------------------------------------------------------------
# Colour helpers (ANSI — works on modern terminals)
# ---------------------------------------------------------------------------

class _C:
    """Minimal ANSI colour codes."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"


def _info(msg: str) -> None:
    print(f"{_C.CYAN}ℹ {msg}{_C.RESET}")


def _ok(msg: str) -> None:
    print(f"{_C.GREEN}✅ {msg}{_C.RESET}")


def _warn(msg: str) -> None:
    print(f"{_C.YELLOW}⚠️  {msg}{_C.RESET}")


def _error(msg: str) -> None:
    print(f"{_C.RED}❌ {msg}{_C.RESET}")


def _header(msg: str) -> None:
    print(f"\n{_C.BOLD}{_C.CYAN}{'=' * 60}")
    print(f"  {msg}")
    print(f"{'=' * 60}{_C.RESET}\n")


# ---------------------------------------------------------------------------
# Step implementations
# ---------------------------------------------------------------------------


def check_python_version() -> None:
    """Verify that the current Python interpreter meets the minimum version."""
    _info(f"Python version: {platform.python_version()}")
    if sys.version_info < REQUIRED_PYTHON:
        _error(
            f"Python {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}+ is required. "
            f"You have {platform.python_version()}."
        )
        sys.exit(1)
    _ok("Python version OK.")


def create_virtualenv() -> None:
    """Create a virtual environment in ``PROJECT_ROOT/.venv`` if absent."""
    if VENV_DIR.exists():
        _ok(f"Virtual environment already exists at {VENV_DIR}")
        return

    _info(f"Creating virtual environment at {VENV_DIR} …")
    subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])
    _ok("Virtual environment created.")


def _venv_python() -> str:
    """Return the path to the venv's Python executable."""
    if platform.system() == "Windows":
        return str(VENV_DIR / "Scripts" / "python.exe")
    return str(VENV_DIR / "bin" / "python")


def _venv_pip() -> str:
    """Return the path to the venv's pip executable."""
    if platform.system() == "Windows":
        return str(VENV_DIR / "Scripts" / "pip.exe")
    return str(VENV_DIR / "bin" / "pip")


def install_dependencies() -> None:
    """Install project dependencies into the virtual environment."""
    _info("Upgrading pip …")
    subprocess.check_call(
        [_venv_python(), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        stdout=subprocess.DEVNULL,
    )

    _info("Installing project dependencies (this may take a few minutes) …")
    subprocess.check_call(
        [_venv_pip(), "install", "-e", f"{PROJECT_ROOT}[dev]"],
    )
    _ok("Dependencies installed.")


def create_env_file() -> None:
    """Copy ``.env.example`` to ``.env`` if it does not already exist."""
    if ENV_FILE.exists():
        _ok(".env already exists — skipping.")
        return

    if not ENV_EXAMPLE.exists():
        _warn(".env.example not found — skipping .env creation.")
        return

    shutil.copy2(ENV_EXAMPLE, ENV_FILE)
    _ok(f".env created from .env.example at {ENV_FILE}")
    _warn("Remember to edit .env with your actual API keys before running the app.")


def _is_docker_available() -> bool:
    """Check if Docker CLI is available."""
    return shutil.which("docker") is not None


def _is_container_running(name: str) -> bool:
    """Check if a Docker container with the given name is running."""
    try:
        result = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() == "true"
    except Exception:  # noqa: BLE001
        return False


def start_qdrant() -> None:
    """Start a Qdrant container via Docker if one is not already running."""
    if not _is_docker_available():
        _warn("Docker is not installed or not in PATH. Skipping Qdrant startup.")
        _warn("Please start Qdrant manually before using the app.")
        return

    if _is_container_running(QDRANT_CONTAINER_NAME):
        _ok(f"Qdrant container '{QDRANT_CONTAINER_NAME}' is already running.")
        return

    _info("Starting Qdrant via Docker …")
    try:
        # Remove stopped container with same name if it exists
        subprocess.run(
            ["docker", "rm", "-f", QDRANT_CONTAINER_NAME],
            capture_output=True,
        )

        subprocess.check_call([
            "docker", "run", "-d",
            "--name", QDRANT_CONTAINER_NAME,
            "-p", f"{QDRANT_PORT}:6333",
            "-p", "6334:6334",
            "-v", "qdrant_dev_data:/qdrant/storage",
            "qdrant/qdrant:latest",
        ])
        _ok(f"Qdrant started on port {QDRANT_PORT}.")
    except subprocess.CalledProcessError:
        _error("Failed to start Qdrant. Please start it manually.")


def initialise_collection() -> None:
    """Create the Qdrant collection if it does not already exist."""
    _info("Initialising Qdrant collection …")
    try:
        # Use httpx (or urllib) to avoid importing qdrant_client at setup time
        import urllib.request
        import urllib.error
        import json

        base = f"http://localhost:{QDRANT_PORT}"

        # Check if collection exists
        try:
            req = urllib.request.Request(f"{base}/collections/{QDRANT_COLLECTION}")
            urllib.request.urlopen(req, timeout=5)
            _ok(f"Collection '{QDRANT_COLLECTION}' already exists.")
            return
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise

        # Create collection
        payload = json.dumps({
            "vectors": {
                "size": EMBEDDING_DIMENSION,
                "distance": "Cosine",
            }
        }).encode()
        req = urllib.request.Request(
            f"{base}/collections/{QDRANT_COLLECTION}",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        urllib.request.urlopen(req, timeout=10)
        _ok(f"Collection '{QDRANT_COLLECTION}' created (dim={EMBEDDING_DIMENSION}, cosine).")

    except Exception as exc:  # noqa: BLE001
        _warn(f"Could not initialise collection: {exc}")
        _warn("You can initialise it later when Qdrant is running.")


def create_data_dirs() -> None:
    """Create data directories for uploads and registry."""
    for subdir in ("data/uploads", "data/registry"):
        path = PROJECT_ROOT / subdir
        path.mkdir(parents=True, exist_ok=True)
        gitkeep = path / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()
    _ok("Data directories created.")


def print_summary() -> None:
    """Print a summary of what was done and suggested next steps."""
    _header("Setup Complete!")

    venv_activate = (
        str(VENV_DIR / "Scripts" / "activate")
        if platform.system() == "Windows"
        else f"source {VENV_DIR / 'bin' / 'activate'}"
    )

    print(f"""
{_C.BOLD}Next steps:{_C.RESET}

  1. Activate the virtual environment:
     {_C.CYAN}{venv_activate}{_C.RESET}

  2. Edit {_C.CYAN}.env{_C.RESET} with your API keys:
     - GROQ_API_KEY
     - LLAMA_CLOUD_API_KEY
     - JWT_SECRET_KEY (change from default)

  3. Start the API server:
     {_C.CYAN}uvicorn src.api.main:app --reload{_C.RESET}

  4. Start the Streamlit UI (in another terminal):
     {_C.CYAN}streamlit run src/ui/app.py{_C.RESET}

  5. Or use Docker Compose:
     {_C.CYAN}docker compose -f infra/docker/docker-compose.yml up{_C.RESET}

{_C.BOLD}Service URLs:{_C.RESET}
  • API:        http://localhost:8000
  • API Docs:   http://localhost:8000/docs
  • UI:         http://localhost:8501
  • Qdrant:     http://localhost:{QDRANT_PORT}/dashboard

{_C.GREEN}Happy building! 🚀{_C.RESET}
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the full setup pipeline."""
    _header("RAG Document Q&A — Setup")

    check_python_version()
    create_virtualenv()
    install_dependencies()
    create_env_file()
    create_data_dirs()
    start_qdrant()
    initialise_collection()
    print_summary()


if __name__ == "__main__":
    main()
