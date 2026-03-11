"""Configuração centralizada de SSL e proxy"""

import os
import ssl
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import login


def setup_ssl():
    """Configura SSL e certificados a partir do .env"""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(dotenv_path=env_path)

    cert_path = os.getenv("SSL_CERT_PATH")

    if cert_path:
        os.environ["REQUESTS_CA_BUNDLE"] = cert_path
        os.environ["SSL_CERT_FILE"] = cert_path

    ssl._create_default_https_context = ssl._create_unverified_context


def setup_huggingface():
    """Autentica no HuggingFace usando token do .env"""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(dotenv_path=env_path)

    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
