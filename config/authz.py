import os
import requests

from pathlib import Path
from dotenv import load_dotenv, set_key

ENV_PATH = Path("__file__").resolve().parents[1] / ".env"


def get_access_token(url_base):
    load_dotenv(dotenv_path=ENV_PATH)
    access_token = os.getenv("ACCESS_TOKEN")

    test_response = get_models_catalog(url_base, access_token)

    if test_response.status_code == 200:
        print("Token válido encontrado.")
        return access_token

    print("Token inválido ou expirado. Solicitando novo token...")

    url = url_base + "/token"
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = {
        "grant_type": "client_credentials",
        "client_id": os.getenv("CLIENT_ID"),
        "client_secret": os.getenv("CLIENT_SECRET"),
        "scope": os.getenv("API_SCOPE"),
    }

    response = requests.post(url, headers=headers, data=data)

    if response.status_code == 200:
        access_token = response.json().get("access_token", "")
        if access_token:
            set_key(ENV_PATH, "ACCESS_TOKEN", access_token)
            print("Novo token salvo no .env.")

            get_models_catalog(url_base, access_token)

            return access_token
    else:
        raise Exception(
            f"Erro ao obter token: {response.status_code} - {response.text}"
        )


def get_models_catalog(url_base, access_token):
    headers = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url_base + "/llm/models", headers=headers)

    if response.status_code == 200:
        data = response.json()
        print("Modelos disponíveis: ")
        for obj in data.get("data"):
            print(obj.get("id"))
        print("")

    return response
