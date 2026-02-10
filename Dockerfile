FROM python:3.10-slim

WORKDIR /code

# On copie d'abord les requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# On copie TOUT le contenu du dossier actuel vers le dossier /code du conteneur
COPY . /code

# On s'assure que le dossier models existe
RUN mkdir -p /code/models

# ICI LE CHANGEMENT : On lance "main:app" car main.py est à la racine
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]