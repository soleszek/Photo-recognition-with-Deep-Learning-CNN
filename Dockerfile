FROM python:3.9-slim

# Instalacja narzędzi systemowych
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# Instalacja bibliotek z requirements.txt (automatyczne kopiowanie pliku)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Utworzenie katalogów roboczych na dane, notatniki i kod
RUN mkdir -p /workspace/data /workspace/notebooks /workspace/src
WORKDIR /workspace

# Domyślny punkt wejścia: uruchom Jupyter Notebook
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--allow-root", "--no-browser"]