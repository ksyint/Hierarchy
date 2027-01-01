FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/cache/huggingface HOME=/tmp
WORKDIR /workspace/Hierarchy

RUN pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
COPY requirements.txt requirements-teachers.txt ./
RUN pip install -r requirements.txt -r requirements-teachers.txt pytest

COPY . .
ENTRYPOINT ["python", "koscope.py"]
CMD ["--help"]
