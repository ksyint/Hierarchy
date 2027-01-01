FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/cache/huggingface HOME=/tmp
WORKDIR /workspace/Hierarchy

RUN pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
COPY requirements.txt requirements-teachers.txt ./
RUN pip install -r requirements.txt -r requirements-teachers.txt pytest

# The AWQ teacher compiles its GPU kernels at run time.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*

COPY . .
# Plain HTTPS downloads resume on unstable networks, where the default Xet transfer can stall.
ENV HF_HUB_DISABLE_XET=1
ENTRYPOINT ["python", "koscope.py"]
CMD ["--help"]
