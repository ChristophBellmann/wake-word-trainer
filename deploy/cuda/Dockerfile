# Wake Word Trainer for NVIDIA GPUs (CUDA wheels from pip, no ROCm).
#   docker build -f deploy/cuda/Dockerfile -t wake-word-trainer-cuda .
#   docker run --rm --device nvidia.com/gpu=0 -v PROJECT:/work/project -v DOWNLOADS:/work/downloads \
#     wake-word-trainer-cuda -p /work/project --downloads /work/downloads train
FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends git libsndfile1 \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir 'tensorflow[and-cuda]==2.20.*' 'numpy==1.26.4'
COPY pyproject.toml README.md /src/
COPY src /src/src
# pyarrow 26 (pulled in through datasets) and Keras 3.16 need NumPy 2 without
# declaring it, so pip cannot see the conflict with the NumPy pin: pyarrow fails
# at import, Keras at save_weights (np.array with copy=None).
RUN pip install --no-cache-dir '/src[train]' 'numpy==1.26.4' 'pyarrow<26' 'keras<3.16' && rm -rf /src
USER 10001:10001
ENV HOME=/tmp
WORKDIR /work
ENTRYPOINT ["wake-word-trainer"]
