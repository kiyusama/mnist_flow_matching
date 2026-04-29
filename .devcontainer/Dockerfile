FROM docker.io/nvidia/cuda:13.0.0-runtime-ubuntu24.04

WORKDIR /workspace

ENV SHELL=/bin/zsh
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
  apt-get install -y  \
  git \
  zsh \
  build-essential \
  tmux && \
  rm -rf /var/lib/apt/lists/*

# uvのインストール
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# pythonのインストール
RUN uv python install 3.14
