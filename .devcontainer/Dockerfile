FROM pytorch/pytorch:2.12.0-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Tokyo
ENV TERM=xterm
ENV PIP_BREAK_SYSTEM_PACKAGES=1

SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends\
    build-essential \
    g++ \
    git \
    vim \
    wget \
    curl \
    fontconfig \
    fonts-dejavu \
    locales &&\
    rm -rf /var/lib/apt/lists/*

RUN locale-gen ja_JP.UTF-8 &&\
    echo "export LANG=ja_JP.UTF-8" >> ~/.bashrc

WORKDIR /workspace
COPY requirement.txt /workspace/

USER ubuntu
RUN pip install --upgrade pip &&\
    pip install --no-cache-dir -r requirement.txt

CMD ["bash"]
