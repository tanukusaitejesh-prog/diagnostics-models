# ASD gait - skeletal (Explainable-ASD-Gait: angular MS-G3D + biomechanics), in the DGX sample-project format. Build this folder after dgx/prepare.ps1 has
# filled src/ (model code and checkpoints):  docker build -t minds-gait-skeletal .
FROM continuumio/miniconda3

WORKDIR /usr/src/app

# No interactive prompts from apt (tzdata would otherwise ask for a time zone and stop the build).
ARG DEBIAN_FRONTEND=noninteractive

# libgomp1: OpenMP for XGBoost / LightGBM. libgl1, libglib2.0-0: OpenCV and MediaPipe (video input).
RUN apt-get update &&\
        apt-get install -y tzdata libgomp1 libgl1 libglib2.0-0 && \
        ln -snf /usr/share/zoneinfo/Asia/Kolkata /etc/localtime &&  \
        echo "Asia/Kolkata" > /etc/timezone && \
        apt-get clean && \
        rm -rf /var/lib/apt/lists/*

ENV TZ=Asia/Kolkata

# The environment first, then the code: a code or checkpoint change then rebuilds in seconds, not minutes.
COPY environment.yaml additional-softwares.sh ./

RUN conda env create -f environment.yaml && conda clean -afy && rm -rf ~/.cache

SHELL ["/bin/bash", "-c"]

RUN conda init bash

# sed: a Windows checkout may have given the script CRLF line endings, which bash cannot run.
RUN sed -i 's/\r$//' additional-softwares.sh && chmod +x additional-softwares.sh

# CUDA PyTorch by default; --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu for a CPU-only image.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124

RUN /bin/bash -c "source activate minds-gait-skeletal && ./additional-softwares.sh && conda clean -afy && rm -rf ~/.cache"

COPY . .

EXPOSE 5000

CMD [ "bash", "-lc", "source activate minds-gait-skeletal && exec gunicorn api:app -b 0.0.0.0:5000 --workers=1 --threads=5  --access-logfile -" ]
