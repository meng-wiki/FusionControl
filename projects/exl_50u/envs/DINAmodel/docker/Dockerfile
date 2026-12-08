FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-numpy \
        python3-yaml \
        libgfortran5 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY . /opt/dina_plant

ENV DINA_PLANT_ROOT=/opt/dina_plant \
    PYTHONPATH=/opt/dina_plant/python/core:/opt/dina_plant/python/exl-50U \
    DINA_PORT=5558 \
    DINA_CHECKPOINT_MS=700 \
    OMP_NUM_THREADS=1

WORKDIR /tmp
EXPOSE 5558

RUN chmod +x /opt/dina_plant/entrypoint.sh

CMD ["/opt/dina_plant/entrypoint.sh"]
