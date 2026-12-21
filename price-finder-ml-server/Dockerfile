FROM python:3.14-slim

# libgomp1: the one system library LightGBM needs
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd -ms /bin/bash cdio

WORKDIR /src
COPY requirements.txt /src/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
# For one function, the one that reads "$22.332,12" as 22332.12 in the restock processor: without its dependencies,
# they are not needed for that and are most of a gigabyte
RUN pip install --no-cache-dir --no-deps changedetection.io

COPY app /src/app
COPY models /src/models
USER cdio

EXPOSE 5005
ENV WORKERS=1
# The models are loaded once when a worker starts, every request of that worker uses them. One worker answers
# a few thousand pages a second on one core: raise WORKERS only to use more cores, each then has its own copy
# of the (small) models and its own dashboard numbers.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 5005 --workers ${WORKERS} --no-access-log"]
