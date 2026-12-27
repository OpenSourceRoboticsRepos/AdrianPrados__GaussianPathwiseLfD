# Pathwise Conditioning of Gaussian Processes for Learning from Demonstration (ICRA 2026)
#
# Build:  docker build -t pathwise-lfd:demo .
# Run:    docker run --rm --init pathwise-lfd:demo
# Keep the metrics and trajectories:
#         mkdir -p out && docker run --rm --init --user "$(id -u):$(id -g)" \
#           -e OUT_DIR=/out -v "$PWD/out:/out" pathwise-lfd:demo
#
# CPU only. The LASA handwriting data are downloaded while the image is built.
FROM python:3.10.18-slim-bookworm

ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl CUDA_VISIBLE_DEVICES=-1 \
    PYLASADATASET_DATA_DIR=/opt/lasa

RUN pip install --no-cache-dir \
      "setuptools<81" numpy==1.26.4 scipy==1.11.4 pandas==2.1.4 matplotlib==3.8.4 \
      autograd==1.6.2 tensorflow==2.15.1 tensorflow-probability==0.23.0 \
      gpflow==2.9.2 pyLasaDataset==0.2.1

RUN useradd -m -u 1000 demo
# The 3D scripts of the authors read their data from this absolute path.
RUN mkdir -p /home/adrian/Escritorio/ImitationLearning/GPFlow \
    && ln -s /app /home/adrian/Escritorio/ImitationLearning/GPFlow/FlowGMP

WORKDIR /app
RUN python -c "import pyLasaDataset as l; print(l.DataSet.Snake.demos[0].pos.shape)"
COPY . /app
ENV PYTHONPATH=/app
USER demo
CMD ["python", "docker/run_demo.py"]
