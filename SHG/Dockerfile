FROM dolfinx/dolfinx:stable

WORKDIR /work
COPY . /work
RUN python -m pip install --no-cache-dir -e .

ENTRYPOINT ["/work/docker-entrypoint.sh"]
CMD ["python", "-m", "shg3d.cli", "configs/example.yaml"]
