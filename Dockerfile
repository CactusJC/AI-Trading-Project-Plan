# PPO training image — CPU only (env simulation is the bottleneck, not the
# network). No GPU needed, no ports, no API keys.
#
#   docker compose build
#   docker compose run --rm train                 # defaults from compose
#   docker compose run --rm train --seeds 0 1 2 3 --n-envs 24 --timesteps 2000000
#
# Note: torch makes this image a few GB and the first build takes a while.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Dependencies first for layer caching: code changes won't reinstall torch.
COPY requirements-rl.txt requirements-backtest.txt pyproject.toml ./
RUN pip install --upgrade pip \
 && pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-rl.txt -r requirements-backtest.txt

# Only the code needed for training/evaluation/backtesting.
COPY train_ppo.py evaluate_ppo.py evaluate_seeds.py diagnose_collapse.py backtest_montecarlo.py walkforward.py ./
COPY trading_ai_project/ ./trading_ai_project/
# Install the package (pyproject.toml) so imports work regardless of cwd.
RUN pip install --no-deps -e .

# Data cache and training output live on volumes (see docker-compose.yml),
# so they survive container removal and stay visible on the host.
RUN useradd --create-home --uid 1000 trainer \
 && mkdir -p /app/data/cache /app/runs \
 && chown -R trainer:trainer /app

# The entrypoint starts as root only to make the bind-mounted volumes
# writable (Docker creates missing host dirs as root), then drops to
# PUID:PGID (default 1000:1000) with setpriv before running Python.
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod 755 /usr/local/bin/docker-entrypoint.sh

VOLUME ["/app/data", "/app/runs"]

# Arguments after `docker compose run --rm train` are passed to train_ppo.py.
ENTRYPOINT ["docker-entrypoint.sh", "python", "train_ppo.py"]
CMD ["--interval", "15m", "--seeds", "0", "1", "2", "--n-envs", "16"]
