# Docker verification

Use Docker with Compose v2 supporting `up --wait` and a POSIX shell. Run from the project root. The check needs network access for the Python image, system packages and Python dependencies on first build.

```bash
docker info
docker compose --profile training config -q
sh scripts/check_install.sh docker
```

The script builds a shared image in a temporary project, uses random loopback ports and generates its own temporary API key and 300 fictional customers. It trains inside the image, waits for the API and Streamlit health checks, and calls the API from the dashboard container. It checks readiness, key enforcement, matching single and batch results, the Streamlit health endpoint and dashboard rendering. It stops the temporary services and removes the temporary project on exit.

A successful check prints both messages and exits with status zero.

```text
API readiness, authentication and scoring passed
Dashboard overview and prediction passed
```

If the daemon is unreachable, start Docker Desktop or Docker Engine and confirm that `docker info` shows a server. Configuration validation alone cannot prove that the containers run. For a full local deployment, use the [main instructions](../../README.md#run-with-docker). For startup problems inspect `docker compose ps` and `docker compose logs api dashboard`. Keep the key private.
