"""gemma-weather — POC fine-tuning FunctionGemma over a cached Open-Meteo forecast.

See README.md and docs/ for the full design. This package contains:

- ``forecast_client``: Open-Meteo client with an in-memory forecast cache.
- ``scheduler``: APScheduler wiring for periodic cache refresh.
- ``tools``: JSON schema builder for the ForecastClient tool surface.
- ``model``: FunctionGemma inference wrapper + on-wire parser + stub.
- ``dispatch``: Safe ``name + arguments`` -> ForecastClient method routing.
- ``config``: Env-driven configuration.
- ``server``: FastAPI app exposing POST /infer and GET /healthz.
"""

__version__ = "0.1.0"
