"""
The server: api/main.py starts it, api/graphql_api.py is its GraphQL
application, api/rest_api.py the optional OpenAI compatibility shim
(app.openai_shim: true).

Importing this package imports neither application: graphql_api builds itself
from the active config as it is imported, so it is imported once that config is
loaded (api/main.py run_server). Until 2026-12-29 it was imported here, and
core.config loaded the active config at import to serve it.
"""
