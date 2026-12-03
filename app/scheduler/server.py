"""
Scheduling simulator service (owner: Wenxuan Yang). It asks the predictor service for length estimates, so start that one first.
Connexion (Flask + Swagger): the API is defined in openapi.yaml and implemented in api.py; core.py does the work.
To run it, from the project root:
> .venv/bin/python app/scheduler/server.py

Navigate to:
> http://localhost:8002/api/ui/       (Swagger UI: try every endpoint)
> http://localhost:8002/api/health
"""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))   # so the spec's operationIds (api.*) and core.py resolve from this folder
import connexion

# Instantiate our Flask app object and read the API definition from the yaml file
app = connexion.FlaskApp(__name__, specification_dir=str(HERE))
application = app.app
app.add_api("openapi.yaml")

# Start the app
if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8002)))
