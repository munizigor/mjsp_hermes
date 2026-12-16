import sys
import json
import os

from docker_control import DockerController
"""
Example: python run_load_tests.py ../envs/config.gcp.glinerx_ministral.json
"""
print("Argumentos recebidos:", sys.argv)


def _load_env_file(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    vals = {}
    with open(path, "r", encoding="utf-8") as f:
        for rawline in f.read().splitlines():
            line = rawline.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            vals[key.strip()] = val.strip().strip('"').strip("'")
    return vals


# Handle constants and environment variables

proj_dir = "../.."
src_dir = os.path.abspath(os.path.join(proj_dir, "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Load docker/common.env, docker/secrets.env and .env (host .env overrides common defaults,
# while HERMES_API_KEY from docker/secrets.env is preserved so auth matches hermes-api)
env_vals = {}
env_vals.update(_load_env_file(f"{proj_dir}/docker/common.env"))
secrets_vals = _load_env_file(f"{proj_dir}/docker/secrets.env")
env_vals.update(secrets_vals)
env_vals.update(_load_env_file(f"{proj_dir}/.env"))
if "HERMES_API_KEY" in secrets_vals:
    env_vals["HERMES_API_KEY"] = secrets_vals["HERMES_API_KEY"]

for key, value in env_vals.items():
    os.environ[key] = value

mandatory_keys = ["HERMES_ADDR", "HERMES_PORT"]
missing_keys = [key for key in mandatory_keys if key not in os.environ]
api_key = os.environ.get("HERMES_API_KEY") or os.environ.get("API_KEY")
if not api_key:
    missing_keys.append("HERMES_API_KEY (or API_KEY)")

if missing_keys:
    print("❌ Missing mandatory keys in env files (.env / docker/secrets.env)")
    print("Missing:", missing_keys)
    sys.exit(1)

hermes_addr = os.environ["HERMES_ADDR"]
hermes_port = os.environ["HERMES_PORT"]
# Kept for backwards compatibility; active backend uses MariaDB
sqlite_path = (
    f"{proj_dir}/{os.environ['LOCAL_SQL_DB_PATH']}/database.sqlite"
    if "LOCAL_SQL_DB_PATH" in os.environ
    else None
)

docker_ctrl = DockerController(proj_dir=proj_dir, env_vals=env_vals)

if len(sys.argv) > 1:
    config_path = sys.argv[1]
else:
    # uses default /config.json for testing on local setup
    config_path = f"{proj_dir}/config.json"

configs = json.load(open(config_path, "r"))
output_dir_base = f"{proj_dir}/{configs['test_output_dir']}"
header = f"X-Hermes-API-Key: {api_key}"
dataset_name = "fake-emergencies-br"
fake_calls_dataset_path = "pitagoras-alves/fake-emergencies-br"
hermes_url = f"http://{hermes_addr}:{hermes_port}"
hermes_headers = {"X-Hermes-API-Key": api_key}

print(f"Endereço Hermes: {hermes_addr}:{hermes_port}")
print(f"URL Hermes: {hermes_url}")
print(f"Caminho do dataset: {fake_calls_dataset_path}")

config_name = os.path.basename(config_path).replace("config.", "").replace(".json", "")
