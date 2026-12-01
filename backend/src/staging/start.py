import os
import random
import signal
import sys
import time
import pymysql


def _load_env_file() -> None:
    env_file_path = "/.env" if os.path.exists("/.env") else ".env"
    if not os.path.exists(env_file_path):
        return

    with open(env_file_path, "r", encoding="utf-8") as f:
        for rawline in f.read().splitlines():
            line = rawline.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)


def _wait_for_mariadb(
    max_attempts: int = 30,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter: float = 0.25,
) -> None:
    cfg = {
        "host": os.environ.get("MARIADB_HOST", "mariadb"),
        "port": int(os.environ.get("MARIADB_PORT", "3306")),
        "user": os.environ.get("MARIADB_USER", "hermes_user"),
        "password": os.environ.get("MARIADB_PASSWORD", "hermes_pass"),
        "database": os.environ.get("MARIADB_DATABASE", "hermes_staging"),
        "charset": "utf8mb4",
        "connect_timeout": 5,
    }

    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        conn = None
        try:
            conn = pymysql.connect(**cfg)
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            print(
                f"[staging] MariaDB pronto em {cfg['host']}:{cfg['port']} "
                f"(database={cfg['database']})."
            )
            return
        except Exception as exc:
            last_exc = exc
            if attempt == max_attempts:
                break

            exp_delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            sleep_time = max(0.1, exp_delay + random.uniform(-jitter, jitter))
            print(
                f"[staging] Aguardando MariaDB (tentativa {attempt}/{max_attempts}): {exc}. "
                f"Nova tentativa em {sleep_time:.2f}s..."
            )
            time.sleep(sleep_time)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    assert last_exc is not None
    raise last_exc


ASTERISK_DIR = "/asterisk_recordings"


def main() -> None:
    _load_env_file()
    _wait_for_mariadb()

    from monitors.asterisk_monitor_dependent_by_id import (
        start_asterisk_monitor as start_asterisk_monitor_no_fs,
    )
    from monitors.asterisk_monitor_fs import (
        start_asterisk_monitor as start_asterisk_monitor_fs,
    )

    monitor = None
    monitor_process = None
    stop_signal = None
    monitor_mode = os.environ.get("ASTERISK_COMM_MODES", "API")

    if "FILE_SYSTEM" in monitor_mode:
        start_asterisk_monitor = start_asterisk_monitor_fs
    elif "API" in monitor_mode:
        start_asterisk_monitor = start_asterisk_monitor_no_fs
    else:
        raise ValueError(f"Invalid ASTERISK_COMM_MODES: {monitor_mode}")

    stopping = False

    def handle_stop(signum, frame):
        nonlocal stopping
        stopping = True
        if stop_signal is not None and monitor_process is not None:
            print("Stopping Asterisk Monitor")
            stop_signal.value = 1
            monitor_process.join(timeout=15)
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)

    try:
        use_asterisk = os.environ.get("USE_ASTERISK", "FALSE").upper() == "TRUE"
        if use_asterisk:
            print("Starting Asterisk Monitor")
            monitor, monitor_process, stop_signal = start_asterisk_monitor(ASTERISK_DIR)

        print("Staging service started successfully!")

        while not stopping:
            if use_asterisk and monitor_process is not None and not monitor_process.is_alive():
                raise RuntimeError("Asterisk monitor process exited unexpectedly.")
            time.sleep(10)
    except SystemExit:
        raise
    except Exception as err:
        print(f"Error at staging startup/runtime: {err}")
        if stop_signal is not None and monitor_process is not None:
            stop_signal.value = 1
            monitor_process.join(timeout=10)
        sys.exit(1)


if __name__ == "__main__":
    main()