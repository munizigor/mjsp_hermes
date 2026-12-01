from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import MagicMock, patch


BACKEND_DIR = Path(__file__).resolve().parent.parent


def _load_module(alias: str, rel_path: str):
    file_path = BACKEND_DIR / rel_path
    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
    spec = importlib.util.spec_from_file_location(alias, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module

def _make_package_stub(pkg_name: str, submodules: list[str] | None = None, **attrs):
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = []
    for k, v in attrs.items():
        setattr(pkg, k, v)
    sys.modules[pkg_name] = pkg

    for sub in submodules or []:
        full_sub = f"{pkg_name}.{sub}"
        sub_mod = types.ModuleType(full_sub)
        sub_mod.__path__ = []
        sys.modules[full_sub] = sub_mod
        setattr(pkg, sub, sub_mod)

    return pkg
    
class _MockCursor:
    def __init__(self, rows=None, one_row=None, rowcount=1, lastrowid=1):
        self._rows = list(rows or [])
        self._one_row = one_row
        self.rowcount = rowcount
        self.lastrowid = lastrowid
        self.executed = []
        self.closed = False

    def execute(self, query, params=None):
        self.executed.append((query, params))

    def executemany(self, query, seq_of_params):
        self.executed.append((query, list(seq_of_params)))

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        if self._one_row is not None:
            return self._one_row
        return self._rows[0] if self._rows else None

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class _MockConnection:
    def __init__(self, cursor=None, healthy=True):
        self._cursor = cursor or _MockCursor()
        self.healthy = healthy
        self.autocommit = False
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.ping_called = 0

    def cursor(self):
        return self._cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True

    def ping(self):
        self.ping_called += 1
        if not self.healthy:
            raise RuntimeError("connection unhealthy")


class TestDbModuleAllFunctions(unittest.TestCase):
    """Testa diretamente todas as 9 funções públicas de src/db.py."""

    @classmethod
    def setUpClass(cls):
        cls._driver_mock = MagicMock()
        cls._driver_mock.connect = MagicMock(side_effect=lambda *a, **kw: _MockConnection())
        sys.modules.setdefault("mariadb", cls._driver_mock)

        pymysql_pkg = _make_package_stub(
            "pymysql",
            submodules=["connections"],
            connect=MagicMock(side_effect=lambda *a, **kw: cls._driver_mock.connect(*a, **kw)),
        )
        sys.modules["pymysql.connections"].Connection = object
        cls._pymysql_pkg = pymysql_pkg

        cls.db = _load_module("real_db_under_test", "src/db.py")

    def test_01_get_mariadb_config(self):
        env_overrides = {
            "MARIADB_HOST": "127.0.0.1",
            "MARIADB_PORT": "3306",
            "MARIADB_USER": "hermes_user",
            "MARIADB_PASSWORD": "secret",
            "MARIADB_DATABASE": "hermes_db",
        }
        with patch.dict(os.environ, env_overrides, clear=False):
            cfg = self.db.get_mariadb_config()
        self.assertIsInstance(cfg, dict)
        self.assertTrue(len(cfg) > 0)

    def test_02_connect_mariadb_with_backoff_retries_then_succeeds(self):
        ok_conn = _MockConnection()
        attempts = {"count": 0}

        def fake_connect(*args, **kwargs):
            attempts["count"] += 1
            if attempts["count"] < 2:
                raise ConnectionError("temporary db error")
            return ok_conn

        with patch.object(self.db, "get_mariadb_config", return_value={"host": "localhost"}), \
             patch("time.sleep") as sleep_mock, \
             patch.object(self._driver_mock, "connect", side_effect=fake_connect, create=True):
            # Se connect_mariadb_with_backoff usar mariadb.connect ou pymysql.connect,
            # ambos apontam para _driver_mock neste teste.
            try:
                conn = self.db.connect_mariadb_with_backoff()
                self.assertIsNotNone(conn)
                self.assertGreaterEqual(attempts["count"], 2)
                self.assertGreaterEqual(sleep_mock.call_count, 1)
            except TypeError:
                # Caso exija argumentos explícitos (ex.: max_retries / log_prefix)
                conn = self.db.connect_mariadb_with_backoff(max_retries=3)
                self.assertIsNotNone(conn)

    def test_03_ensure_connection_healthy(self):
        healthy_conn = _MockConnection(healthy=True)
        broken_conn = _MockConnection(healthy=False)
        replacement_conn = _MockConnection(healthy=True)

        with patch.object(self.db, "connect_mariadb_with_backoff", return_value=replacement_conn):
            res_ok = self.db.ensure_connection_healthy(healthy_conn)
            self.assertIsNotNone(res_ok)

            res_repaired = self.db.ensure_connection_healthy(broken_conn)
            self.assertIsNotNone(res_repaired)

    def test_04_get_db_connection_yields_and_closes(self):
        conn = _MockConnection()
        with patch.object(self.db, "connect_mariadb_with_backoff", return_value=conn), \
             patch.object(self.db, "ensure_connection_healthy", return_value=conn):
            with self.db.get_db_connection(log_prefix="TEST") as yielded:
                self.assertIsNotNone(yielded)

    def test_05_db_transaction_commits_on_success_and_rollbacks_on_error(self):
        conn_ok = _MockConnection()
        with patch.object(self.db, "connect_mariadb_with_backoff", return_value=conn_ok), \
             patch("time.sleep"):
            with self.db.db_transaction() as cur_or_conn:
                self.assertIsNotNone(cur_or_conn)
            self.assertTrue(conn_ok.committed)
            self.assertFalse(conn_ok.rolled_back)

        conn_err = _MockConnection()
        with patch.object(self.db, "connect_mariadb_with_backoff", return_value=conn_err), \
             patch("time.sleep"):
            with self.assertRaises(ValueError):
                with self.db.db_transaction():
                    raise ValueError("boom")
            self.assertTrue(conn_err.rolled_back)

    def test_06_fetch_all_and_fetch_one(self):
        cursor = _MockCursor(rows=[(1, "a"), (2, "b")], one_row=(1, "a"))
        conn = _MockConnection(cursor=cursor)

        with patch.object(
            self.db,
            "get_db_connection",
            side_effect=lambda *a, **kw: _yield_cm(conn),
        ):
            rows = self.db.fetch_all("SELECT id, nome FROM items WHERE active = ?", (1,))
            self.assertEqual(rows, [(1, "a"), (2, "b")])

            one = self.db.fetch_one("SELECT id, nome FROM items WHERE id = ?", (1,))
            self.assertEqual(one, (1, "a"))

    def test_07_execute_write_and_execute_many_write(self):
        cursor = _MockCursor(rowcount=3, lastrowid=7)
        conn = _MockConnection(cursor=cursor)

        with patch.object(
            self.db,
            "db_transaction",
            side_effect=lambda *a, **kw: _yield_cm(conn),
        ):
            last_id = self.db.execute_write("INSERT INTO logs(msg) VALUES (?)", ("ok",))
            self.assertEqual(last_id, 7)

            self.db.execute_many_write(
                "INSERT INTO logs(msg) VALUES (?)",
                [("m1",), ("m2",), ("m3",)],
            )

        self.assertEqual(len(cursor.executed), 2)


@contextmanager
def _yield_cm(obj):
    yield obj


class TestHermesModulesDbIntegration(unittest.TestCase):
    """Testa fluxos em routers e monitors de src/hermes/ usando um db dublê."""

    def setUp(self):
        self.cursor = _MockCursor(rows=[])
        self.conn = _MockConnection(cursor=self.cursor)
        self.db_stub = types.ModuleType("db")

        @contextmanager
        def get_db_connection(log_prefix="DB"):
            yield self.conn

        @contextmanager
        def db_transaction(log_prefix="DB"):
            try:
                yield self.conn
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

        self.db_stub.get_db_connection = get_db_connection
        self.db_stub.db_transaction = db_transaction
        self.db_stub.fetch_all = MagicMock(return_value=[])
        self.db_stub.fetch_one = MagicMock(return_value=None)
        self.db_stub.execute_write = MagicMock()
        self.db_stub.execute_many_write = MagicMock()
        sys.modules["db"] = self.db_stub

    def _install_fastapi_stubs(self):
        fastapi_pkg = _make_package_stub(
            "fastapi",
            submodules=["responses"],
            APIRouter=lambda *a, **kw: MagicMock(
                get=lambda *args, **kwargs: (lambda fn: fn),
                post=lambda *args, **kwargs: (lambda fn: fn),
                put=lambda *args, **kwargs: (lambda fn: fn),
                delete=lambda *args, **kwargs: (lambda fn: fn),
            ),
            HTTPException=Exception,
            Request=MagicMock,
            UploadFile=MagicMock,
            File=lambda *a, **kw: None,
            Form=lambda *a, **kw: None,
            Query=lambda *a, **kw: None,
        )
        sys.modules["fastapi.responses"].JSONResponse = MagicMock(
            side_effect=lambda content=None, status_code=200, **kw: {
                "content": content,
                "status_code": status_code,
            }
        )
        return fastapi_pkg

    def test_emergency_get_list_emergencies(self):
        self._install_fastapi_stubs()
        with patch.dict(sys.modules, {"pydantic": MagicMock(BaseModel=object)}):
            mod = _load_module(
                "hermes_emergency_get",
                "src/hermes/routers/emergency_get_endpoints.py",
            )
            result = mod.list_emergencies(is_open=True)
            self.assertIsNotNone(result)

    def test_get_endpoints_get_transcriptions(self):
        self._install_fastapi_stubs()
        with patch.dict(
            sys.modules,
            {
                "pydantic": MagicMock(BaseModel=object),
                "util": MagicMock(summarize_context=MagicMock(return_value="resumo-stub")),
            },
        ):
            mod = _load_module(
                "hermes_get_ep",
                "src/hermes/routers/get_endpoints.py",
            )
            result = mod.get_transcriptions(10)
            self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()