import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core.tasks.engine import TaskEngine
from core.routines.engine import RoutineEngine
from core.tasks import desktop as task_desktop
from core.routines import desktop as routine_desktop
import dashboard.server as dashboard_server


class EngineShutdownTests(unittest.TestCase):

    def test_task_scheduler_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            engine = TaskEngine(
                root=root / "tasks",
                reports_dir=root / "reports",
                agents_dirs=[],
                autostart=False,
                tick=0.01,
                log=lambda *_: None,
            )

            engine.start_scheduler()
            thread = engine._thread

            engine.shutdown(wait=1.0)

            self.assertTrue(engine._stop.is_set())
            self.assertFalse(thread.is_alive())

    def test_routine_scheduler_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = RoutineEngine(
                path=Path(tmp) / "routines.json",
                host=lambda name, default=None: 0.0,
                autostart=False,
                tick=0.01,
                log=lambda *_: None,
            )

            engine.start()
            thread = engine._thread

            engine.shutdown(wait=1.0)

            self.assertTrue(engine._stop.is_set())
            self.assertFalse(thread.is_alive())

    def test_task_desktop_forwards_shutdown(self):
        fake_engine = Mock()

        with patch.object(task_desktop, "_engine", fake_engine):
            task_desktop.shutdown(wait=1.25)

        fake_engine.shutdown.assert_called_once_with(wait=1.25)

    def test_routine_desktop_forwards_shutdown(self):
        fake_engine = Mock()

        with patch.object(routine_desktop, "_engine", fake_engine):
            routine_desktop.shutdown(wait=1.25)

        fake_engine.shutdown.assert_called_once_with(wait=1.25)


class DashboardShutdownTests(unittest.IsolatedAsyncioTestCase):

    async def test_https_redirector_stops_with_dashboard(self):
        events = []
        ds = dashboard_server

        class FakeSocket:
            def bind(self, address):
                events.append(("probe_bind", address))

            def close(self):
                events.append("probe_closed")

        class FakeConfig:
            def __init__(self, *args, **kwargs):
                self.port = kwargs.get("port")

        class FakeServer:
            def __init__(self, cfg):
                self.cfg = cfg

            async def serve(self):
                if self.cfg.port == ds.PORT:
                    events.append("redirector_started")
                    try:
                        await asyncio.Event().wait()
                    finally:
                        events.append("redirector_cancelled")
                else:
                    events.append("main_server_started")
                    await asyncio.sleep(0)

        dashboard = ds.DashboardServer()
        dashboard._ssl_enabled = lambda: True

        def fake_report(*args):
            return None

        with (
            patch.object(ds, "_DEPS_OK", True),
            patch.object(ds, "report_network_access", fake_report),
            patch.object(ds, "_ensure_certs", lambda: None),
            patch.object(ds, "BASE_DIR", Path("/tmp")),
            patch.object(ds, "uvicorn") as fake_uvicorn,
            patch("socket.socket", FakeSocket),
        ):
            fake_uvicorn.Config.side_effect = FakeConfig
            fake_uvicorn.Server.side_effect = FakeServer

            await dashboard.serve()

        self.assertIn("redirector_started", events)
        self.assertIn("redirector_cancelled", events)
        self.assertIn("main_server_started", events)
        self.assertIn("probe_closed", events)

        leaked = [
            task for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        self.assertEqual(leaked, [], "Asyncio tasks leaked during shutdown")


if __name__ == "__main__":
    unittest.main(verbosity=2)
