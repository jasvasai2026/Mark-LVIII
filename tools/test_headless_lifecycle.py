import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from core.tasks.engine import TaskEngine
from core.routines.engine import RoutineEngine
from core.tasks import desktop as task_desktop
from core.routines import desktop as routine_desktop
import dashboard.server as dashboard_server
import headless_runner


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


class HeadlessStartupTests(unittest.TestCase):

    def test_constructor_wires_headless_services_without_desktop_ui(self):
        registry = Mock()
        registry.get_tool_declarations.return_value = []
        registry.names.return_value = ["test_action"]
        fake_dashboard = Mock()
        fake_routines = Mock()

        with (
            patch.object(headless_runner, "load_api_keys", return_value={
                "assistant_name": "JARVIS",
                "user_name": "Tester",
            }),
            patch.object(headless_runner, "DashboardServer", return_value=fake_dashboard),
            patch.object(headless_runner, "discover_actions", return_value=registry),
            patch.object(headless_runner, "format_memory_for_prompt", return_value=""),
            patch.object(headless_runner, "load_memory", return_value={}),
            patch.object(headless_runner.task_desktop, "attach") as attach_tasks,
            patch.object(headless_runner.routine_desktop, "attach", return_value=fake_routines) as attach_routines,
        ):
            app = headless_runner.HeadlessJarvis()

        self.assertIs(app.dashboard, fake_dashboard)
        self.assertIs(app.player.owner, app)
        attach_tasks.assert_called_once_with(app.player)
        host = attach_routines.call_args.args[0]
        self.assertIsInstance(host, routine_desktop.CallbackHost)
        self.assertIs(app.routines, fake_routines)
        self.assertIn("headless text assistant", app.prompt)
        self.assertEqual(app.assistant_name, "JARVIS")


class HeadlessRunLifecycleTests(unittest.IsolatedAsyncioTestCase):

    async def test_run_starts_services_and_cleans_them_up(self):
        events = []

        class FakeProbe:
            def connect(self, address):
                events.append("network_probe")

            def getsockname(self):
                return ("192.0.2.10", 0)

            def close(self):
                events.append("probe_closed")

        class FakeDashboard:
            def new_key(self):
                return "test-pairing-key"

            async def serve(self):
                events.append("dashboard_started")

        class FakeRoutines:
            def session_started(self, awake):
                events.append(("routines_ready", awake))

        app = headless_runner.HeadlessJarvis.__new__(headless_runner.HeadlessJarvis)
        app.dashboard = FakeDashboard()
        app.routines = FakeRoutines()
        app.loop = None
        app._ready = False
        app._closing = False
        app._session_log = []
        app.process_commands = AsyncMock(side_effect=asyncio.Event().wait)
        app._save_session = AsyncMock()

        with (
            patch.object(headless_runner.socket, "socket", return_value=FakeProbe()),
            patch.object(headless_runner.routine_desktop, "shutdown") as stop_routines,
            patch.object(headless_runner.task_desktop, "shutdown") as stop_tasks,
        ):
            await app.run()

        self.assertIn("dashboard_started", events)
        self.assertIn(("routines_ready", True), events)
        self.assertIn("probe_closed", events)
        self.assertTrue(app._closing)
        self.assertFalse(app._ready)
        stop_routines.assert_called_once_with(2.0)
        stop_tasks.assert_called_once_with(2.0)
        app._save_session.assert_awaited_once()

        leaked = [
            task for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        self.assertEqual(leaked, [], "Asyncio tasks leaked during shutdown")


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
