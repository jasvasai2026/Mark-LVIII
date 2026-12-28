"""Headless JARVIS runner for ChromeOS/Linux and remote dashboard use.

Uses the project's shared action registry, tool-calling model ladder, persistent
memory, background task engine and routine scheduler. Audio/Qt features are not
pretended to exist in a headless build.
"""
from __future__ import annotations

import asyncio
import logging
import platform
import socket
import threading
import time
from datetime import datetime
from pathlib import Path

from core.action_loader import discover_actions
from core.tasks import brain
from core.tasks import desktop as task_desktop
from core.routines import desktop as routine_desktop
from dashboard.server import DashboardServer
from memory.config_manager import load_api_keys
from memory.memory_manager import (
    format_memory_for_prompt,
    load_memory,
    save_session_summary,
    search_memory,
    update_memory,
)

BASE_DIR = Path(__file__).resolve().parent
MAX_TURNS = 40
MAX_TOOL_ROUNDS = 8


class HeadlessPlayer:
    """Thread-safe compatibility adapter for existing actions and task engine."""

    muted = False
    current_file = None

    def __init__(self, owner):
        self.owner = owner

    def write_log(self, message):
        self.owner.log(message)

    def set_state(self, state):
        self.owner.log(f"STATE: {state}")

    def show_content(self, title, text):
        self.owner.show_content(title, text)

    def notify_phone_connected(self):
        self.owner.log("SYS: Remote dashboard connected")

    def request_say(self, instruction):
        # The desktop app speaks through its Live session. A headless build has
        # no audio session, so ask the same model for a concise text delivery.
        self.owner.schedule_background_delivery(str(instruction))


class HeadlessJarvis:
    def __init__(self):
        config = load_api_keys()
        self.assistant_name = (config.get("assistant_name") or "JARVIS").strip()
        self.user_name = (config.get("user_name") or "").strip()
        self.dashboard = DashboardServer()
        self.player = HeadlessPlayer(self)
        self.loop = None
        self._last_user_activity = time.monotonic()
        self._ready = False
        self._closing = False
        self.turns = []
        self._session_log = []
        self._session_lock = threading.Lock()

        self.registry = discover_actions(actions_dir=BASE_DIR / "actions")
        self.declarations = self._build_declarations()
        self.prompt = self._build_prompt()
        self._dashboard_url = ""

        # TaskEngine recovers interrupted tasks when it is attached.
        task_desktop.attach(self.player)

        # Routines use callbacks instead of depending on the desktop Live session.
        host = routine_desktop.CallbackHost(
            ready=lambda: self._ready,
            idle_seconds=lambda: time.monotonic() - self._last_user_activity,
            say=self.speak,
            prompt=self.schedule_background_delivery,
            builtin=self._run_builtin_routine,
            log=self.log,
        )
        self.routines = routine_desktop.attach(host, log=self.log)

        self.log(f"Loaded {len(self.registry.names())} actions.")
        self.log("Available actions: " + ", ".join(sorted(self.registry.names())))

    def _build_declarations(self):
        declarations = self.registry.get_tool_declarations()
        declarations.extend([
            {
                "name": "save_memory",
                "description": "Save a stable fact the user explicitly tells you about them, their preferences, projects, relationships or plans. Do not save guesses or transient questions.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "category": {"type": "STRING", "enum": ["identity", "preferences", "projects", "relationships", "wishes", "notes"]},
                        "key": {"type": "STRING"},
                        "value": {"type": "STRING"},
                    },
                    "required": ["key", "value"],
                },
            },
            {
                "name": "recall_memory",
                "description": "Search the user's persistent local memory for a person, preference, project or fact.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"query": {"type": "STRING"}},
                    "required": ["query"],
                },
            },
        ])
        return declarations

    def _build_prompt(self):
        path = BASE_DIR / "core" / "prompt.txt"
        template = path.read_text(encoding="utf-8") if path.exists() else (
            "You are JARVIS, a concise personal assistant. Use tools when needed. "
            "Never claim an action succeeded unless its result confirms it."
        )
        names = []
        for item in self.declarations:
            name = item.get("name", "")
            desc = item.get("description", "")
            if name:
                names.append(f"- {name}: {desc[:180]}")
        caps = "\n".join(names) or "- Text conversation only."
        limits = (
            "- This is a headless Linux/ChromeOS build. There is no Qt desktop HUD, "
            "microphone stream, speaker output, webcam or continuous screen vision.\n"
            "- You can interact with this computer only through the listed actions.\n"
            "- Replies and background announcements are delivered as dashboard text."
        )
        replacements = {
            "{assistant_name}": self.assistant_name,
            "{platform}": f"{platform.system()} {platform.release()}",
            "{capabilities}": caps,
            "{limits}": limits,
        }
        for token, value in replacements.items():
            template = template.replace(token, value)

        # The shared desktop prompt contains HUD/avatar language. Replace those
        # claims here rather than changing the desktop app's own prompt.
        template = template.replace(
            "You are " + self.assistant_name + ", a voice assistant running as a native desktop\n"
            "application on this machine (" + f"{platform.system()} {platform.release()}" + ").",
            "You are " + self.assistant_name + ", a headless text assistant running on this machine "
            f"({platform.system()} {platform.release()}) and reachable through its remote dashboard."
        )
        template = template.replace(
            'You have a body: the animated head in the centre of the window is your face, not\n'
            'a graphic you can review. Say "my face", "I look" — never "the avatar" or "it".\n'
            'So a screen capture containing this window is you looking in a mirror; answer\n'
            'about your own face in the first person, with an opinion about it.\n\n'
            'Images are labelled. A webcam frame shows the USER and their room; a screen\n'
            'capture shows their COMPUTER. Never read a screen capture as a photo of the user.',
            "You have no animated body or camera feed in this headless build. Do not claim "
            "to see a face, webcam image or screen unless an available action actually "
            "returns that data."
        )

        memory_block = format_memory_for_prompt(load_memory())
        identity = (
            f"[USER ADDRESS]\nAddress the user as {self.user_name} when natural.\n\n"
            if self.user_name else ""
        )
        now = datetime.now().astimezone().strftime("%A, %B %d, %Y — %I:%M %p %Z")
        parts = [
            f"[CURRENT DATE & TIME]\nIt is {now}. Use local time for reminders.\n",
            identity,
            memory_block,
            template,
        ]
        return "\n".join(p for p in parts if p)

    def log(self, message):
        message = str(message)
        print("[JARVIS]", message, flush=True)
        self._broadcast_threadsafe({
            "type": "log", "speaker": "system", "text": message,
        })

    def speak(self, message):
        message = str(message).strip()
        if not message:
            return
        print("[JARVIS]", message, flush=True)
        self._broadcast_threadsafe({
            "type": "log", "speaker": "jarvis", "text": message,
        })

    def show_content(self, title, body):
        # The current dashboard transcript renders log messages, not a separate
        # content event. Keep task reports visible in that supported channel.
        self.speak(f"{title}\n{body}")

    def _broadcast_threadsafe(self, message):
        loop = self.loop
        if loop and loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self.dashboard.broadcast(message), loop
            )

    def schedule_background_delivery(self, instruction):
        loop = self.loop
        if not loop or not loop.is_running() or self._closing:
            self.log("Background result ready; dashboard delivery is not active.")
            return
        loop.call_soon_threadsafe(
            lambda: asyncio.create_task(self._deliver_background(instruction))
        )

    async def _deliver_background(self, instruction):
        try:
            answer = await self.ask(instruction, allow_tools=False, record_user=True)
            self.speak(answer or "The background task has finished.")
        except Exception:
            logging.exception("Background delivery failed")
            self.speak("A background task finished, but I could not prepare its announcement.")

    def _run_builtin_routine(self, name, options=None):
        options = options or {}
        prompts = {
            "briefing": (
                "Prepare a concise opening briefing for the user. Use available tools "
                "for current information where useful. Include only useful, verified items. "
                f"Additional settings: {options}"
            ),
            "checkin": (
                "Give the user a brief, genuinely useful check-in based on their saved "
                f"projects and preferences. Avoid generic motivational language. Settings: {options}"
            ),
            "news_watch": (
                "Check for important developments relevant to the user's configured "
                f"monitoring topics, if available through actions. Settings: {options}"
            ),
        }
        prompt = prompts.get(name)
        if prompt:
            self.schedule_background_delivery(prompt)
        else:
            self.log(f"Routine ignored: unsupported built-in '{name}'.")

    async def ask(self, text, allow_tools=True, record_user=True):
        text = str(text or "").strip()
        if not text:
            return "Please send a message."

        if record_user:
            self.turns.append({"role": "user", "text": text})
            self._session_log.append(f"User: {text[:1000]}")
        decls = self.declarations if allow_tools else None

        for _ in range(MAX_TOOL_ROUNDS):
            result = await asyncio.to_thread(
                brain.ask, self.prompt, self.turns, decls
            )
            model_turn = {
                "role": "model",
                "text": result.get("text", ""),
                "calls": result.get("calls") or [],
            }
            self.turns.append(model_turn)

            calls = model_turn["calls"]
            if not calls:
                answer = model_turn["text"].strip() or "I couldn't produce a response."
                self._session_log.append(f"JARVIS: {answer[:1000]}")
                self._trim_history()
                return answer

            tool_results = []
            for call in calls:
                name = call.get("name", "")
                args = call.get("args") or {}
                self.log(f"Action requested: {name}")
                try:
                    if name == "save_memory":
                        category = args.get("category", "notes")
                        key = str(args.get("key") or "").strip()
                        value = str(args.get("value") or "").strip()
                        valid_categories = {"identity", "preferences", "projects", "relationships", "wishes", "notes"}
                        if category not in valid_categories:
                            category = "notes"
                        if not key or not value:
                            result_text = "Memory not saved: key and value are required."
                        else:
                            update_memory({category: {key: {"value": value}}})
                            result_text = f"Saved memory: {category}/{key}."
                    elif name == "recall_memory":
                        result_text = search_memory(str(args.get("query") or ""), limit=8)
                    elif self.registry.has(name):
                        context = {
                            "player": self.player,
                            "speak": self.speak,
                            "response": None,
                            "session_memory": self.turns,
                        }
                        result_text = await asyncio.to_thread(
                            self.registry.run, name, args, context
                        )
                    else:
                        result_text = f"Action unavailable: {name}"
                except Exception as exc:
                    logging.exception("Action failed: %s", name)
                    result_text = f"Action failed: {type(exc).__name__}: {exc}"

                self.log(f"{name}: {str(result_text)[:500]}")
                tool_results.append({
                    "id": call.get("id") or f"call_{len(tool_results)}",
                    "name": name,
                    "result": str(result_text),
                })

            self.turns.append({"role": "tool", "results": tool_results})

        self._trim_history()
        return "Tool-call limit reached. The task may be incomplete; check its status before retrying."

    def _trim_history(self):
        # Keep whole user/model/tool groups; never leave a tool response detached
        # from the call that requested it.
        while len(self.turns) > MAX_TURNS:
            self.turns.pop(0)
            # Start at a complete user turn, never at a detached model/tool reply.
            while self.turns and self.turns[0].get("role") != "user":
                self.turns.pop(0)

    async def process_commands(self):
        while not self._closing:
            command = await self.dashboard._command_queue.get()
            self._last_user_activity = time.monotonic()
            self.log(f"USER: {command}")
            try:
                answer = await self.ask(command)
            except brain.NoModel as exc:
                answer = f"Model unavailable: {exc}"
            except Exception as exc:
                logging.exception("Command processing failed")
                answer = f"JARVIS error: {type(exc).__name__}: {exc}"
            self.speak(answer)
            self.dashboard._command_queue.task_done()

    async def _save_session(self):
        if len(self._session_log) < 3:
            return
        language = ""
        memory = load_memory()
        entry = (memory.get("identity") or {}).get("language", {})
        if isinstance(entry, dict):
            language = str(entry.get("value") or "")
        language = language or "English"
        conversation = "\n".join(self._session_log[-40:])
        prompt = (
            f"Summarize this session in 1-2 sentences in {language}. "
            "Focus on durable project progress and decisions. Output only the summary:\n\n"
            + conversation
        )
        try:
            summary = await asyncio.to_thread(brain.ask, self.prompt, [{"role": "user", "text": prompt}], None)
            save_session_summary(summary.get("text", ""), language)
        except Exception:
            logging.exception("Could not save session summary")

    async def run(self):
        self.loop = asyncio.get_running_loop()
        pairing_key = self.dashboard.new_key()
        host_ip = "localhost"
        try:
            # UDP connect selects the active interface without sending data.
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                probe.connect(("8.8.8.8", 80))
                host_ip = probe.getsockname()[0]
            finally:
                probe.close()
        except OSError:
            pass
        print("\n" + "=" * 58)
        print("JARVIS HEADLESS DASHBOARD")
        print(f"Pairing key: {pairing_key}")
        print(f"Local URL: http://localhost:8000")
        print(f"Phone URL: http://{host_ip}:8000")
        print("Pairing key expires in 10 minutes.")
        print("=" * 58 + "\n")

        serve_task = asyncio.create_task(self.dashboard.serve(), name="dashboard")
        command_task = asyncio.create_task(self.process_commands(), name="commands")
        try:
            await asyncio.sleep(0.5)
            self._ready = True
            try:
                self.routines.session_started(awake=True)
            except Exception:
                logging.exception("Routine startup notification failed")

            done, _pending = await asyncio.wait(
                {serve_task, command_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                task.result()
        finally:
            self._closing = True
            self._ready = False

            # Stop background schedulers before cancelling the async services.
            # Their joins run in a thread so the event loop stays responsive.
            try:
                await asyncio.to_thread(routine_desktop.shutdown, 2.0)
            except Exception:
                logging.exception("Routine scheduler shutdown failed")
            try:
                await asyncio.to_thread(task_desktop.shutdown, 2.0)
            except Exception:
                logging.exception("Task engine shutdown failed")

            for task in (command_task, serve_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(command_task, serve_task, return_exceptions=True)
            await self._save_session()


async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    app = HeadlessJarvis()
    await app.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[JARVIS] Shutdown requested.")
