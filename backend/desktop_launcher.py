from __future__ import annotations

import ctypes
import faulthandler
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

APP_TITLE = "LinguaVoice AI"
APP_VERSION = "1.0.0-rc.1"
MUTEX_NAME = "Local\\LinguaVoiceAI_SingleInstance_v1"
ERROR_ALREADY_EXISTS = 183


def get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def get_data_dir(base_dir: Path) -> Path:
    if env_data := os.environ.get("LINGUAVOICE_DATA_DIR"):
        data_dir = Path(env_data)
    elif (base_dir / ".portable").exists():
        data_dir = base_dir / "data"
    else:
        local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        data_dir = Path(local_app_data) / "LinguaVoiceAI"
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        data_dir = base_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def find_free_port(preferred: int = 8000) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("No available local TCP port found on 127.0.0.1.")


def check_required_models(models_dir: Path) -> tuple[bool, str]:
    required = [
        models_dir / "whisper-small-int8" / "model.bin",
        models_dir / "nllb-200-int8" / "model.bin",
        models_dir / "nllb-200-int8" / "tokenizer.json",
    ]
    missing = [str(p.relative_to(models_dir)) for p in required if not p.is_file()]
    if missing:
        return False, "Missing required offline model files:\n" + "\n".join(f"- {m}" for m in missing)
    return True, "All required offline models verified."


def configure_environment(base_dir: Path, data_dir: Path, port: int) -> None:
    os.environ["LINGUAVOICE_BASE_DIR"] = str(base_dir)
    os.environ["LINGUAVOICE_DATA_DIR"] = str(data_dir)
    os.environ["FRONTEND_DIST_DIR"] = str(base_dir / "frontend" / "dist")
    os.environ["MODEL_CACHE_DIR"] = str(base_dir / "models")
    os.environ["DATABASE_URL"] = f"sqlite:///{(data_dir / 'linguavoice.db').as_posix()}"
    os.environ["APP_ENV"] = "production"
    os.environ["MODEL_OFFLINE_MODE"] = "true"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["BACKEND_HOST"] = "127.0.0.1"
    os.environ["BACKEND_PORT"] = str(port)
    os.environ.setdefault("WHISPER_MODEL", "small")
    os.environ.setdefault("STT_ENGINE", "faster_whisper")
    os.environ.setdefault("MODEL_PROFILE", "high_accuracy")
    os.environ.setdefault("CPU_COMPUTE_TYPE", "int8")
    os.environ.setdefault("ENABLE_FAST_PREVIEW", "true")
    os.environ.setdefault("ENABLE_FALLBACK_TRANSLATION", "true")

    env_file = base_dir / "config" / ".env"
    if env_file.is_file():
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)


class LinguaVoiceDesktopApp:
    def __init__(self, base_dir: Path, data_dir: Path, port: int) -> None:
        self.base_dir = base_dir
        self.data_dir = data_dir
        self.port = port
        self.url = f"http://127.0.0.1:{port}/"
        self.server = None
        self.browser_opened = False
        self.shutting_down = False

        self.root = tk.Tk()
        self.root.title(f"{APP_TITLE} v{APP_VERSION}")
        self.root.geometry("440x240")
        self.root.resizable(False, False)
        self.root.configure(bg="#0F172A")

        icon_path = base_dir / "config" / "LinguaVoiceAI.ico"
        if not icon_path.is_file():
            icon_path = base_dir / "frontend" / "dist" / "favicon.ico"
        if icon_path.is_file():
            try:
                self.root.iconbitmap(default=str(icon_path))
            except Exception:
                pass

        self.status_var = tk.StringVar(value="Starting LinguaVoice AI")
        self.detail_var = tk.StringVar(value="Initializing local offline runtime...")

        frame = tk.Frame(self.root, bg="#0F172A", padx=24, pady=20)
        frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            frame,
            text=APP_TITLE,
            font=("Segoe UI", 18, "bold"),
            fg="#F8FAFC",
            bg="#0F172A",
        ).pack(anchor="w")

        tk.Label(
            frame,
            text=f"Offline Multilingual Speech & Translation  •  v{APP_VERSION}",
            font=("Segoe UI", 9),
            fg="#94A3B8",
            bg="#0F172A",
        ).pack(anchor="w", pady=(2, 16))

        tk.Label(
            frame,
            textvariable=self.status_var,
            font=("Segoe UI", 11, "bold"),
            fg="#38BDF8",
            bg="#0F172A",
        ).pack(anchor="w")

        tk.Label(
            frame,
            textvariable=self.detail_var,
            font=("Segoe UI", 9),
            fg="#CBD5E1",
            bg="#0F172A",
        ).pack(anchor="w", pady=(4, 12))

        self.progress = ttk.Progressbar(frame, mode="indeterminate", length=390)
        self.progress.pack(fill=tk.X, pady=(0, 16))
        self.progress.start(12)

        btn_row = tk.Frame(frame, bg="#0F172A")
        btn_row.pack(fill=tk.X)

        self.open_btn = tk.Button(
            btn_row,
            text="Open LinguaVoice AI",
            command=self.open_browser,
            state=tk.DISABLED,
            bg="#4F46E5",
            fg="#FFFFFF",
            activebackground="#4338CA",
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            padx=14,
            pady=6,
            font=("Segoe UI", 9, "bold"),
        )
        self.open_btn.pack(side=tk.LEFT)

        tk.Button(
            btn_row,
            text="Stop & Exit",
            command=self.shutdown,
            bg="#334155",
            fg="#F8FAFC",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            padx=14,
            pady=6,
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT)

        self.root.protocol("WM_DELETE_WINDOW", self.shutdown)

    def open_browser(self) -> None:
        webbrowser.open(self.url)

    def start_backend(self) -> None:
        self.status_var.set("Checking model files")
        ok, msg = check_required_models(self.base_dir / "models")
        if not ok:
            self.progress.stop()
            messagebox.showerror(f"{APP_TITLE} — Startup Error", msg)
            self.root.destroy()
            return

        if not (self.base_dir / "frontend" / "dist" / "index.html").is_file():
            self.progress.stop()
            messagebox.showerror(
                f"{APP_TITLE} — Startup Error",
                "Compiled frontend assets (frontend/dist/index.html) were not found.",
            )
            self.root.destroy()
            return

        self.status_var.set("Loading speech recognition")
        self.detail_var.set(f"Starting local server on 127.0.0.1:{self.port}...")

        def _run_uvicorn() -> None:
            try:
                import uvicorn
                from app.main import app as fastapi_app

                config = uvicorn.Config(
                    fastapi_app,
                    host="127.0.0.1",
                    port=self.port,
                    log_level="warning",
                    log_config=None,
                    access_log=False,
                )
                self.server = uvicorn.Server(config)
                self.server.run()
            except Exception as exc:
                err_file = self.data_dir / "startup_error.log"
                err_file.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
                self.root.after(0, lambda: messagebox.showerror(f"{APP_TITLE} — Startup Error", str(exc)))

        thread = threading.Thread(target=_run_uvicorn, daemon=True)
        thread.start()
        self.root.after(400, self._poll_readiness)

    def _poll_readiness(self) -> None:
        if self.shutting_down:
            return
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{self.port}/api/ready", timeout=1.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                state = data.get("state", "loading")
                translator_ready = data.get("translator_ready", False)
                if data.get("ready") and translator_ready:
                    self.progress.stop()
                    self.progress.configure(mode="determinate", value=100)
                    self.status_var.set("Ready to use")
                    self.detail_var.set(f"Running offline at {self.url}")
                    self.open_btn.configure(state=tk.NORMAL)
                    if not self.browser_opened:
                        self.browser_opened = True
                        self.open_browser()
                    return
                if data.get("ready") and not translator_ready:
                    self.status_var.set("Loading translation engine")
                    self.detail_var.set("Preparing offline NLLB-200 translator...")
                elif state == "error":
                    self.progress.stop()
                    messagebox.showerror(
                        f"{APP_TITLE} — Model Error",
                        "Speech model failed to initialize. Check model files in the models directory.",
                    )
                    self.shutdown()
                    return
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            pass
        self.root.after(400, self._poll_readiness)

    def shutdown(self) -> None:
        if self.shutting_down:
            return
        self.shutting_down = True
        self.status_var.set("Shutting down...")
        if self.server is not None:
            self.server.should_exit = True
        runtime_file = self.data_dir / "runtime.json"
        try:
            runtime_file.unlink(missing_ok=True)
        except OSError:
            pass
        self.root.after(300, self.root.destroy)

    def run(self) -> None:
        self.root.after(100, self.start_backend)
        self.root.mainloop()


def main() -> int:
    base_dir = get_base_dir()
    data_dir = get_data_dir(base_dir)
    if sys.stdout is None:
        sys.stdout = open(data_dir / "launcher.log", "a", encoding="utf-8", buffering=1)
    if sys.stderr is None:
        sys.stderr = sys.stdout
    try:
        faulthandler.enable(sys.stderr)
    except Exception:
        pass
    print(f"[LinguaVoiceAI] base_dir={base_dir}")
    print(f"[LinguaVoiceAI] data_dir={data_dir}")
    print(f"[LinguaVoiceAI] models_dir={(base_dir / 'models').resolve()}")
    print(f"[LinguaVoiceAI] frontend_dist={(base_dir / 'frontend' / 'dist').resolve()}")
    runtime_file = data_dir / "runtime.json"

    mutex = None
    if sys.platform == "win32":
        mutex = ctypes.windll.kernel32.CreateMutexW(None, False, MUTEX_NAME)
        if ctypes.windll.kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
            if runtime_file.is_file():
                try:
                    info = json.loads(runtime_file.read_text(encoding="utf-8"))
                    port = int(info["port"])
                    webbrowser.open(f"http://127.0.0.1:{port}/")
                    return 0
                except Exception:
                    pass
            messagebox.showinfo(APP_TITLE, f"{APP_TITLE} is already running.")
            return 0

    port = find_free_port(8000)
    configure_environment(base_dir, data_dir, port)
    runtime_file.write_text(json.dumps({"port": port, "pid": os.getpid()}), encoding="utf-8")

    # Ensure backend package is importable when running un-frozen
    backend_dir = base_dir / "backend"
    if backend_dir.is_dir() and str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    try:
        app = LinguaVoiceDesktopApp(base_dir, data_dir, port)
        app.run()
    finally:
        if mutex is not None and sys.platform == "win32":
            ctypes.windll.kernel32.CloseHandle(mutex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
