"""`hangar install-service`: run the endpoint under systemd (user units), so it survives crashes and reboots.

Two units. hangar.socket holds the listening port; systemd keeps it open while hangar.service restarts, so a
connection that arrives during a restart waits instead of being refused. hangar.service runs `hangar serve`; on stop
it gets SIGTERM and lets the requests in progress finish (HANGAR_DRAIN_S). KillMode=process: stopping the proxy
never stops the models it started, so a restart keeps every engine and its caches.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import config, proxy

UNIT_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "systemd" / "user"
PASS_ENV = ("HANGAR_HOME", "HANGAR_RECIPES", "HANGAR_ENGINES", "HANGAR_CONFIG", "HANGAR_HEADROOM_MIB",
            "HANGAR_MIN_RESIDENCY_S", "HANGAR_DRAIN_S", "HANGAR_WATCHDOG_S", "HANGAR_BASE_PORT", "HANGAR_ALLOWED_HOSTS",
            "HF_HUB_DISABLE_XET")


def _q(v):
    """A value for an Environment= line."""
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def units(port, python=None, env=None):
    """The two unit files as text, for the port and the current environment."""
    python = python or sys.executable
    env = dict(os.environ if env is None else env)
    lines = [f"Environment=HANGAR_HOME={_q(env.get('HANGAR_HOME', config.HOME))}"]
    lines += [f"Environment={k}={_q(env[k])}" for k in PASS_ENV if k != "HANGAR_HOME" and k in env]
    if (config.ROOT / "hangar.sh").exists():             # running from a checkout, not an installed package
        lines.append(f"Environment=PYTHONPATH={_q(config.ROOT)}")
    lines.append(f"Environment=PATH={_q(env.get('PATH', '/usr/local/bin:/usr/bin:/bin'))}")
    socket = f"""[Unit]
Description=hangar endpoint (listening socket)

[Socket]
ListenStream=127.0.0.1:{port}
NoDelay=true

[Install]
WantedBy=sockets.target
"""
    service = f"""[Unit]
Description=hangar: local models behind one OpenAI-compatible endpoint
Requires=hangar.socket
After=hangar.socket network.target

[Service]
ExecStart={python} -m hangar serve --port {port}
{chr(10).join(lines)}
Restart=always
RestartSec=2
KillMode=process
TimeoutStopSec={int(proxy.DRAIN_S) + 60}

[Install]
WantedBy=default.target
"""
    return {"hangar.socket": socket, "hangar.service": service}


def _systemctl(*args):
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)


def install(port):
    if not shutil.which("systemctl"):
        raise RuntimeError("systemctl not found: install-service needs systemd (Linux)")
    UNIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in units(port).items():
        (UNIT_DIR / name).write_text(text)
        print(f"wrote {UNIT_DIR / name}")
    for args in (("daemon-reload",), ("enable", "--now", "hangar.socket"), ("enable", "hangar.service"),
                 ("restart", "hangar.service")):
        r = _systemctl(*args)
        if r.returncode:
            raise RuntimeError(f"systemctl --user {' '.join(args)}: {r.stderr.strip()}")
    print(f"hangar is running as a service on http://127.0.0.1:{port}/v1")
    linger = subprocess.run(["loginctl", "show-user", os.environ.get("USER", ""), "-p", "Linger"],
                            capture_output=True, text=True).stdout.strip()
    if linger != "Linger=yes":
        print("To keep it running after you log out and start it at boot: sudo loginctl enable-linger $USER")
    print("Restart (requests in progress finish first): systemctl --user restart hangar\n"
          "Logs: journalctl --user -u hangar -f")


def uninstall():
    for args in (("disable", "--now", "hangar.service"), ("disable", "--now", "hangar.socket")):
        _systemctl(*args)
    for name in ("hangar.service", "hangar.socket"):
        (UNIT_DIR / name).unlink(missing_ok=True)
    _systemctl("daemon-reload")
    print("removed the hangar service; models it started keep running until: hangar down all")
