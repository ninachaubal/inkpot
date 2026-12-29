#!/usr/bin/env python3
"""Real-terminal `tmux` PTY end-to-end UX & coding-tools verification for `inkpot studio`.

Drives the compiled `inkpot studio` binary inside a real `tmux` PTY against a loopback mock
HTTP/SSE server with fresh temporary `--workspace` and `--characters` directories, exercising:
  1. 400-char single-shot paste in Chat composer (auto-grow + cursor-following scroll).
  2. Multi-line bracketed paste (`\\x1b[200~line1\\nline2\\nline3\\x1b[201~`) without premature submit.
  3. Mouse click + drag on 2D X/Y pad, pad tabs (`2·Mind`), `HOT` overdrive badge, Character
     Switcher click + outside-click dismiss, `^A` A/B Split + `Snap A vs Live B` + `[Pin Snap A]`.
  4. Live `pi 4` coding tools drive in Chat (`^L Tools` -> `[pi 4]` -> `write`/`read`/`edit`/`bash`
     verified on disk inside `--workspace`).
  5. Live Character tab + slider click/drag + UCE Picker fuzzy search + Inkblot (^W) 350-char
     bracketed paste (`END_AGENT_777` visible) + multi-tool sculpt + workspace `write` (`lore.md`)
     + REAL `inkpot-basis-v1.safetensors` cartridge synthesis on disk + `POST /v1/characters/reload`.
  6. Resize stress (`128x38` -> `160x40` 3-col -> `88x24` narrow with zero header collision)
     + clean `Ctrl+Q` exit.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import shlex
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable


def run_tmux(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["tmux", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def send_raw_bytes(session: str, data: bytes) -> None:
    """Send exact raw bytes into the tmux pane's PTY input via `send-keys -H`."""
    # Chunk to stay well under argv limits on long pastes.
    chunk_size = 128
    for off in range(0, len(data), chunk_size):
        chunk = data[off : off + chunk_size]
        hex_args = [f"{b:02x}" for b in chunk]
        run_tmux("send-keys", "-H", "-t", session, *hex_args)


def send_bracketed_paste(session: str, text: str) -> None:
    payload = b"\x1b[200~" + text.encode("utf-8") + b"\x1b[201~"
    send_raw_bytes(session, payload)


def send_mouse_click(session: str, col_1based: int, row_1based: int) -> None:
    seq = f"\x1b[<0;{col_1based};{row_1based}M\x1b[<0;{col_1based};{row_1based}m".encode("ascii")
    send_raw_bytes(session, seq)


def send_mouse_drag(
    session: str,
    col0: int,
    row0: int,
    col1: int,
    row1: int,
) -> None:
    down = f"\x1b[<0;{col0};{row0}M".encode("ascii")
    mid_c = (col0 + col1) // 2
    mid_r = (row0 + row1) // 2
    drag1 = f"\x1b[<32;{mid_c};{mid_r}M".encode("ascii")
    drag2 = f"\x1b[<32;{col1};{row1}M".encode("ascii")
    up = f"\x1b[<0;{col1};{row1}m".encode("ascii")
    send_raw_bytes(session, down)
    time.sleep(0.05)
    send_raw_bytes(session, drag1)
    time.sleep(0.05)
    send_raw_bytes(session, drag2)
    time.sleep(0.05)
    send_raw_bytes(session, up)


def capture_screen(session: str) -> str:
    res = run_tmux("capture-pane", "-p", "-t", session)
    return res.stdout


def wait_for(
    session: str,
    predicate: Callable[[str], bool],
    desc: str,
    timeout: float = 12.0,
) -> str:
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        last = capture_screen(session)
        if predicate(last):
            return last
        time.sleep(0.08)
    raise AssertionError(f"Timed out waiting for {desc}.\n--- LAST SCREEN ---\n{last}\n--- END ---")


def find_text_1based(screen: str, needle: str, offset_x: int = 1) -> tuple[int, int]:
    """Return 1-based (col, row) for the first occurrence of `needle` in `screen`."""
    for y, line in enumerate(screen.splitlines()):
        x = line.find(needle)
        if x != -1:
            return (x + 1 + offset_x, y + 1)
    raise AssertionError(f"Could not locate {needle!r} on screen:\n{screen}")


class MockStudioState:
    def __init__(self, chars_dir: Path) -> None:
        self.lock = threading.Lock()
        self.chars_dir = chars_dir
        self.chat_requests: list[dict] = []
        self.reload_calls: int = 0
        self.multiline_received: str | None = None
        self.pi4_verified_bash_output: bool = False
        self.agent_tools_seen: list[str] = []


def start_mock_server(state: MockStudioState) -> tuple[socketserver.TCPServer, int]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _send_json(self, obj: dict, code: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _send_sse(self, events: list[dict | str]) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for ev in events:
                if isinstance(ev, str):
                    line = f"data: {ev}\n\n"
                else:
                    line = f"data: {json.dumps(ev)}\n\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()

        def _scan_models(self) -> list[dict]:
            knobs = [
                "warmth",
                "pushback",
                "thinking_economy",
                "rigor",
                "boldness",
                "candor",
                "custom_x",
                "custom_y",
            ]
            models: list[dict] = [{"id": "inkling-2-mini", "available_knobs": []}]
            if state.chars_dir.is_dir():
                for child in sorted(state.chars_dir.iterdir()):
                    if not child.is_dir():
                        continue
                    cid = child.name
                    name = cid
                    desc = ""
                    cjson = child / "character.json"
                    if cjson.is_file():
                        try:
                            meta = json.loads(cjson.read_text(encoding="utf-8"))
                            name = meta.get("name", cid)
                            desc = meta.get("description", "")
                        except Exception:
                            pass
                    models.append(
                        {
                            "id": cid,
                            "name": name,
                            "description": desc,
                            "default_knobs": {"warmth": 0.4, "pushback": 0.6},
                            "available_knobs": knobs,
                            "param_bytes": 12 * 1024 * 1024,
                        }
                    )
            return models

        def do_GET(self) -> None:
            if self.path == "/health":
                models = self._scan_models()
                chars = [m["id"] for m in models if m["id"] != "inkling-2-mini"]
                self._send_json(
                    {
                        "status": "ok",
                        "backend": "mock-pty",
                        "model": "inkling-2-mini",
                        "characters": chars,
                        "max_ctx": 8192,
                    }
                )
            elif self.path == "/v1/models":
                self._send_json({"object": "list", "data": self._scan_models()})
            else:
                self._send_json({"error": "not found"}, code=404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8") or "{}")

            if self.path == "/v1/characters/reload":
                with state.lock:
                    state.reload_calls += 1
                models = self._scan_models()
                chars = [m["id"] for m in models if m["id"] != "inkling-2-mini"]
                self._send_json(
                    {"status": "ok", "characters": chars, "characters_count": len(chars)}
                )
                return

            if self.path != "/v1/chat/completions":
                self._send_json({"error": "not found"}, code=404)
                return

            with state.lock:
                state.chat_requests.append(body)

            tools = body.get("tools") or []
            tool_names = [t.get("function", {}).get("name", "") for t in tools]
            messages = body.get("messages") or []

            # Count tool messages since the most recent user message
            last_user_idx = -1
            last_user_content = ""
            for i, m in enumerate(messages):
                if m.get("role") == "user":
                    last_user_idx = i
                    last_user_content = m.get("content", "")
            recent_tools = [
                m for m in messages[last_user_idx + 1 :] if m.get("role") == "tool"
            ]

            # 1. Inkblot (^W) request (stock inkling-2-mini + ignore_character_system + synthesize_character)
            if body.get("ignore_character_system") and "synthesize_character" in tool_names:
                with state.lock:
                    state.agent_tools_seen = list(tool_names)
                if len(recent_tools) == 0:
                    self._send_sse(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "ag_0",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "set_dials",
                                                        "arguments": json.dumps(
                                                            {"dials": {"warmth": 0.9, "pushback": 1.3}}
                                                        ),
                                                    },
                                                },
                                                {
                                                    "index": 1,
                                                    "id": "ag_1",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "add_dialogue_anchor",
                                                        "arguments": json.dumps(
                                                            {
                                                                "kind": "gold",
                                                                "user": "Tell me of the herbs.",
                                                                "reply": "Fresh rue and rosemary, weighed to the scruple.",
                                                            }
                                                        ),
                                                    },
                                                },
                                                {
                                                    "index": 2,
                                                    "id": "ag_2",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "write",
                                                        "arguments": json.dumps(
                                                            {
                                                                "path": "lore.md",
                                                                "content": "# Salvage Lore\nStation Bay 7 tether logs, L4 ring.\n",
                                                            }
                                                        ),
                                                    },
                                                },
                                                {
                                                    "index": 3,
                                                    "id": "ag_3",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "synthesize_character",
                                                        "arguments": "{}",
                                                    },
                                                },
                                            ]
                                        }
                                    }
                                ]
                            },
                            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                            "[DONE]",
                        ]
                    )
                else:
                    self._send_sse(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "content": "AGENT_SYNTH_DONE: Sculpted dials, added gold anchor, wrote lore.md, and triggered live synthesis."
                                        }
                                    }
                                ]
                            },
                            {
                                "choices": [{"delta": {}, "finish_reason": "stop"}],
                                "timings": {"predicted_per_second": 42.0},
                            },
                            "[DONE]",
                        ]
                    )
                return

            # 2. Live `pi 4` coding tools drive in Chat
            if "PI4_DRIVE" in last_user_content and set(["read", "write", "edit", "bash"]).issubset(
                set(tool_names)
            ):
                step = len(recent_tools)
                if step == 0:
                    tc = {
                        "index": 0,
                        "id": "pi4_0",
                        "type": "function",
                        "function": {
                            "name": "write",
                            "arguments": json.dumps(
                                {"path": "hello.txt", "content": "Hello from Inkpot!\n"}
                            ),
                        },
                    }
                    self._send_sse(
                        [
                            {"choices": [{"delta": {"tool_calls": [tc]}}]},
                            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                            "[DONE]",
                        ]
                    )
                elif step == 1:
                    tc = {
                        "index": 0,
                        "id": "pi4_1",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": json.dumps({"path": "hello.txt"}),
                        },
                    }
                    self._send_sse(
                        [
                            {"choices": [{"delta": {"tool_calls": [tc]}}]},
                            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                            "[DONE]",
                        ]
                    )
                elif step == 2:
                    tc = {
                        "index": 0,
                        "id": "pi4_2",
                        "type": "function",
                        "function": {
                            "name": "edit",
                            "arguments": json.dumps(
                                {
                                    "path": "hello.txt",
                                    "old_text": "Hello from Inkpot!",
                                    "new_text": "Hello from Inkpot P6!",
                                }
                            ),
                        },
                    }
                    self._send_sse(
                        [
                            {"choices": [{"delta": {"tool_calls": [tc]}}]},
                            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                            "[DONE]",
                        ]
                    )
                elif step == 3:
                    tc = {
                        "index": 0,
                        "id": "pi4_3",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "cat hello.txt"}),
                        },
                    }
                    self._send_sse(
                        [
                            {"choices": [{"delta": {"tool_calls": [tc]}}]},
                            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                            "[DONE]",
                        ]
                    )
                else:
                    last_out = recent_tools[-1].get("content", "")
                    if "Hello from Inkpot P6!" in last_out:
                        with state.lock:
                            state.pi4_verified_bash_output = True
                    self._send_sse(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "content": "PI4_COMPLETE: Hello from Inkpot P6!"
                                        }
                                    }
                                ]
                            },
                            {
                                "choices": [{"delta": {}, "finish_reason": "stop"}],
                                "timings": {"predicted_per_second": 38.5},
                            },
                            "[DONE]",
                        ]
                    )
                return

            # 3. Multiline paste submit verification
            if "line1\nline2\nline3" in last_user_content:
                with state.lock:
                    state.multiline_received = last_user_content
                self._send_sse(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": "MULTILINE_OK: received all 3 lines intact."
                                    }
                                }
                            ]
                        },
                        {
                            "choices": [{"delta": {}, "finish_reason": "stop"}],
                            "timings": {"predicted_per_second": 33.0},
                        },
                        "[DONE]",
                    ]
                )
                return

            # Default echo reply
            model_id = body.get("model", "mock")
            self._send_sse(
                [
                    {"choices": [{"delta": {"content": f"Mock reply from {model_id}."}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                    "[DONE]",
                ]
            )

    class ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ReusableTCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def seed_characters(chars_dir: Path) -> None:
    vex = chars_dir / "orbital_salvage_engineer"
    vex.mkdir(parents=True, exist_ok=True)
    (vex / "character.json").write_text(
        json.dumps(
            {
                "id": "orbital_salvage_engineer",
                "name": "Vex Calder",
                "description": "Dry orbital salvage engineer on an L4 ring station.",
                "system_prompt": "You are Vex Calder, lead orbital salvage engineer in Bay 7.",
                "scale": 1.0,
                "default_knobs": {},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    zora = chars_dir / "zora_navigator"
    zora.mkdir(parents=True, exist_ok=True)
    (zora / "character.json").write_text(
        json.dumps(
            {
                "id": "zora_navigator",
                "name": "Zora Navigator",
                "description": "North Sea harbor pilot.",
                "system_prompt": "You are Zora Navigator.",
                "scale": 1.0,
                "default_knobs": {},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Real tmux PTY E2E test suite for inkpot studio")
    ap.add_argument("--bin", required=True, help="Path to compiled inkpot binary")
    ap.add_argument("--basis", required=True, help="Path to inkpot-basis-v1.safetensors")
    ap.add_argument("--uce-dir", default=None, help="Optional path to uce-gemma directory")
    ap.add_argument("--keep-tmp", action="store_true", help="Keep temporary dirs on exit")
    args = ap.parse_args()

    bin_path = Path(args.bin).resolve()
    basis_path = Path(args.basis).resolve()
    if not bin_path.is_file():
        print(f"ERROR: binary not found: {bin_path}", file=sys.stderr)
        return 2
    if not basis_path.is_file():
        print(f"ERROR: basis not found: {basis_path}", file=sys.stderr)
        return 2
    if shutil.which("tmux") is None:
        print("ERROR: tmux is required in PATH", file=sys.stderr)
        return 2

    tmp_root = Path(tempfile.mkdtemp(prefix="inkpot-p6-pty-"))
    ws_dir = tmp_root / "workspace"
    chars_dir = tmp_root / "characters"
    ws_dir.mkdir(parents=True, exist_ok=True)
    chars_dir.mkdir(parents=True, exist_ok=True)
    seed_characters(chars_dir)

    state = MockStudioState(chars_dir)
    srv, port = start_mock_server(state)
    session = f"inkpot_p6_pty_{os.getpid()}"

    env_parts = [
        "TERM=xterm-256color",
        f"INKPOT_BASIS={shlex.quote(str(basis_path))}",
    ]
    if args.uce_dir:
        env_parts.append(f"INKPOT_UCE_DIR={shlex.quote(str(Path(args.uce_dir).resolve()))}")

    cmd = (
        f"env {' '.join(env_parts)} "
        f"{shlex.quote(str(bin_path))} studio --allow-bash --agent-workspace-tools "
        f"--server http://127.0.0.1:{port} "
        f"--characters {shlex.quote(str(chars_dir))} "
        f"--workspace {shlex.quote(str(ws_dir))}"
    )

    try:
        run_tmux("new-session", "-d", "-s", session, "-x", "128", "-y", "38", cmd)

        # Wait for studio initial render in Chat (3-column with left THREADS rail at 128x38)
        screen = wait_for(
            session,
            lambda s: "[CHAT]" in s and "THREADS" in s and "CHARACTERS" in s and "orbital_salvage" in s and "1·Tone" in s,
            "initial 3-column Chat render",
        )
        print("[PASS] 0. Launched inkpot studio in 128x38 tmux PTY (3-column THREADS | Chat | Pads)")

        # ---------------------------------------------------------------------
        # 1. 400-char single-shot paste in Chat composer -> grows & scrolls,
        #    END_MARKER_XYZ + cursor `█` ARE VISIBLE!
        # ---------------------------------------------------------------------
        long_text = ("lorem ipsum dolor sit amet " * 16) + "END_MARKER_XYZ"
        assert len(long_text) > 400
        send_bracketed_paste(session, long_text)
        screen = wait_for(
            session,
            lambda s: "END_MARKER_XYZ" in s and "█" in s,
            "400-char paste tail + cursor visibility in Chat composer",
        )
        # Verify composer grew (at least 4 wrapped lines of pasted text visible)
        lorem_rows = [ln for ln in screen.splitlines() if "lorem ipsum" in ln or "END_MARKER_XYZ" in ln]
        assert len(lorem_rows) >= 4, f"Expected auto-grown composer >=4 rows, got {len(lorem_rows)}:\n{screen}"
        # Clear with Ctrl+U
        run_tmux("send-keys", "-t", session, "C-u")
        wait_for(session, lambda s: "END_MARKER_XYZ" not in s, "Ctrl+U clear Chat composer")
        print(f"[PASS] 1. 400-char paste in Chat composer ({len(lorem_rows)} visible rows, END_MARKER_XYZ + cursor visible, Ctrl+U cleared)")

        # ---------------------------------------------------------------------
        # 2. Multi-line bracketed paste (`line1\nline2\nline3`) in Chat composer:
        #    does NOT prematurely submit; all 3 lines stay in composer until Enter!
        # ---------------------------------------------------------------------
        reqs_before = len(state.chat_requests)
        send_bracketed_paste(session, "line1\nline2\nline3")
        screen = wait_for(
            session,
            lambda s: "line1" in s and "line2" in s and "line3" in s,
            "all 3 bracketed-paste lines visible in composer",
        )
        time.sleep(0.35)
        with state.lock:
            assert len(state.chat_requests) == reqs_before, (
                f"Bracketed multi-line paste prematurely submitted! Requests: {len(state.chat_requests)}"
            )
        # Now press Enter -> submits all 3 lines together
        run_tmux("send-keys", "-t", session, "Enter")
        wait_for(session, lambda s: "MULTILINE_OK" in s, "multiline message submitted and replied")
        with state.lock:
            assert state.multiline_received == "line1\nline2\nline3", (
                f"Expected exact 3-line submission, got {state.multiline_received!r}"
            )
        print("[PASS] 2. Multi-line bracketed paste stayed in composer until Enter and submitted intact")

        # ---------------------------------------------------------------------
        # 3. Mouse click + drag on X/Y pad + pad tab (`2·Mind`) + `HOT` badge;
        #    Character Switcher click + outside-click dismiss;
        #    `^A` A/B Split + `Snap A vs Live B` + `[Pin Snap A]`
        # ---------------------------------------------------------------------
        screen = capture_screen(session)
        # Click `2·Mind` pad tab
        col, row = find_text_1based(screen, "2·Mind", offset_x=2)
        send_mouse_click(session, col, row)
        screen = wait_for(
            session,
            lambda s: "Rigor" in s and "↑" in s,
            "2·Mind pad tab active",
        )
        # Find pad top-right corner by locating `↑ ` row and dragging inside pad to extreme top-right (+2.0, +2.0) -> HOT badge
        lines = screen.splitlines()
        up_row = next(i for i, ln in enumerate(lines) if "↑ " in ln)
        div_x = lines[up_row].rfind("│")
        assert div_x != -1, f"Could not find right-rail divider:\n{screen}"
        pad_left_col = div_x + 4
        pad_right_col = div_x + 34
        pad_top_row = up_row + 2  # 1-based row of pad top
        pad_mid_row = pad_top_row + 4
        send_mouse_drag(session, pad_left_col + 2, pad_mid_row, pad_right_col, pad_top_row)
        screen = wait_for(
            session,
            lambda s: "HOT" in s and "+2.0" in s,
            "HOT overdrive badge after pad mouse drag",
        )
        # Click Character Switcher pill `● orbital_salv` -> verify modal opens -> outside click dismisses
        cs_col, cs_row = find_text_1based(screen, "● orbital_salv", offset_x=3)
        send_mouse_click(session, cs_col, cs_row)
        wait_for(session, lambda s: "CHARACTER SWITCHER" in s, "Character Switcher modal open")
        # Outside click at top-left (col=2, row=2)
        send_mouse_click(session, 2, 2)
        wait_for(session, lambda s: "CHARACTER SWITCHER" not in s, "Character Switcher outside-click dismiss")

        # Ctrl+A opens A/B Split -> click `Snap A vs Live B` -> click `[Pin Snap A]`
        run_tmux("send-keys", "-t", session, "C-a")
        screen = wait_for(session, lambda s: "Snap A vs Live B" in s, "A/B Split mode bar")
        snap_c, snap_r = find_text_1based(screen, "Snap A vs Live B", offset_x=3)
        send_mouse_click(session, snap_c, snap_r)
        screen = wait_for(session, lambda s: "[Pin Snap A]" in s, "Snap A vs Live B active with [Pin Snap A]")
        pin_c, pin_r = find_text_1based(screen, "[Pin Snap A]", offset_x=3)
        send_mouse_click(session, pin_c, pin_r)
        wait_for(session, lambda s: "Pinned Snap A" in s or "A · SNAP" in s, "Pin Snap A clicked")
        # Exit A/B Split
        run_tmux("send-keys", "-t", session, "C-a")
        wait_for(session, lambda s: "A/B SPLIT" not in s, "Exited A/B Split")
        print("[PASS] 3. Mouse pad drag (2·Mind + HOT), Character Switcher + outside-click dismiss, A/B Split Snap A + Pin Snap A")

        # ---------------------------------------------------------------------
        # 4. Live `pi 4` coding tools drive in Chat:
        #    click `^L Tools` -> click `[pi 4]` -> dismiss -> send prompt ->
        #    write -> read -> edit -> bash -> verify file on disk & reply in Chat
        # ---------------------------------------------------------------------
        screen = capture_screen(session)
        tc_col, tc_row = find_text_1based(screen, "^L Tools", offset_x=2)
        send_mouse_click(session, tc_col, tc_row)
        screen = wait_for(
            session,
            lambda s: "TOOLS & WORKSPACE" in s and "pi 4" in s,
            "Tools modal open with pi 4 preset",
        )
        pi4_col, pi4_row = find_text_1based(screen, "[pi 4", offset_x=3)
        send_mouse_click(session, pi4_col, pi4_row)
        wait_for(session, lambda s: "(4 enabled" in s, "pi 4 preset enabled 4 tools")
        # Dismiss modal with Esc
        run_tmux("send-keys", "-t", session, "Escape")
        wait_for(session, lambda s: "^L Tools (4)" in s, "Tools modal closed with ^L Tools (4)")

        # Send PI4_DRIVE prompt
        send_bracketed_paste(session, "PI4_DRIVE please create, read, edit, and cat hello.txt")
        time.sleep(0.1)
        run_tmux("send-keys", "-t", session, "Enter")
        screen = wait_for(
            session,
            lambda s: "PI4_COMPLETE: Hello from Inkpot P6!" in s,
            "pi 4 coding tool loop completion in Chat",
            timeout=15.0,
        )
        hello_path = ws_dir / "hello.txt"
        assert hello_path.is_file(), f"Expected {hello_path} to exist on disk"
        hello_content = hello_path.read_text(encoding="utf-8")
        assert hello_content == "Hello from Inkpot P6!\n", f"Unexpected hello.txt content: {hello_content!r}"
        assert state.pi4_verified_bash_output, "bash tool did not echo edited hello.txt content"
        print("[PASS] 4. Live pi 4 coding tools drive (write -> read -> edit -> bash) verified on disk and in Chat")

        # ---------------------------------------------------------------------
        # 5. Live Character tab + slider click/drag + UCE Picker fuzzy search +
        #    Inkblot (^W) 350-char paste (`END_AGENT_777` visible) +
        #    set_dials + add_dialogue_anchor + write(lore.md) + REAL synthesize_character!
        # ---------------------------------------------------------------------
        run_tmux("send-keys", "-t", session, "Tab")
        screen = wait_for(
            session,
            lambda s: "RESTING IDENTITY" in s and "Warmth" in s and "[✦ Inkblot]" in s,
            "Character workbench tab",
        )
        # Drag Warmth slider bar with real mouse events
        lines = screen.splitlines()
        warmth_y = next(i for i, ln in enumerate(lines) if "Warmth" in ln and "─" in ln)
        warmth_line = lines[warmth_y]
        slider_start = warmth_line.find("─")
        if slider_start == -1:
            slider_start = warmth_line.find("●")
        assert slider_start != -1, f"Could not find Warmth slider bar: {warmth_line!r}"
        # Click near left end of slider -> negative value
        send_mouse_drag(session, slider_start + 5, warmth_y + 1, slider_start + 1, warmth_y + 1)
        wait_for(
            session,
            lambda s: "unsynthesized changes" in s or "unsaved" in s,
            "dirty indicator after Warmth slider mouse drag",
        )

        # Click UCE Picker `[Search / Pick ▾]` -> fuzzy search `archaic` -> toggle -> Esc
        screen = capture_screen(session)
        uce_col, uce_row = find_text_1based(screen, "[Search / Pick", offset_x=3)
        send_mouse_click(session, uce_col, uce_row)
        wait_for(session, lambda s: "UCE / VOICE PICKER" in s, "UCE Picker modal open")
        run_tmux("send-keys", "-t", session, "-l", "archaic")
        wait_for(session, lambda s: "archaic_literary" in s, "UCE fuzzy filter shows archaic_literary")
        run_tmux("send-keys", "-t", session, "Enter")
        wait_for(session, lambda s: "[x] " in s, "UCE archetype toggled [x]")
        run_tmux("send-keys", "-t", session, "Escape")
        wait_for(session, lambda s: "UCE / VOICE PICKER" not in s and "archaic_literary" in s, "UCE pin visible on Character sheet")

        # Click `[✦ Inkblot]` tab
        screen = capture_screen(session)
        ag_col, ag_row = find_text_1based(screen, "[✦ Inkblot", offset_x=3)
        send_mouse_click(session, ag_col, ag_row)
        wait_for(session, lambda s: "✦ Inkblot (" in s, "Inkblot tab open")

        # 350-char paste + bracketed multi-line paste in Agent composer -> END_AGENT_777 + cursor VISIBLE!
        agent_paste = ("sculpting lore and voice notes " * 12) + "\nsecond_line\nEND_AGENT_777"
        assert len(agent_paste) > 350
        ag_reqs_before = len(state.chat_requests)
        send_bracketed_paste(session, agent_paste)
        screen = wait_for(
            session,
            lambda s: "END_AGENT_777" in s and "█" in s,
            "350-char paste tail END_AGENT_777 + cursor visible in Agent composer",
        )
        time.sleep(0.3)
        with state.lock:
            assert len(state.chat_requests) == ag_reqs_before, "Agent bracketed paste prematurely submitted!"
        # Clear with Ctrl+U
        run_tmux("send-keys", "-t", session, "C-u")
        wait_for(session, lambda s: "END_AGENT_777" not in s, "Ctrl+U cleared Agent composer")

        # Send real prompt to Inkblot -> executes set_dials, add_dialogue_anchor, write(lore.md), synthesize_character!
        reloads_before = state.reload_calls
        send_bracketed_paste(session, "Sculpt Vex Calder, write lore.md, and synthesize.")
        time.sleep(0.1)
        run_tmux("send-keys", "-t", session, "Enter")
        wait_for(
            session,
            lambda s: "AGENT_SYNTH_DONE" in s,
            "Inkblot summary after multi-tool + synthesis",
            timeout=20.0,
        )

        # Wait for async REAL synthesis + POST /v1/characters/reload!
        char_out = chars_dir / "orbital_salvage_engineer"
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if (
                (char_out / "adapter_model.safetensors").is_file()
                and (char_out / "knobs.safetensors").is_file()
                and (char_out / "character.json").is_file()
                and (char_out / "spec.json").is_file()
                and state.reload_calls > reloads_before
            ):
                break
            time.sleep(0.15)

        lore_path = ws_dir / "lore.md"
        assert lore_path.is_file(), f"Expected {lore_path} to exist inside --workspace"
        assert "Station Bay 7" in lore_path.read_text(encoding="utf-8")
        for fname in ["adapter_model.safetensors", "knobs.safetensors", "character.json", "spec.json"]:
            fp = char_out / fname
            assert fp.is_file() and fp.stat().st_size > 0, f"Missing or empty synthesized artifact {fp}"
        assert state.reload_calls > reloads_before, "Studio did not call POST /v1/characters/reload!"
        for expected_tool in ["new_character", "set_dials", "add_dialogue_anchor", "synthesize_character", "read", "write", "edit", "ls", "find", "grep"]:
            assert expected_tool in state.agent_tools_seen, f"Agent missing tool {expected_tool}"
        assert "bash" not in state.agent_tools_seen, "Inkblot must NEVER receive bash schema"
        print(
            "[PASS] 5. Character slider drag + UCE fuzzy search + Inkblot 350-char paste + "
            f"lore.md + REAL cartridge synthesis ({(char_out / 'adapter_model.safetensors').stat().st_size} B adapter, "
            f"{(char_out / 'knobs.safetensors').stat().st_size} B knobs) + POST /v1/characters/reload"
        )

        # ---------------------------------------------------------------------
        # 6. Resize stress (128x38 -> 160x40 3-col -> 88x24 narrow) + clean Ctrl+Q exit
        # ---------------------------------------------------------------------
        run_tmux("resize-window", "-t", session, "-x", "160", "-y", "40")
        wait_for(
            session,
            lambda s: "RESTING IDENTITY" in s and "VOICE ANCHORS" in s and "✦ Inkblot (" in s,
            "160x40 3-column Character workbench",
        )
        print("[PASS] 6a. Resized to 160x40 3-column Character workbench cleanly")

        # Mark dirty with a quick dial click so narrow 88x24 header tests `[CHARACTER · unsaved ●]` too!
        screen_wide = capture_screen(session)
        warmth_y_w = next(i for i, ln in enumerate(screen_wide.splitlines()) if "Warmth" in ln and "─" in ln)
        warmth_ln_w = screen_wide.splitlines()[warmth_y_w]
        sl_x = warmth_ln_w.find("─")
        if sl_x != -1:
            send_mouse_click(session, sl_x + 3, warmth_y_w + 1)
            wait_for(session, lambda s: "unsynthesized changes" in s or "unsaved" in s, "dirty state before 88x24 resize")
        run_tmux("resize-window", "-t", session, "-x", "88", "-y", "24")
        screen_narrow = wait_for(
            session,
            lambda s: "Chat (Tab)" in s and "unsaved" in s and "inkpot" in s,
            "88x24 narrow Character header with unsaved badge",
        )
        hdr_line = screen_narrow.splitlines()[1]
        chat_idx = hdr_line.find("Chat (Tab)")
        assert chat_idx >= 2 and hdr_line[chat_idx - 1] == " ", (
            f"Header collision at 88x24! Line 1: {hdr_line!r}"
        )
        # Also verify narrow Chat view at 88x24
        run_tmux("send-keys", "-t", session, "Tab")
        screen_narrow_chat = wait_for(
            session,
            lambda s: "[CHAT]" in s and "^L Tools" in s,
            "88x24 narrow Chat view + right rail",
        )
        chat_hdr = screen_narrow_chat.splitlines()[1]
        pill_idx = chat_hdr.find("[CHAT]")
        assert pill_idx >= 2 and chat_hdr[pill_idx - 1] == " ", (
            f"Chat header collision at 88x24! Line 1: {chat_hdr!r}"
        )
        print(f"[PASS] 6b. Resized to 88x24 narrow cleanly (zero header overlap: {hdr_line.strip()!r})")

        # Clean Ctrl+Q exit
        run_tmux("send-keys", "-t", session, "C-q")
        deadline = time.monotonic() + 5.0
        exited = False
        while time.monotonic() < deadline:
            chk = run_tmux("has-session", "-t", session, check=False)
            if chk.returncode != 0:
                exited = True
                break
            time.sleep(0.1)
        assert exited, "inkpot studio did not exit cleanly on Ctrl+Q!"
        print("[PASS] 6c. Clean Ctrl+Q exit verified")

        # 7. Verify default invocation (WITHOUT --allow-bash) gates bash cleanly in Tools modal
        gated_session = f"inkpot_gated_pty_{os.getpid()}"
        gated_cmd = (
            f"env {' '.join(env_parts)} "
            f"{shlex.quote(str(bin_path))} studio "
            f"--server http://127.0.0.1:{port} "
            f"--characters {shlex.quote(str(chars_dir))} "
            f"--workspace {shlex.quote(str(ws_dir))}"
        )
        try:
            run_tmux("new-session", "-d", "-s", gated_session, "-x", "128", "-y", "38", gated_cmd)
            screen_g = wait_for(
                gated_session,
                lambda s: "[CHAT]" in s and "^L Tools" in s,
                "default (no --allow-bash) studio launch",
            )
            tc_col, tc_row = find_text_1based(screen_g, "^L Tools", offset_x=2)
            send_mouse_click(gated_session, tc_col, tc_row)
            screen_gt = wait_for(
                gated_session,
                lambda s: "TOOLS & WORKSPACE" in s and "[unsandboxed — pass --allow-bash]" in s,
                "Tools modal shows bash disabled by default",
            )
            pi4_col, pi4_row = find_text_1based(screen_gt, "[pi 4", offset_x=3)
            send_mouse_click(gated_session, pi4_col, pi4_row)
            wait_for(
                gated_session,
                lambda s: "(3 enabled" in s,
                "pi 4 preset without --allow-bash enables 3 file tools (not bash)",
            )
            run_tmux("send-keys", "-t", gated_session, "Escape")
            run_tmux("send-keys", "-t", gated_session, "C-q")
            print("[PASS] 7. Default launch (no --allow-bash) gates bash cleanly in UI and presets")
        finally:
            run_tmux("kill-session", "-t", gated_session, check=False)

        print("\nALL 7 PTY E2E CHECKS PASSED!")
        return 0
    finally:
        run_tmux("kill-session", "-t", session, check=False)
        srv.shutdown()
        srv.server_close()
        if not args.keep_tmp:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
