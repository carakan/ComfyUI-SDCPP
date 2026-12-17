#!/usr/bin/env python3
"""Integration tests for the SDServer backend of ComfyUI-SDCPP.

These tests do NOT start a real sd-server. A tiny Python HTTP server
mimics the native /sdcpp/v1 API surface (models/status, models/load,
models/unload, img_gen, jobs/{id}, jobs/{id}/cancel) so every branch
of the lifecycle can be exercised deterministically and fast.

What the tests cover:
  1. Request builder: base64 PNG images, structured multi-LoRA, batch_count,
     sigma schedules, in/failed/ref image handling.
  2. LoRA merge rule: repeated paths sum their multipliers, order preserved.
  3. ensure(): reuses the running server only when the loaded context matches
     the request; restarts on mismatch or when the server lost its model.
  4. Idle watch: never kills the process, calls models/unload once, retries
     when busy, leaves the model alone while a render is in flight.
  5. Cancellation: a user cancel calls jobs/{id}/cancel instead of killing
     the process.
  6. _http propagates JSON error codes from non-2xx responses.
"""

import base64
import contextlib
import io
import json
import os
import signal
import socket
import sys
import threading
import time
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.path.dirname(os.path.dirname(PLUGIN))
for path in (COMFY, PLUGIN):
    if path not in sys.path:
        sys.path.insert(0, path)

import sdcpp_nodes as m  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


# ---------------------------------------------------------------------------
# A fake sd-server good enough for the lifecycle tests.
# ---------------------------------------------------------------------------
class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.status = "running"
        self.images = []


class _FakeSDServerState:
    def __init__(self):
        # The engine reports `configured` once its command-line context holds
        # the weights, and `empty` when no model is configured. There is no
        # `ready` state and no models/load or models/unload endpoint.
        self.model_state = "empty"          # empty | configured | error
        self.recipe = None
        self.next_job_id = 0
        self.jobs = {}
        self.hang_job = None
        self.pending_args = None
        self.cancel_calls = []
        self.lock = threading.Lock()


class _FakeSDServer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state = None  # set by the test setup; shared with the handler

    def log_message(self, *_):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        parts = self.path.rstrip("/").split("/")
        if self.path == "/sdcpp/v1/models/status":
            return self._send(200, {"state": self.state.model_state,
                                    "origin": "command_line",
                                    "recipe": self.state.recipe,
                                    "error": None})
        if self.path == "/sdcpp/v1/capabilities":
            return self._send(200, {"generation_features": []})
        if len(parts) >= 5 and parts[3] == "jobs":
            job_id = parts[4]
            job = self.state.jobs.get(job_id)
            if job is None:
                return self._send(404, {"error": "no such job"})
            payload = {"id": job.id, "kind": "img_gen", "status": job.status,
                       "progress": {"total": 8, "completed": 8 if job.status == "completed" else 4}}
            if job.status == "completed":
                payload["result"] = {"images": job.images}
            elif job.status in ("failed", "cancelled"):
                payload["error"] = {"code": "generation_failed", "message": job.status}
            else:
                payload["result"] = None
            return self._send(200, payload)
        self._send(404, {"error": "unknown"})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = {}
        if length:
            body = json.loads(self.rfile.read(length))
        if self.path == "/sdcpp/v1/img_gen":
            if self.state.model_state == "empty":
                return self._send(503, {"error": "no model", "code": "model_not_loaded"})
            if self.state.hang_job:
                return self._send(202, {"id": self.state.hang_job})
            self.state.next_job_id += 1
            job = _FakeJob(f"job_{self.state.next_job_id}")
            self.state.jobs[job.id] = job
            job.images = [{"index": 0, "b64_json": _png_b64("rgb")}]
            job.status = "completed"
            return self._send(202, {"id": job.id})
        if "/cancel" in self.path:
            self.state.cancel_calls.append(self.path)
            job_id = self.path.split("/")[4]
            job = self.state.jobs.get(job_id)
            if job:
                job.status = "cancelled"
            return self._send(200, {"status": "cancelled"})
        self._send(404, {"error": "unknown"})



def _png_b64(kind="rgb"):
    from PIL import Image
    arr = np.zeros((4, 4, 3), dtype="uint8")
    arr[..., 0] = 200 if kind == "rgb" else 100
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Test scaffolding
# ---------------------------------------------------------------------------
class _FakeBase(unittest.TestCase):
    def setUp(self):
        self.server_state = _FakeSDServerState()
        _FakeSDServer.state = self.server_state
        # sd-server answers with a thread pool, and the plugin keeps one
        # keep-alive connection open: a single-threaded fake would serve that
        # connection forever and never accept the next one.
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), _FakeSDServer)
        port = self.http.server_address[1]
        os.environ["SDCPP_SERVER_PORT"] = str(port)
        os.environ["SDCPP_SERVER_IDLE_MINUTES"] = "0"
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.sd = m.SDServer()
        self._old_sdserver_path = m.sdserver_path
        m.sdserver_path = lambda: "/usr/bin/true"
        # Skip the real _start and put the server straight into the loaded state.
        self._old_start = m.SDServer._start
        state = self.server_state

        def patched_start(self, context_args, env):
            # Reuse the running server after the assertion we're testing.
            self.context_args = list(context_args)
            self._pending_args = list(context_args)
            self.last_used = time.time()
            state.model_state = "configured"
            # No real process is started in this test.
            if self.process is None:
                import subprocess
                self.process = subprocess.Popen(["sleep", "600"])

        m.SDServer._start = patched_start
        self._old_sleep = time.sleep

    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()
        m.sdserver_path = self._old_sdserver_path
        m.SDServer._start = self._old_start
        self.sd.stop()
        time.sleep = self._old_sleep

    # --- helpers -----------------------------------------------------------
    def _start_process(self):
        """Start a fake process that stays alive (so SDServer.alive() is True)."""
        import subprocess
        proc = subprocess.Popen(["sleep", "600"])
        return proc

    def _install_running_server(self, args=("--anything",)):
        # Put the SDServer into the "server already started" state without
        # going through _start().
        self.sd.process = self._start_process()
        self.sd.context_args = list(args)
        self.sd.last_used = time.time()
        self.server_state.model_state = "configured"
        self.server_state.recipe = None
        self.sd._pending_args = list(args)


class TestRequestBuilder(unittest.TestCase):
    def test_images_are_base64_png(self):
        tensor = torch.zeros((4, 4, 3))
        tensor[..., 1] = 1.0
        payload = m.server_request(
            "a", "n", 64, 64, 8, 1.0, 1, "euler", "discrete", -1.0,
            "", 1.0, True, None, [], None, tensor[None], [tensor, tensor],
        )
        for field in ("init_image", "ref_images"):
            value = payload[field][0] if isinstance(payload[field], list) else payload[field]
            raw = base64.b64decode(value)
            self.assertTrue(raw.startswith(b"\x89PNG"), f"{field} is not a PNG")
            self.assertGreater(len(raw), 50, f"{field} too small to be a PNG")

    def test_lora_multiplies_and_merges(self):
        merged = m.merge_lora_entries([("a", 1.0), ("b", 0.5), ("a", 0.25)])
        self.assertEqual(
            merged,
            [{"path": "a", "multiplier": 1.25}, {"path": "b", "multiplier": 0.5}],
        )

    def test_widget_lora_sends_its_full_filename(self):
        lora = m.SDCPPLora("/models/loras/caporales21/style.sdcpp.safetensors", 0.95)
        payload = m.server_request("p", "", 64, 64, 8, 1.0, 1, "euler", "discrete",
                                   -1.0, "", 1.0, True, lora, [], None, None, [])
        self.assertEqual(payload["lora"],
                         [{"path": "style.sdcpp.safetensors", "multiplier": 0.95}])

    def test_batch_count_passes_through(self):
        payload = m.server_request("a", "", 64, 64, 8, 1.0, 1, "euler", "discrete",
                                   -1.0, "", 1.0, True, None, [], None, None, [],
                                   batch_count=4)
        self.assertEqual(payload["batch_count"], 4)

    def test_no_batch_count_when_omitted(self):
        payload = m.server_request("a", "", 64, 64, 8, 1.0, 1, "euler", "discrete",
                                   -1.0, "", 1.0, True, None, [], None, None, [])
        self.assertNotIn("batch_count", payload)


class TestSDServerLifecycle(_FakeBase):
    def test_ensure_reuses_a_configured_server(self):
        """`configured` is this engine's loaded state, not a pending load."""
        self._install_running_server(args=("--flag",))
        before = self.sd.process
        self.sd.ensure(["--flag"], env={})
        self.assertIs(self.sd.process, before, "a configured server was restarted")
        self.assertEqual(self.server_state.model_state, "configured")

    def test_ensure_restarts_on_context_mismatch(self):
        self._install_running_server(args=("--old",))
        self.sd.ensure(["--new"], env={})
        # The patched _start replaces the context_args and reloads.
        self.assertEqual(self.sd.context_args, ["--new"])

    def test_ensure_restarts_when_the_server_lost_its_model(self):
        self._install_running_server(args=("--flag",))
        self.server_state.model_state = "empty"
        self.sd.ensure(["--flag"], env={})
        # _start ran and the patched version installs the configured state.
        self.assertEqual(self.server_state.model_state, "configured")
        self.assertEqual(self.sd.context_args, ["--flag"])

    def test_wait_ready_returns_on_a_configured_context(self):
        """Waiting for `ready` stalled every server render for the whole timeout.

        This engine creates its context from the command-line flags at boot and
        reports `configured`; it never produces `ready`.
        """
        self.server_state.model_state = "configured"
        self.sd._pending_args = ["--flag"]
        with unittest.mock.patch("time.sleep"):
            self.sd._wait_ready(timeout=30)
        self.assertEqual(self.sd.context_args, ["--flag"])

    def test_start_passes_the_idle_ttl_flag(self):
        """The engine frees idle weights itself; there is no unload endpoint."""
        seen = {}

        class _Proc:
            pid = 4242
            terminated = False

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self.terminated = True

        def fake_popen(cmd, **kwargs):
            seen["cmd"] = cmd
            return _Proc()

        m.SDServer._start = self._old_start  # the real one, to inspect its argv
        self.server_state.model_state = "configured"
        with unittest.mock.patch.object(m, "sdserver_path", return_value="/usr/bin/true"), \
             unittest.mock.patch.object(m.subprocess, "Popen", fake_popen), \
             unittest.mock.patch.object(self.sd, "_port_is_free", return_value=True), \
             unittest.mock.patch.object(self.sd, "_write_registry"), \
             unittest.mock.patch.dict(os.environ, {"SDCPP_SERVER_IDLE_MINUTES": "10"}):
            self.sd._start(["--flag"], {})
        self.assertIn("--weight-residency-ttl", seen["cmd"])
        self.assertEqual(seen["cmd"][seen["cmd"].index("--weight-residency-ttl") + 1], "600")

    def test_before_load_runs_only_when_the_server_starts(self):
        """The torch release is only worth paying when an engine must load."""
        self._install_running_server(args=("--flag",))
        calls = []
        self.sd.ensure(["--flag"], env={}, before_load=lambda: calls.append("start"))
        self.assertEqual(calls, [], "a warm server must not release ComfyUI's GPU caches")
        self.sd.ensure(["--other"], env={}, before_load=lambda: calls.append("start"))
        self.assertEqual(calls, ["start"])

    def test_http_reuses_one_keep_alive_connection(self):
        """The poll loop must not open a TCP connection per request."""
        self._install_running_server(args=("--flag",))
        self.sd._http("GET", "/sdcpp/v1/models/status")
        connection = self.sd._conn
        socket_ = connection.sock
        self.assertIsNotNone(socket_)
        self.sd._http("GET", "/sdcpp/v1/models/status")
        self.assertIs(self.sd._conn, connection)
        self.assertIs(self.sd._conn.sock, socket_)
        self.sd.stop()
        self.assertIsNone(self.sd._conn)

    def test_cancel_waits_until_the_worker_stops(self):
        """The spawn fallback may start only once the server stopped generating."""
        seen = []
        replies = [(200, {"status": "generating"}), (200, {"status": "generating"}),
                   (200, {"status": "cancelled"})]

        def fake_http(method, path, body=None, timeout=30):
            seen.append(path)
            if path.endswith("/cancel"):
                return 200, {"status": "cancelled"}
            return replies.pop(0)

        self.sd._http = fake_http
        with unittest.mock.patch("time.sleep"):
            self.sd._cancel_job("job_1", wait=True)
        self.assertTrue(seen[0].endswith("/cancel"))
        polls = [path for path in seen if path.endswith("/job_1")]
        self.assertEqual(len(polls), 3)

    def test_interrupt_does_not_wait_for_the_worker(self):
        """A user interrupt returns at once; the next job queues behind the stop."""
        seen = []

        def fake_http(method, path, body=None, timeout=30):
            seen.append(path)
            return 200, {"status": "generating"}

        self.sd._http = fake_http
        self.sd._cancel_job("job_1", wait=False)
        self.assertEqual(seen, ["/sdcpp/v1/jobs/job_1/cancel"])

    def test_render_posts_base64_body_and_decodes_image(self):
        self._install_running_server(args=("--flag",))
        self.server_state.model_state = "configured"
        tensor = torch.zeros((4, 4, 3))
        body = m.server_request("p", "", 64, 64, 8, 1.0, 1, "euler", "discrete",
                                -1.0, "", 1.0, True, None, [], None, None, [tensor])
        images = self.sd.render(body, steps=8)
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].size, (4, 4))

    def test_render_refuses_when_no_model_is_configured(self):
        self._install_running_server(args=("--flag",))
        self.server_state.model_state = "empty"
        body = m.server_request("p", "", 64, 64, 8, 1.0, 1, "euler", "discrete",
                                -1.0, "", 1.0, True, None, [], None, None, [])
        with self.assertRaises(RuntimeError) as cm:
            self.sd.render(body, steps=8)
        self.assertIn("503", str(cm.exception))

    def test_render_cancels_a_job_that_stops_moving(self):
        """A wedged job holds the single worker, so the queue waits behind it.

        The engine's job payload carries a stage and a step counter. A job that
        repeats the same progress is not generating any more: cancel it and
        fail the render instead of stalling every queued prompt.
        """
        self._install_running_server(args=("--flag",))
        self.server_state.hang_job = "never"
        self.server_state.jobs["never"] = _FakeJob("never")
        body = m.server_request("p", "", 64, 64, 8, 1.0, 1, "euler", "discrete",
                                -1.0, "", 1.0, True, None, [], None, None, [])
        with self.assertRaises(RuntimeError) as cm:
            self.sd.render(body, steps=8, stall_timeout=0.3)
        self.assertIn("no progress", str(cm.exception))
        self.assertTrue(any("/cancel" in c for c in self.server_state.cancel_calls))
        self.assertTrue(self.sd.alive(), "the server process must survive a cancelled job")

    def test_ensure_logs_why_it_restarts(self):
        """A silent restart hides a per-render weight load behind the sampler."""
        self._install_running_server(args=("--old",))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.sd.ensure(["--new"], env={})
        self.assertIn("model context changed", out.getvalue())

    def test_stall_watchdog_is_configurable_and_can_be_disabled(self):
        self.assertEqual(m.server_stall_seconds(), 15 * 60)
        with unittest.mock.patch.dict(os.environ, {"SDCPP_SERVER_STALL_MINUTES": "3"}):
            self.assertEqual(m.server_stall_seconds(), 180)
        with unittest.mock.patch.dict(os.environ, {"SDCPP_SERVER_STALL_MINUTES": "0"}):
            self.assertEqual(m.server_stall_seconds(), float("inf"))

    def test_cancel_is_forwarded_not_killed(self):
        self._install_running_server(args=("--flag",))
        # A job that never completes: img_gen returns it forever.
        self.server_state.hang_job = "never"
        self.server_state.jobs["never"] = _FakeJob("never")
        self.server_state.model_state = "configured"
        body = m.server_request("p", "", 64, 64, 8, 1.0, 1, "euler", "discrete",
                                -1.0, "", 1.0, True, None, [], None, None, [])
        with self.assertRaises(RuntimeError) as cm:
            self.sd.render(body, steps=8, timeout=0.5)
        self.assertIn("time", str(cm.exception).lower())
        self.assertTrue(any("/cancel" in c for c in self.server_state.cancel_calls))
        # The server process survives a user cancel; only the job was cancelled.
        self.assertTrue(self.sd.alive())

    def test_interrupt_cancels_the_job(self):
        """ComfyUI's interrupt is a BaseException, and the job must still be cancelled.

        A job left generating blocks the worker, so the next queued prompt
        waits for the abandoned render: that is the "server mode is slow"
        report. The interrupt has to reach the job, not just the node.
        """
        self._install_running_server(args=("--flag",))
        self.server_state.hang_job = "never"
        self.server_state.jobs["never"] = _FakeJob("never")
        self.server_state.model_state = "configured"
        body = m.server_request("p", "", 64, 64, 8, 1.0, 1, "euler", "discrete",
                                -1.0, "", 1.0, True, None, [], None, None, [])
        import comfy.model_management
        comfy.model_management.interrupt_processing = True
        try:
            with self.assertRaises(BaseException):
                self.sd.render(body, steps=8, timeout=5)
        finally:
            comfy.model_management.interrupt_processing = False
        self.assertTrue(any("/cancel" in c for c in self.server_state.cancel_calls))
        self.assertTrue(self.sd.alive())


def _free_port():
    """A port nothing listens on."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class TestServerGuards(_FakeBase):
    """The guards that keep a stale or foreign server from hanging a render.

    A second sd-server on the same port answers with its own model and its
    own job list, so a job submitted to one server and polled on another
    never finishes. The plugin has to notice that instead of waiting.
    """

    def test_status_is_none_while_the_server_is_not_listening(self):
        # A server that is still starting refuses the connection. That has to
        # look like "the server is not there yet", not like a crash.
        os.environ["SDCPP_SERVER_PORT"] = str(_free_port())
        self.assertIsNone(self.sd._status())

    def test_render_fails_when_the_job_is_unknown(self):
        self._install_running_server(args=("--flag",))
        # img_gen hands out an id the server does not know: another server
        # answered the poll. Waiting for that job would never end.
        self.server_state.hang_job = "ghost"
        self.server_state.model_state = "configured"
        body = m.server_request("p", "", 64, 64, 8, 1.0, 1, "euler", "discrete",
                                -1.0, "", 1.0, True, None, [], None, None, [])
        with self.assertRaises(RuntimeError) as cm:
            self.sd.render(body, steps=8, timeout=5)
        self.assertIn("ghost", str(cm.exception))

    def test_port_is_free_is_false_while_something_listens(self):
        host, port = m.server_endpoint()
        self.assertFalse(self.sd._port_is_free(host, port))

    def test_port_is_free_is_true_for_an_unused_port(self):
        self.assertTrue(self.sd._port_is_free("127.0.0.1", _free_port()))

    def test_start_refuses_to_share_a_taken_port(self):
        m.SDServer._start = self._old_start  # the real one
        holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        self.addCleanup(holder.close)
        os.environ["SDCPP_SERVER_PORT"] = str(holder.getsockname()[1])
        with self.assertRaises(RuntimeError):
            self.sd._start(["--flag"], {})
        self.assertIsNone(self.sd.process)  # nothing was spawned

    def test_exit_stops_the_server(self):
        self._install_running_server(args=("--flag",))
        previous = m._server
        m._server = self.sd
        try:
            m._stop_server_on_exit()
        finally:
            m._server = previous
        self.assertIsNone(self.sd.process)
        self.assertFalse(self.sd.alive())

    def test_sigterm_handler_is_installed(self):
        # Without a handler, SIGTERM kills the interpreter without running
        # the atexit hook and the sd-server keeps the GPU and the port.
        self.assertNotEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)


class TestPortabilityAndStandalone(unittest.TestCase):
    def _run_standalone(self, binary_path):
        model = type("Model", (), {"full_checkpoint": False, "path": "/models/flux.gguf"})()
        with unittest.mock.patch.dict(os.environ, {"SDCPP_MODE": "standalone"}, clear=False):
            with unittest.mock.patch.object(m, "sdcli_path", return_value=binary_path):
                image = m.SDCPPSampler().generate(
                    diffusion_model=model, prompt="a red square", negative_prompt="",
                    width=4, height=4, steps=2, cfg_scale=1.0, seed=1,
                    sampling_method="euler", scheduler="discrete", flow_shift=-1.0,
                    vae_tiling=True, max_vram=8.0, offload_to_cpu=True,
                    flash_attention=True, text_encoder_cpu=True, model_args="k=v",
                )
        self.assertEqual(tuple(image[0].shape), (1, 4, 4, 3))
        return json.loads(self.capture_path.read_text())

    def _fake_cli(self, directory, name="sd-cli"):
        # A real executable, not a mocked Popen, exercises process/output handling.
        script = directory / name
        self.capture_path = directory / "arguments.json"
        encoded = _png_b64()
        script.write_text(
            f"#!{sys.executable}\n"
            "import json, sys, base64\n"
            "from pathlib import Path\n"
            f"Path({str(self.capture_path)!r}).write_text(json.dumps(sys.argv[1:]))\n"
            "Path(sys.argv[sys.argv.index('-o') + 1]).write_bytes("
            f"base64.b64decode({encoded!r}))\n"
        )
        script.chmod(0o700)
        return str(script)

    def test_standalone_does_not_repeat_context_arguments(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            arguments = self._run_standalone(self._fake_cli(Path(directory)))
        for option in ("--max-vram", "--offload-to-cpu", "--flash-attn",
                       "--params-backend", "--model-args"):
            self.assertEqual(arguments.count(option), 1, f"{option} was passed twice")

    def test_sd_cli_on_path_does_not_need_a_literal_file(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._fake_cli(root)
            with unittest.mock.patch.dict(os.environ, {"PATH": directory}, clear=False):
                os.environ.pop("SDCPP_BIN", None)
                self.assertEqual(m.sdcli_path(), "sd-cli")
                self._run_standalone("sd-cli")

    def test_sd_server_uses_path_when_configured_cli_has_no_sibling(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cli_dir = root / "cli"
            server_dir = root / "server"
            cli_dir.mkdir()
            server_dir.mkdir()
            (cli_dir / "sd-cli").touch()
            self._fake_cli(server_dir, "sd-server")
            with unittest.mock.patch.dict(os.environ, {
                "PATH": str(server_dir), "SDCPP_BIN": str(cli_dir / "sd-cli"),
            }, clear=False):
                os.environ.pop("SDCPP_SERVER_BIN", None)
                self.assertTrue(m.executable_available(m.sdserver_path()))

    def test_nested_prompt_lora_preserves_its_relative_filename(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            os.mkdir(os.path.join(directory, "styles"))
            relative = os.path.join("styles", "style.sdcpp.safetensors")
            with open(os.path.join(directory, relative), "wb"):
                pass
            resolved = m.resolve_lora_filename("style.sdcpp", [directory])
            self.assertEqual(resolved, relative)

    def test_toshllm_enhancements_opt_in_sets_all_engine_knobs(self):
        clean = {key: value for key, value in os.environ.items()
                 if key not in ("TOSH_FA_AMD", "TOSH_MM_WIDE_DISABLE", "GGML_METAL_NCB")}
        clean["SDCPP_TOSHLLM_ENHANCEMENTS"] = "1"
        with unittest.mock.patch.dict(os.environ, clean, clear=True):
            env = m.sdcli_env()
        self.assertEqual(env["TOSH_FA_AMD"], "1")
        self.assertEqual(env["TOSH_MM_WIDE_DISABLE"], "1")
        self.assertEqual(env["GGML_METAL_NCB"], "3")

    def test_no_vendor_environment_is_injected_from_a_binary_path(self):
        clean = {key: value for key, value in os.environ.items()
                 if key not in ("TOSH_FA_AMD", "TOSH_MM_WIDE_DISABLE", "GGML_METAL_NCB")}
        with unittest.mock.patch.dict(os.environ, clean, clear=True):
            env = m.sdcli_env()
        self.assertNotIn("TOSH_FA_AMD", env)
        self.assertNotIn("TOSH_MM_WIDE_DISABLE", env)
        self.assertNotIn("GGML_METAL_NCB", env)


class TestServerRecovery(_FakeBase):
    def test_orphaned_plugin_server_is_adopted_not_restarted(self):
        import subprocess
        import tempfile
        self.server_state.model_state = "configured"
        # Use a genuine owned child so the liveness check is meaningful.
        child = subprocess.Popen(["sleep", "600"])
        self.addCleanup(lambda: m._sdcli_stop(child, grace=0.1))
        previous_parent = 2 ** 31 - 1
        host, port = m.server_endpoint()
        record = {
            "pid": child.pid, "parent_pid": previous_parent,
            "binary": sys.executable, "host": host, "port": port,
            "context_args": ["--flag"], "version": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "server.json")
            with open(path, "w") as handle:
                json.dump(record, handle)
            with unittest.mock.patch.object(m, "server_registry_path", return_value=path):
                recovered = m.SDServer()
                self.assertTrue(recovered.recover())
                recovered.ensure(["--flag"], env={})
                self.assertEqual(recovered.pid, child.pid)
                self.assertEqual(recovered.context_args, ["--flag"])
                self.assertTrue(recovered.alive())
                recovered.detach()


    def test_failed_start_stops_process_and_removes_registry(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            registry = os.path.join(directory, "server.json")

            def failed_start(instance, context_args, env):
                instance.process = subprocess.Popen(["sleep", "600"])
                instance.pid = instance.process.pid
                instance.context_args = list(context_args)
                instance._write_registry()
                raise RuntimeError("model load failed")

            with unittest.mock.patch.object(m, "server_registry_path", return_value=registry):
                with unittest.mock.patch.object(m.SDServer, "_start", failed_start):
                    with self.assertRaises(RuntimeError):
                        self.sd.ensure(["--flag"], env={})
                    self.assertIsNone(self.sd.process)
                    self.assertFalse(os.path.exists(registry))


    def test_process_spawn_failure_closes_the_log(self):
        with unittest.mock.patch.object(m, "sdserver_path", return_value=sys.executable):
            with unittest.mock.patch.object(m.SDServer, "_port_is_free", return_value=True):
                with unittest.mock.patch.object(m.subprocess, "Popen", side_effect=OSError("spawn failed")):
                    with self.assertRaises(OSError):
                        self.sd.ensure(["--flag"], env={})
        self.assertIsNone(self.sd.log_handle)


class TestEngineKnobs(unittest.TestCase):
    def setUp(self):
        self.saved = dict(os.environ)
        for name in ("SDCPP_FULL_VRAM", "SDCPP_MAX_VRAM"):
            os.environ.pop(name, None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.saved)

    def _context_args(self, **kwargs):
        class Fake:
            full_checkpoint = False
            path = "/models/flux.gguf"
            display = "flux1"
        return m.model_context_args(Fake(), None, None, [], None, None, **kwargs)

    def test_context_args_includes_placement_and_perf(self):
        args = self._context_args(
            max_vram=8.0, offload_to_cpu=True,
            flash_attention=True, text_encoder_cpu=True,
            model_args="k=v")
        self.assertIn("--max-vram", args)
        self.assertIn("8.0", args)
        self.assertIn("--offload-to-cpu", args)
        self.assertIn("--flash-attn", args)
        self.assertIn("off,diffusion=on", args)
        self.assertIn("--params-backend", args)
        self.assertIn("te=cpu", args)
        self.assertIn("--model-args", args)
        self.assertIn("k=v", args)
        self.assertNotIn("--eager-load", args)

    def test_full_vram_forces_gpu_placement(self):
        args = self._context_args(
            max_vram=0.0, offload_to_cpu=True, text_encoder_cpu=True,
            flash_attention=True, full_vram=True)
        self.assertIn("--max-vram", args)
        self.assertEqual(args[args.index("--max-vram") + 1], str(m.FULL_VRAM_CAP_GIB))
        self.assertIn("--eager-load", args)
        self.assertNotIn("--offload-to-cpu", args)
        self.assertNotIn("--params-backend", args)

    def test_full_vram_env_switch_overrides_node_flags(self):
        os.environ["SDCPP_FULL_VRAM"] = "1"
        args = self._context_args(
            max_vram=0.0, offload_to_cpu=True, text_encoder_cpu=True)
        self.assertEqual(args[args.index("--max-vram") + 1], str(m.FULL_VRAM_CAP_GIB))
        self.assertIn("--eager-load", args)
        self.assertNotIn("--offload-to-cpu", args)
        self.assertNotIn("--params-backend", args)

    def test_full_vram_respects_explicit_max_vram(self):
        args = self._context_args(max_vram=14.0, full_vram=True)
        self.assertEqual(args[args.index("--max-vram") + 1], "14.0")
        self.assertIn("--eager-load", args)

    def test_max_vram_env_is_used_when_node_leaves_auto(self):
        os.environ["SDCPP_MAX_VRAM"] = "12"
        args = self._context_args(max_vram=0.0)
        self.assertEqual(args[args.index("--max-vram") + 1], "12.0")
        os.environ["SDCPP_MAX_VRAM"] = "12"
        args = self._context_args(max_vram=8.0, full_vram=True)
        self.assertEqual(args[args.index("--max-vram") + 1], "8.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
