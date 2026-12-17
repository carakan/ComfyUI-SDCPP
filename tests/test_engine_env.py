#!/usr/bin/env python3
"""Check the engine environment the plugin hands to sd-cli and sd-server.

The preset exists to make the standalone path run with the same tuning as the
ToshLLM app, so the values are pinned here: a change in the formula or in the
list of variables is a performance regression that no other test would catch.

Run it from the ComfyUI directory:

    ./venv/bin/python custom_nodes/ComfyUI-SDCPP/tests/test_engine_env.py
"""

import os
import sys
import unittest
import unittest.mock

PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.path.dirname(os.path.dirname(PLUGIN))
for path in (COMFY, PLUGIN):
    if path not in sys.path:
        sys.path.insert(0, path)

import sdcpp_nodes  # noqa: E402

TUNING_VARS = (
    "TOSH_FA_AMD", "TOSH_MM_WIDE_DISABLE", "GGML_METAL_NCB", "TOSH_MM_ACC_HALF",
    "GGML_METAL_DEVICE_INDEX", "GGML_METAL_DEVICES", "GGML_METAL_DEVICE_LIST",
    "GGML_METAL_SHARED_BUFFERS_DISABLE",
)


class EngineEnvTest(unittest.TestCase):
    def setUp(self):
        # A clean environment: ComfyUI's own would decide the result otherwise.
        self.saved = dict(os.environ)
        for name in list(os.environ):
            if name.startswith(("SDCPP_", "TOSH_", "GGML_")):
                del os.environ[name]

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.saved)

    def tuning(self, **kwargs):
        env = sdcpp_nodes.sdcli_env(**kwargs)
        return {name: env[name] for name in TUNING_VARS if name in env}

    def test_switch_values(self):
        for value in ("1", "true", "yes", "on", "ON"):
            os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = value
            self.assertTrue(sdcpp_nodes.toshllm_enhancements(), value)
        for value in ("0", "false", "no", "off"):
            os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = value
            self.assertFalse(sdcpp_nodes.toshllm_enhancements(), value)

    def test_auto_follows_the_engine_path(self):
        os.environ.pop("SDCPP_TOSHLLM_ENHANCEMENTS", None)
        os.environ["SDCPP_BIN"] = "/Users/someone/development/toshllm/vendor/stable-diffusion.cpp/build-static/bin/sd-cli"
        self.assertTrue(sdcpp_nodes.toshllm_enhancements())
        os.environ["SDCPP_BIN"] = "/opt/homebrew/bin/sd-cli"
        self.assertFalse(sdcpp_nodes.toshllm_enhancements())

    def test_off_injects_nothing(self):
        os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = "0"
        self.assertEqual(self.tuning(width=832, height=1248), {})

    def test_metal_tuning_matches_the_app(self):
        os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = "1"
        env = self.tuning(width=832, height=1248)
        self.assertEqual(env["TOSH_FA_AMD"], "1")
        self.assertEqual(env["TOSH_MM_WIDE_DISABLE"], "1")
        # ceil(832*1248 / 450000) = 3, the app's ImageGenLimits.nCB
        self.assertEqual(env["GGML_METAL_NCB"], "3")

    def test_command_buffer_count_follows_the_pixel_count(self):
        os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = "1"
        cases = {(512, 512): "1", (640, 640): "1", (832, 1248): "3",
                 (1024, 1024): "3", (2048, 2048): "8"}
        for (width, height), expected in cases.items():
            self.assertEqual(sdcpp_nodes.metal_ncb(width, height), int(expected),
                             f"{width}x{height}")
            self.assertEqual(self.tuning(width=width, height=height)["GGML_METAL_NCB"],
                             expected, f"{width}x{height}")

    def test_server_keeps_one_split(self):
        os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = "1"
        self.assertEqual(self.tuning()["GGML_METAL_NCB"], "3")
        os.environ["SDCPP_METAL_NCB"] = "5"
        self.assertEqual(self.tuning()["GGML_METAL_NCB"], "5")

    def test_explicit_values_win(self):
        os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = "1"
        os.environ["GGML_METAL_NCB"] = "2"
        os.environ["TOSH_FA_AMD"] = "0"
        env = self.tuning(width=1024, height=1024)
        self.assertEqual(env["GGML_METAL_NCB"], "2")
        self.assertEqual(env["TOSH_FA_AMD"], "0")

    def test_optional_variables(self):
        os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = "1"
        self.assertNotIn("TOSH_MM_ACC_HALF", self.tuning(width=512, height=512))
        os.environ["SDCPP_HALF_PARTIALS"] = "1"
        self.assertEqual(self.tuning(width=512, height=512)["TOSH_MM_ACC_HALF"], "1")

        os.environ["SDCPP_GPU_INDEX"] = "0"
        self.assertEqual(self.tuning(width=512, height=512)["GGML_METAL_DEVICE_INDEX"], "0")

        os.environ["SDCPP_AUX_GPU_INDEX"] = "1"
        env = self.tuning(width=512, height=512)
        self.assertNotIn("GGML_METAL_DEVICE_INDEX", env)
        self.assertEqual(env["GGML_METAL_DEVICES"], "2")
        self.assertEqual(env["GGML_METAL_DEVICE_LIST"], "0,1")

        os.environ["SDCPP_FORCE_PRIVATE_BUFFERS"] = "1"
        self.assertEqual(self.tuning(width=512, height=512)["GGML_METAL_SHARED_BUFFERS_DISABLE"], "1")

    def test_sampler_defaults_follow_the_switch(self):
        from sdcpp_nodes import SDCPPSampler

        os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = "1"
        on = SDCPPSampler.INPUT_TYPES()["optional"]["flash_attention"][1]["default"]
        os.environ["SDCPP_TOSHLLM_ENHANCEMENTS"] = "0"
        off = SDCPPSampler.INPUT_TYPES()["optional"]["flash_attention"][1]["default"]
        self.assertTrue(on)
        self.assertFalse(off)

    def test_full_vram_flag_values(self):
        for value in ("1", "true", "YES", "on"):
            os.environ["SDCPP_FULL_VRAM"] = value
            self.assertTrue(sdcpp_nodes.full_vram_enabled(), value)
        for value in ("0", "false", "no", "off"):
            os.environ["SDCPP_FULL_VRAM"] = value
            self.assertFalse(sdcpp_nodes.full_vram_enabled(), value)

    def test_full_vram_defaults_in_the_node_schema(self):
        from sdcpp_nodes import SDCPPSampler

        os.environ["SDCPP_FULL_VRAM"] = "1"
        schema = SDCPPSampler.INPUT_TYPES()["optional"]
        self.assertTrue(schema["full_vram"][1]["default"])
        self.assertFalse(schema["text_encoder_cpu"][1]["default"])
        os.environ["SDCPP_FULL_VRAM"] = "0"
        schema = SDCPPSampler.INPUT_TYPES()["optional"]
        self.assertFalse(schema["full_vram"][1]["default"])
        self.assertTrue(schema["text_encoder_cpu"][1]["default"])

    def test_max_vram_resolution(self):
        self.assertEqual(sdcpp_nodes.effective_max_vram(0, False), 0.0)
        self.assertEqual(sdcpp_nodes.effective_max_vram(14, False), 14.0)
        self.assertEqual(sdcpp_nodes.effective_max_vram(0, True), sdcpp_nodes.FULL_VRAM_CAP_GIB)
        self.assertEqual(sdcpp_nodes.effective_max_vram(8, True), 8.0)
        os.environ["SDCPP_MAX_VRAM"] = "12"
        self.assertEqual(sdcpp_nodes.effective_max_vram(0, False), 12.0)
        self.assertEqual(sdcpp_nodes.effective_max_vram(0, True), 12.0)
        self.assertEqual(sdcpp_nodes.effective_max_vram(8, True), 8.0)
        os.environ["SDCPP_MAX_VRAM"] = "not-a-number"
        self.assertEqual(sdcpp_nodes.effective_max_vram(0, False), 0.0)
        self.assertEqual(sdcpp_nodes.effective_max_vram(0, True), sdcpp_nodes.FULL_VRAM_CAP_GIB)


if __name__ == "__main__":
    unittest.main(verbosity=2)
