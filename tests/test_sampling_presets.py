#!/usr/bin/env python3
"""Check the distilled sigma presets and the step cache.

A preset is a contract with the engine and the app: the numbers decide how
many steps a render takes, so a typo silently changes both the look and the
speed. The step count follows from the list length, and the cache has to stay
off for a distilled model, where skipping a step costs more than it saves.

Run it from the ComfyUI directory:

    ./venv/bin/python custom_nodes/ComfyUI-SDCPP/tests/test_sampling_presets.py
"""

import os
import sys
import unittest

PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.path.dirname(os.path.dirname(PLUGIN))
for path in (COMFY, PLUGIN):
    if path not in sys.path:
        sys.path.insert(0, path)

import sdcpp_nodes as m  # noqa: E402

# The app's `qwenImage21TurboSigmas` (Sources/Images/ImageGen.swift), the
# distilled 8-step schedule of Qwen-Image 2.1 Turbo.
QWEN_TURBO = "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"


class SigmaScheduleTest(unittest.TestCase):
    def test_turbo_preset_matches_the_app(self):
        schedule, steps = m.sigma_schedule("", "qwen-image-2.1-turbo")
        self.assertEqual(schedule, QWEN_TURBO)
        self.assertEqual(steps, 8)

    def test_engine_presets_are_numbers(self):
        for name, values in m.SIGMA_PRESETS.items():
            if name == "none":
                continue
            parsed = m.parse_sigma_list(values)
            self.assertIsNotNone(parsed, name)
            self.assertEqual(parsed[0], 1.0, name)
            self.assertEqual(parsed[-1], 0.0, name)

    def test_preset_wins_over_the_text_field(self):
        schedule, steps = m.sigma_schedule("1.0,0.5,0.0", "qwen-image-2.1-turbo")
        self.assertEqual(schedule, QWEN_TURBO)
        self.assertEqual(steps, 8)

    def test_free_text_is_the_escape_hatch(self):
        schedule, steps = m.sigma_schedule(" 1.0, 0.7, 0.3 , 0.0 ", "none")
        self.assertEqual(schedule, "1.0, 0.7, 0.3 , 0.0")
        self.assertEqual(steps, 3)

    def test_engine_name_leaves_the_steps_alone(self):
        # The engine resolves the name; its step count is the workflow's.
        self.assertEqual(m.sigma_schedule("minimax-h3-image", "none"), ("minimax-h3-image", 0))

    def test_nothing_selected(self):
        self.assertEqual(m.sigma_schedule("", "none"), ("", 0))
        self.assertEqual(m.sigma_schedule("   ", ""), ("", 0))


class CacheModeTest(unittest.TestCase):
    def test_off_is_no_argument(self):
        for value in ("", "off", "OFF", "disabled", None):
            self.assertEqual(m.cache_mode_arg(value, ""), "")

    def test_enabled_modes_pass_through(self):
        for value in ("cache-dit", "spectrum", "easycache", " Cache-Dit "):
            self.assertEqual(m.cache_mode_arg(value, ""), value.strip().lower())

    def test_distilled_schedule_disables_the_cache(self):
        for value in ("cache-dit", "spectrum", "easycache"):
            self.assertEqual(m.cache_mode_arg(value, QWEN_TURBO), "")


class ServerBodyTest(unittest.TestCase):
    def kwargs(self, **overrides):
        values = dict(prompt="p", negative_prompt="", width=64, height=64, steps=8,
                      cfg_scale=1.0, seed=1, sampling_method="euler", scheduler="discrete",
                      flow_shift=-1.0, sigmas="", strength=1.0, vae_tiling=False, lora=None,
                      prompt_loras=[], workdir=None, reference_image_4=None,
                      reference_images=[])
        values.update(overrides)
        return values

    def test_cache_mode_is_top_level(self):
        body = m.server_request(**self.kwargs(cache_mode="cache-dit"))
        self.assertEqual(body["cache_mode"], "cache-dit")
        self.assertNotIn("cache_mode", body["sample_params"])

    def test_no_cache_mode_by_default(self):
        self.assertNotIn("cache_mode", m.server_request(**self.kwargs()))

    def test_preset_schedule_is_numbers_on_the_wire(self):
        schedule, steps = m.sigma_schedule("", "qwen-image-2.1-turbo")
        body = m.server_request(**self.kwargs(steps=steps, sigmas=schedule))
        self.assertEqual(len(body["sample_params"]["custom_sigmas"]), 9)
        self.assertEqual(body["sample_params"]["sample_steps"], 8)


class SchemaTest(unittest.TestCase):
    def test_defaults(self):
        schema = m.SDCPPSampler.INPUT_TYPES()["optional"]
        self.assertEqual(schema["sigma_preset"][1]["default"], "none")
        self.assertEqual(schema["cache_mode"][1]["default"], "off")
        self.assertEqual(list(schema["sigma_preset"][0]), list(m.SIGMA_PRESETS))
        self.assertEqual(list(schema["cache_mode"][0]), m.CACHE_MODES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
