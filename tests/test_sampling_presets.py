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
import re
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
        schedule, steps = m.sigma_schedule("qwen-image-2.1-turbo-8step")
        self.assertEqual(schedule, QWEN_TURBO)
        self.assertEqual(steps, 8)

    def test_turbo_preset_names_carry_the_step_count(self):
        names = [name for name in m.SIGMA_PRESETS if "turbo" in name]
        self.assertTrue(names)
        for name in names:
            self.assertRegex(name, r"-\d+step$")

    def test_engine_presets_are_numbers(self):
        for name, values in m.SIGMA_PRESETS.items():
            if name == "none":
                continue
            if isinstance(values, tuple):
                schedule, steps = m.sigma_schedule(name, 1024, 1024)
                declared = int(re.search(r"-(\d+)step$", name).group(1))
                self.assertEqual(steps, declared, name)
                self.assertEqual(len(values), declared, name)
                parsed = m.parse_sigma_list(schedule)
            else:
                parsed = m.parse_sigma_list(values)
            self.assertIsNotNone(parsed, name)
            self.assertEqual(parsed[0], 1.0, name)
            self.assertEqual(parsed[-1], 0.0, name)

    def test_viggle_6step_preset_matches_upstream_node(self):
        # Upstream's ViggleTurboSigmas for 1024x1024 (tokens = 64 * 64).
        schedule, steps = m.sigma_schedule(
            "qwen-image-2.1-viggle-turbo-6step", 1024, 1024)
        self.assertEqual(
            schedule,
            "1.000000,0.967754,0.933358,0.857192,0.666756,0.400096,0.000000")
        self.assertEqual(steps, 6)

    def test_viggle_5step_and_7step_presets(self):
        five, steps5 = m.sigma_schedule(
            "qwen-image-2.1-viggle-turbo-5step", 1024, 1024)
        self.assertEqual(
            five,
            "1.000000,0.933358,0.857192,0.666756,0.400096,0.000000")
        self.assertEqual(steps5, 5)
        seven, steps7 = m.sigma_schedule(
            "qwen-image-2.1-viggle-turbo-7step", 1024, 1024)
        self.assertEqual(
            seven,
            "1.000000,0.978714,0.956557,0.933358,0.857192,0.666756,"
            "0.400096,0.000000")
        self.assertEqual(steps7, 7)

    def test_viggle_preset_shifts_with_resolution(self):
        schedule, steps = m.sigma_schedule(
            "qwen-image-2.1-viggle-turbo-6step", 512, 512)
        self.assertEqual(
            schedule,
            "1.000000,0.962557,0.923057,0.837170,0.631512,0.363570,0.000000")
        self.assertEqual(steps, 6)

    def test_viggle_preset_needs_the_render_size(self):
        with self.assertRaises(ValueError):
            m.sigma_schedule("qwen-image-2.1-viggle-turbo-6step")

    def test_nothing_selected(self):
        self.assertEqual(m.sigma_schedule("none"), ("", 0))
        self.assertEqual(m.sigma_schedule(""), ("", 0))
        self.assertEqual(m.sigma_schedule("   "), ("", 0))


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
        schedule, steps = m.sigma_schedule("qwen-image-2.1-turbo-8step")
        body = m.server_request(**self.kwargs(steps=steps, sigmas=schedule))
        self.assertEqual(len(body["sample_params"]["custom_sigmas"]), 9)
        self.assertEqual(body["sample_params"]["sample_steps"], 8)

    def test_viggle_schedule_is_numbers_on_the_wire(self):
        schedule, steps = m.sigma_schedule(
            "qwen-image-2.1-viggle-turbo-6step", 1024, 1024)
        body = m.server_request(**self.kwargs(steps=steps, sigmas=schedule))
        self.assertEqual(len(body["sample_params"]["custom_sigmas"]), 7)
        self.assertEqual(body["sample_params"]["sample_steps"], 6)
        self.assertAlmostEqual(
            body["sample_params"]["custom_sigmas"][1], 0.967754, places=5)


class SchemaTest(unittest.TestCase):
    def test_defaults(self):
        schema = m.SDCPPSampler.INPUT_TYPES()["optional"]
        self.assertEqual(schema["sigma_preset"][1]["default"], "none")
        self.assertEqual(schema["cache_mode"][1]["default"], "off")
        self.assertEqual(list(schema["sigma_preset"][0]), list(m.SIGMA_PRESETS))
        self.assertIn("qwen-image-2.1-turbo-8step", schema["sigma_preset"][0])
        for steps in (5, 6, 7):
            self.assertIn(
                f"qwen-image-2.1-viggle-turbo-{steps}step",
                schema["sigma_preset"][0])
        self.assertNotIn("qwen-image-2.1-turbo", schema["sigma_preset"][0])
        self.assertNotIn("qwen-image-2.1-viggle-turbo", schema["sigma_preset"][0])
        self.assertNotIn("sigmas", schema)
        self.assertEqual(list(schema["cache_mode"][0]), m.CACHE_MODES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
