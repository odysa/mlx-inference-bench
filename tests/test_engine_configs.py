"""Config-level guards for engine command templates.

Runs without launching a server or downloading a model:

    python -m unittest discover -s tests

Every check reads the shipped YAML and pushes it through the same
`_parse_engines` / `render_cmd` / `_served_model_name` path the runner uses,
so a typo in a `cmd:` template or a stale placeholder fails here instead of
2 GB into a benchmark run.
"""

from __future__ import annotations

import importlib.util
import os
import re
import unittest

import yaml

from bench.engines import EngineSpec, render_cmd
from bench.runner import _model_substitutions, _served_model_name

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = ("config.yaml", "config-smoke.yaml")

# `import bench` resolves to the bench/ package, so load the CLI module by path.
_spec = importlib.util.spec_from_file_location(
    "bench_cli", os.path.join(REPO_ROOT, "bench.py")
)
bench_cli = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(bench_cli)

PLACEHOLDER = re.compile(r"\{[a-z_]+\}")


def load(name: str) -> dict:
    with open(os.path.join(REPO_ROOT, name), "r") as f:
        return yaml.safe_load(f)


def specs_of(cfg: dict) -> dict:
    return {s.name: s for s in bench_cli._parse_engines(cfg["engines"])}


def active_model(cfg: dict) -> dict:
    return cfg["models"][cfg["active_model"]]


class EngineTemplates(unittest.TestCase):
    """Applies to every engine, so a new one cannot regress the shared path."""

    def test_all_templates_fully_substitute(self):
        for name in CONFIGS:
            cfg = load(name)
            subs = _model_substitutions(active_model(cfg), int(cfg["port"]))
            for spec in specs_of(cfg).values():
                cmd = render_cmd(spec.cmd, subs)
                with self.subTest(config=name, engine=spec.name):
                    self.assertFalse(
                        [p for p in cmd if PLACEHOLDER.search(p)],
                        f"unsubstituted placeholder in {spec.name}: {cmd}",
                    )
                    self.assertTrue(all(cmd), "empty argv element")

    def test_engine_names_unique(self):
        for name in CONFIGS:
            raw = [e["name"] for e in load(name)["engines"]]
            with self.subTest(config=name):
                self.assertEqual(len(raw), len(set(raw)))

    def test_served_name_overrides_reference_real_engines(self):
        for name in CONFIGS:
            cfg = load(name)
            known = set(specs_of(cfg))
            for engine in (active_model(cfg).get("served_name_overrides") or {}):
                with self.subTest(config=name, engine=engine):
                    self.assertIn(engine, known)


class RapidMLXEngine(unittest.TestCase):
    """Pins the documented `rapid-mlx serve <model> --port <port>` invocation."""

    def test_present_in_both_configs(self):
        for name in CONFIGS:
            with self.subTest(config=name):
                self.assertIn("rapidmlx", specs_of(load(name)))

    def test_command_shape(self):
        for name in CONFIGS:
            cfg = load(name)
            model = active_model(cfg)
            spec = specs_of(cfg)["rapidmlx"]
            cmd = render_cmd(spec.cmd, _model_substitutions(model, int(cfg["port"])))
            with self.subTest(config=name):
                self.assertTrue(
                    os.path.basename(cmd[0]) == "rapid-mlx",
                    f"expected the rapid-mlx binary, got {cmd[0]!r}",
                )
                self.assertEqual(cmd[1], "serve")
                self.assertEqual(cmd[2], model["rapidmlx_alias"])
                self.assertEqual(cmd[3:], ["--port", str(cfg["port"])])

    def test_readiness_endpoint(self):
        for name in CONFIGS:
            with self.subTest(config=name):
                self.assertEqual(
                    specs_of(load(name))["rapidmlx"].ready_endpoint, "/v1/models"
                )

    def test_served_name_matches_alias_on_the_command_line(self):
        """The request body `model` must be what the server was told to serve."""
        for name in CONFIGS:
            cfg = load(name)
            model = active_model(cfg)
            spec = specs_of(cfg)["rapidmlx"]
            with self.subTest(config=name):
                self.assertEqual(
                    _served_model_name(spec, model), model["rapidmlx_alias"]
                )

    def test_uses_the_shared_openai_path(self):
        """No bespoke type: rapidmlx rides the same code path as other MLX engines."""
        for name in CONFIGS:
            spec = specs_of(load(name))["rapidmlx"]
            with self.subTest(config=name):
                self.assertEqual(spec.type, "mlx")
                self.assertIsNone(spec.pull_first)
                self.assertEqual(spec.env, {})

    def test_alias_is_config_driven_not_hardcoded(self):
        """Swapping `rapidmlx_alias` must change the rendered command."""
        cfg = load("config.yaml")
        model = dict(active_model(cfg), rapidmlx_alias="qwen3.5-4b-4bit")
        spec = specs_of(cfg)["rapidmlx"]
        cmd = render_cmd(spec.cmd, _model_substitutions(model, 9001))
        self.assertEqual(cmd[2], "qwen3.5-4b-4bit")
        self.assertEqual(cmd[-1], "9001")


class EngineSpecDefaults(unittest.TestCase):
    def test_parse_engines_preserves_fields(self):
        spec, = bench_cli._parse_engines(
            [{"name": "x", "type": "mlx", "cmd": ["a", "{port}"]}]
        )
        self.assertIsInstance(spec, EngineSpec)
        self.assertEqual(spec.ready_endpoint, "/v1/models")
        self.assertEqual(render_cmd(spec.cmd, {"port": "1234"}), ["a", "1234"])


if __name__ == "__main__":
    unittest.main()
