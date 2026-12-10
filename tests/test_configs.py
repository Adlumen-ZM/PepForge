"""Compile checks and real YAML/Pydantic validation for all experiment presets."""

from __future__ import annotations

import importlib.util
import json
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
PRESET_DIR = CONFIG_DIR / "presets"
EXPECTED_PRESETS = {
    "b0_pure_api_claude.yaml",
    "b0_pure_api_codex.yaml",
    "b1_blank_claude.yaml",
    "b1_blank_codex.yaml",
    "full_claude.yaml",
    "full_codex.yaml",
    "a1_no_codesign.yaml",
    "a2_no_screen.yaml",
    "a3_vision_never.yaml",
    "a3_vision_always.yaml",
    "a4_no_review.yaml",
    "a5_no_mcp.yaml",
    "a6_no_sandbox.yaml",
    "c0_zeroshot_contract.yaml",
    "c1_auto_contract.yaml",
    "c2_hitl_contract.yaml",
    "c3_human_hap_contract.yaml",
}
PYTHON_FILES = [
    *(CONFIG_DIR.glob("*.py")),
    *(ROOT / "runner").glob("*.py"),
    *(ROOT / "runner" / "backends").glob("*.py"),
    Path(__file__),
]
YAML_AVAILABLE = importlib.util.find_spec("yaml") is not None
PYDANTIC_AVAILABLE = importlib.util.find_spec("pydantic") is not None
DEPENDENCY_SKIP = "requires both Pydantic v2 and PyYAML on the host Python"


class PythonSyntaxTests(unittest.TestCase):
    def test_scoped_python_files_compile(self) -> None:
        import pathlib
        import tempfile

        self.assertTrue(PYTHON_FILES, "no scoped Python files discovered")
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = pathlib.Path(tmp_dir)
            for idx, source_path in enumerate(PYTHON_FILES):
                with self.subTest(path=source_path.relative_to(ROOT)):
                    cfile = str(tmp_root / f"{idx}_{source_path.name}c")
                    py_compile.compile(str(source_path), cfile=cfile, doraise=True)


@unittest.skipUnless(YAML_AVAILABLE, "requires PyYAML on the host Python")
class YamlSyntaxTests(unittest.TestCase):
    def test_base_and_every_preset_are_yaml_mappings(self) -> None:
        import yaml

        actual_presets = {path.name for path in PRESET_DIR.glob("*.yaml")}
        self.assertEqual(EXPECTED_PRESETS, actual_presets)
        yaml_paths = [CONFIG_DIR / "base.yaml", *(PRESET_DIR / name for name in sorted(EXPECTED_PRESETS))]
        for yaml_path in yaml_paths:
            with self.subTest(path=yaml_path.relative_to(ROOT)):
                with yaml_path.open("r", encoding="utf-8") as handle:
                    value = yaml.safe_load(handle)
                self.assertIsInstance(value, dict)
                self.assertTrue(value, f"empty configuration: {yaml_path}")


@unittest.skipUnless(YAML_AVAILABLE and PYDANTIC_AVAILABLE, DEPENDENCY_SKIP)
class ConfigSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(ROOT))
        from configs.schema import dump_resolved_config, load_config

        cls.load_config = staticmethod(load_config)
        cls.dump_resolved_config = staticmethod(dump_resolved_config)

    def test_base_defaults_resolve(self) -> None:
        cfg = self.load_config()
        self.assertEqual("pepforge_full", cfg.experiment.name)
        self.assertEqual(42, cfg.experiment.seed)
        self.assertEqual("claude_sdk", cfg.backend.kind)
        self.assertTrue(cfg.ablation.enable_review_loop)
        self.assertEqual(0.90, cfg.ablation.review_gate.min_s_rev)

    def test_all_17_presets_validate(self) -> None:
        actual_presets = {path.name for path in PRESET_DIR.glob("*.yaml")}
        self.assertEqual(EXPECTED_PRESETS, actual_presets)
        for name in sorted(EXPECTED_PRESETS):
            with self.subTest(preset=name):
                cfg = self.load_config(PRESET_DIR / name)
                self.assertEqual(Path(name).stem, cfg.experiment.name)

    def test_dotted_overrides_deep_merge_and_typed_values(self) -> None:
        cfg = self.load_config(
            PRESET_DIR / "a3_vision_never.yaml",
            overrides=[
                "experiment.seed=7",
                "ablation.enable_review_loop=false",
                "ablation.review_gate.min_s_rev=0.95",
            ],
        )
        self.assertEqual(7, cfg.experiment.seed)
        self.assertFalse(cfg.ablation.enable_review_loop)
        self.assertEqual(0.95, cfg.ablation.review_gate.min_s_rev)
        # Unrelated nested defaults survive both the preset and override merges.
        self.assertTrue(cfg.ablation.review_gate.require_c_seq_one)
        self.assertEqual("never", cfg.ablation.vision_mode)

    def test_invalid_overrides_and_mutually_exclusive_values_fail(self) -> None:
        with self.assertRaises(ValueError):
            self.load_config(overrides=["not-an-assignment"])
        with self.assertRaises(ValueError):
            self.load_config(overrides=["experiment=not-a-mapping", "experiment.seed=2"])
        with self.assertRaises(ValueError):
            self.load_config(overrides=["ablation.external_contract_path=/tmp/contract.json"])
        with self.assertRaises(ValueError):
            self.load_config(PRESET_DIR / "b1_blank_claude.yaml", overrides=["prompts.skill_enabled=true"])

    def test_dump_resolved_config_writes_validated_json(self) -> None:
        cfg = self.load_config(PRESET_DIR / "full_codex.yaml")
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = self.dump_resolved_config(cfg, temporary_directory)
            self.assertEqual("resolved_config.json", output_path.name)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual("full_codex", payload["experiment"]["name"])
        self.assertEqual("codex_sdk", payload["backend"]["kind"])
        self.assertEqual(cfg.model_dump(mode="json"), payload)


if __name__ == "__main__":
    unittest.main()
