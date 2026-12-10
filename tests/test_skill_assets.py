"""Validate the domain-neutral PepForge skill assets without pipeline dependencies."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:  # Optional on the host WSL; only parser-dependent tests skip.
    yaml = None


ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / "skills" / "pepforge"
CATALOG_PATH = SKILL_DIR / "menus" / "menu_catalog.yaml"
PRESET_PATH = SKILL_DIR / "menus" / "presets" / "general_peptide_v1.yaml"

AGENT_DIRS = (
    "01_analysis",
    "02_search_screen",
    "03_schema_menu",
    "04_test_refine",
    "05_db_builder",
    "06_extraction",
    "07_review",
    "08_knowledge_wrap",
)

REQUIRED_ASSETS = (
    SKILL_DIR / "SKILL.md",
    CATALOG_PATH,
    PRESET_PATH,
    SKILL_DIR / "references" / "workflow_t0_t6.md",
    SKILL_DIR / "references" / "sql_contract.md",
    SKILL_DIR / "references" / "search_syntax.md",
    *(SKILL_DIR / "references" / "agents" / name / "default.md" for name in AGENT_DIRS),
)

REQUIRED_FIELDS = {
    "paper_id",
    "doi",
    "pmid",
    "title",
    "journal_title",
    "publication_year",
    "entity_name_raw",
    "entity_role",
    "sequence_status",
    "sequence_raw",
    "sequence_normalized",
    "sequence_length",
    "is_sequence_backfilled",
    "sequence_source_type",
    "sequence_source_id",
    "entity_type",
    "design_source",
    "modification_category",
    "modification_detail",
    "entity_carrier_type",
    "assay_category",
    "validation_method_raw",
    "validation_method",
    "assay_entity",
    "target_material_class",
    "target_substrate",
    "evidence_level",
    "additive_system_type",
    "delivery_mode",
    "metric_type",
    "value_op",
    "metric_value",
    "metric_sd",
    "metric_unit",
    "p_value",
    "qualitative_outcome",
    "peptide_concentration",
    "condition_ph",
    "condition_temperature_c",
    "condition_buffer_or_medium",
    "control_type",
    "section_path",
    "subsection_label",
    "figure_ref",
    "table_ref",
    "page_no",
    "quote_snippet",
    "trace_status",
}

ALLOWED_FIELD_TYPES = {
    "categorical",
    "numeric_continuous",
    "identifier",
    "free_text",
    "structured",
}
ALLOWED_NCNS_ROLES = {"peptide", "assay", "value_op", "unit", "target"}
TIER_WEIGHTS = {1: 1.0, 2: 0.6, 3: 0.3}

# HAp is matched as a standalone token so ordinary words such as "shape" pass.
LEAKAGE_PATTERNS = {
    "HAp": re.compile(r"(?<![A-Za-z])hap(?![A-Za-z])", re.IGNORECASE),
    "hydroxyapatite": re.compile(r"hydroxyapatite", re.IGNORECASE),
    "enamel": re.compile(r"enamel", re.IGNORECASE),
    "dentin": re.compile(r"dentin", re.IGNORECASE),
}


if yaml is not None:

    class UniqueKeyLoader(yaml.SafeLoader):
        """Safe YAML loader that rejects duplicate keys instead of overwriting them."""

        def construct_mapping(self, node, deep=False):
            self.flatten_mapping(node)
            mapping = {}
            for key_node, value_node in node.value:
                key = self.construct_object(key_node, deep=deep)
                if key in mapping:
                    raise ValueError(
                        f"Duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}"
                    )
                mapping[key] = self.construct_object(value_node, deep=deep)
            return mapping


def _field_names_from_text(text: str) -> list[str]:
    """Read top-level field names with the stdlib, independently of YAML import."""
    names: list[str] = []
    in_fields = False
    for line in text.splitlines():
        if line == "fields:":
            in_fields = True
            continue
        if in_fields and line and not line.startswith(" "):
            break
        if in_fields:
            match = re.fullmatch(r"  ([a-z][a-z0-9_]*):", line)
            if match:
                names.append(match.group(1))
    return names


class SkillAssetTests(unittest.TestCase):
    def load_yaml(self, path: Path):
        if yaml is None:
            self.skipTest("PyYAML is not installed on host WSL")
        with path.open("r", encoding="utf-8", newline="") as stream:
            data = yaml.load(stream, Loader=UniqueKeyLoader)
        self.assertIsInstance(data, dict, path)
        return data

    def test_required_files_exist(self):
        missing = [path.relative_to(ROOT).as_posix() for path in REQUIRED_ASSETS if not path.is_file()]
        self.assertEqual(missing, [])
        self.assertTrue(Path(__file__).is_file())

    def test_yaml_files_parse_and_have_expected_roots(self):
        catalog = self.load_yaml(CATALOG_PATH)
        preset = self.load_yaml(PRESET_PATH)
        self.assertIsInstance(catalog.get("fields"), dict)
        self.assertIsInstance(catalog.get("enums"), dict)
        self.assertIsInstance(catalog.get("policies"), dict)
        self.assertIsInstance(preset.get("selected_fields"), list)

    def test_field_names_are_unique_without_yaml_dependency(self):
        names = _field_names_from_text(CATALOG_PATH.read_text(encoding="utf-8"))
        self.assertTrue(names)
        duplicates = sorted({name for name in names if names.count(name) > 1})
        self.assertEqual(duplicates, [])
        self.assertTrue(REQUIRED_FIELDS.issubset(names))

    def test_catalog_field_metadata_and_required_fields(self):
        fields = self.load_yaml(CATALOG_PATH)["fields"]
        self.assertEqual(len(fields), len(set(fields)))
        self.assertEqual(REQUIRED_FIELDS - set(fields), set())

        for name, spec in fields.items():
            with self.subTest(field=name):
                self.assertIsInstance(spec, dict)
                self.assertIn("tier", spec)
                self.assertIn("weight", spec)
                self.assertIn("field_type", spec)
                self.assertIn("description", spec)
                self.assertIn(spec["tier"], TIER_WEIGHTS)
                self.assertIn(spec["weight"], {1.0, 0.6, 0.3})
                self.assertEqual(spec["weight"], TIER_WEIGHTS[spec["tier"]])
                self.assertIn(spec["field_type"], ALLOWED_FIELD_TYPES)
                self.assertIsInstance(spec["description"], str)
                self.assertTrue(spec["description"].strip())
                self.assertTrue("enum" in spec or "format" in spec)
                if "ncns_role" in spec:
                    self.assertIn(spec["ncns_role"], ALLOWED_NCNS_ROLES)

    def test_global_enums_missingness_and_preset(self):
        catalog = self.load_yaml(CATALOG_PATH)
        enums = catalog["enums"]
        self.assertEqual(
            enums["entity_role"],
            ["primary_candidate", "positive_control", "negative_control", "reference_comparator"],
        )
        self.assertEqual(
            enums["sequence_status"],
            ["explicit", "partial", "not_reported", "backtrace_required"],
        )
        self.assertEqual(
            enums["assay_entity"],
            [
                "free_peptide",
                "labeled_peptide",
                "displayed_clone",
                "full_protein",
                "carrier_composite",
                "unclear",
            ],
        )
        self.assertEqual(
            enums["evidence_level"],
            ["ex_vivo", "in_vitro", "animal_in_vivo", "clinical", "in_silico"],
        )
        missingness = catalog["policies"]["missingness"]
        self.assertTrue(missingness["mutually_exclusive"])
        self.assertEqual(missingness["codes"], ["not_reported", "none", "unclear"])
        self.assertEqual(
            set(missingness["states"]),
            {"not_reported", "none", "unclear", "database_null"},
        )

        preset = self.load_yaml(PRESET_PATH)
        selected = preset["selected_fields"]
        self.assertEqual(len(selected), len(set(selected)))
        self.assertTrue(set(selected).issubset(catalog["fields"]))
        fields = catalog["fields"]
        self.assertEqual({name for name, spec in fields.items() if spec["tier"] == 1} - set(selected), set())
        self.assertEqual({name for name in selected if fields[name]["tier"] == 3}, set())
        self.assertTrue({name for name in selected if fields[name]["tier"] == 2})

    def test_zero_domain_leakage(self):
        paths = [SKILL_DIR / "SKILL.md"]
        for directory in (SKILL_DIR / "menus", SKILL_DIR / "references"):
            paths.extend(path for path in directory.rglob("*") if path.is_file())

        violations = []
        for path in paths:
            text = path.read_text(encoding="utf-8")
            for term, pattern in LEAKAGE_PATTERNS.items():
                for match in pattern.finditer(text):
                    line = text.count("\n", 0, match.start()) + 1
                    violations.append(f"{path.relative_to(ROOT)}:{line}: {term}")
        self.assertEqual(violations, [])

    def test_assets_use_lf_and_skill_is_concise(self):
        for path in REQUIRED_ASSETS:
            with self.subTest(asset=path.relative_to(ROOT).as_posix()):
                data = path.read_bytes()
                self.assertNotIn(b"\r", data)
        self.assertLess(len((SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").splitlines()), 500)


if __name__ == "__main__":
    unittest.main()
