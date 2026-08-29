"""
Phase 0 — Config loader.

This is the load-bearing wall of the whole pipeline: every other module
imports a Config object built here instead of hardcoding domain values.
Retargeting the pipeline at a new client (e.g. swapping the retail
warehouse bot for an airline policy chatbot) means editing
config/client_config.yaml and nothing else.

FDE/SA reference: "Separate environment-specific configuration from
application logic." (technical-teachings.md, Infrastructure and
Enterprise Deployment)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REQUIRED_TOP_LEVEL_KEYS = [
    "client",
    "domain",
    "schema",
    "taxonomy",
    "generation",
    "quality_gate",
    "versioning",
    "reporting",
]


class ConfigError(Exception):
    """Raised when client_config.yaml is missing required sections or values."""


@dataclass
class Config:
    raw: dict[str, Any]
    source_path: Path

    # ---- convenience accessors -------------------------------------------------
    @property
    def client_name(self) -> str:
        return self.raw["client"]["name"]

    @property
    def bot_name(self) -> str:
        return self.raw["client"]["bot_name"]

    @property
    def domain_description(self) -> str:
        return self.raw["domain"]["description"].strip()

    @property
    def current_period(self) -> str:
        return self.raw["domain"]["current_period"]

    @property
    def tables(self) -> dict[str, Any]:
        return self.raw["schema"]["tables"]

    @property
    def product_areas(self) -> list[str]:
        return self.raw["taxonomy"]["product_areas"]

    @property
    def question_categories(self) -> list[str]:
        return self.raw["taxonomy"]["question_categories"]

    @property
    def priority_levels(self) -> list[str]:
        return self.raw["taxonomy"]["priority_levels"]

    @property
    def qa_generation_cfg(self) -> dict[str, Any]:
        return self.raw["generation"]["qa_corpus"]

    @property
    def schema_test_cfg(self) -> dict[str, Any]:
        return self.raw["generation"]["schema_test_cases"]

    @property
    def pass_threshold_pct(self) -> float:
        return float(self.raw["quality_gate"]["pass_threshold_pct"])

    @property
    def corpus_version(self) -> str:
        return self.raw["versioning"]["corpus_version"]

    @property
    def reporting_cfg(self) -> dict[str, Any]:
        return self.raw["reporting"]

    @property
    def banned_terms(self) -> list[str]:
        return [t.lower() for t in self.qa_generation_cfg.get("banned_terms", [])]


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in raw]
    if missing:
        raise ConfigError(
            f"client_config.yaml is missing required top-level section(s): {missing}"
        )

    if not raw["schema"].get("tables"):
        raise ConfigError("client_config.yaml: schema.tables must define at least one table")

    if not raw["taxonomy"].get("product_areas"):
        raise ConfigError("client_config.yaml: taxonomy.product_areas must not be empty")

    if not raw["taxonomy"].get("question_categories"):
        raise ConfigError("client_config.yaml: taxonomy.question_categories must not be empty")

    ratio = raw["generation"]["qa_corpus"].get("correct_ratio")
    if ratio is None or not (0.0 < ratio <= 1.0):
        raise ConfigError("generation.qa_corpus.correct_ratio must be a fraction in (0, 1]")

    return Config(raw=raw, source_path=path)


def validate_schema_shape(config: Config) -> list[str]:
    """
    Deterministic (non-agentic) schema sanity checks. Returns a list of
    warning strings; empty list means the schema looks internally consistent.
    Kept separate from the LLM-driven reasoning in schema_test_generator.py —
    this is the "code" half of the mix for Phase/Deliverable 2.
    """
    warnings: list[str] = []
    tables = config.tables

    for table_name, table_def in tables.items():
        columns = table_def.get("columns", {})
        if not columns:
            warnings.append(f"Table '{table_name}' has no columns defined.")
            continue

        has_pk = any(c.get("role") == "pk" for c in columns.values())
        if not has_pk:
            warnings.append(f"Table '{table_name}' has no column with role: pk.")

        for col_name, col_def in columns.items():
            if col_def.get("role") == "fk":
                ref = col_def.get("references")
                if not ref or "." not in ref:
                    warnings.append(
                        f"Column '{table_name}.{col_name}' is role=fk but has no valid "
                        f"'references' (expected 'table.column')."
                    )
                    continue
                ref_table, ref_col = ref.split(".", 1)
                if ref_table not in tables:
                    warnings.append(
                        f"Column '{table_name}.{col_name}' references unknown table '{ref_table}'."
                    )
                elif ref_col not in tables[ref_table].get("columns", {}):
                    warnings.append(
                        f"Column '{table_name}.{col_name}' references unknown column "
                        f"'{ref_table}.{ref_col}'."
                    )
    return warnings


if __name__ == "__main__":
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config/client_config.yaml"
    cfg = load_config(cfg_path)
    print(f"Loaded config for client: {cfg.client_name}")
    print(f"Domain: {cfg.domain_description}")
    print(f"Tables: {list(cfg.tables.keys())}")
    warnings = validate_schema_shape(cfg)
    if warnings:
        print("\nSchema warnings:")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("\nSchema shape looks consistent.")
