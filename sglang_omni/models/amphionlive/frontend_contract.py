# SPDX-License-Identifier: Apache-2.0
"""Frontend contract validation and session tool selection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from sglang_omni.models.amphionlive.json_fields import (
    JsonObject,
    normalize_json_object,
    optional_str,
    require_str,
)


@dataclass(frozen=True, kw_only=True)
class ToolSchemaSpec:
    """Single function tool definition rendered into the chat template."""

    name: str
    description: str
    parameters: JsonObject

    def to_function_schema(self) -> JsonObject:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def to_chat_tool(self) -> JsonObject:
        return {
            "type": "function",
            "function": self.to_function_schema(),
        }

    @classmethod
    def from_mapping(cls, raw_mapping: Mapping[str, object]) -> ToolSchemaSpec:
        return cls(
            name=require_str(raw_mapping, "name"),
            description=require_str(raw_mapping, "description"),
            parameters=normalize_json_object(
                raw_mapping.get("parameters"), field_name="parameters"
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DelegateToolOverride:
    """Context-time override for the delegate tool description and required fields."""

    description: str
    required: tuple[str, ...]

    @classmethod
    def from_mapping(cls, raw_mapping: Mapping[str, object]) -> DelegateToolOverride:
        raw_required = raw_mapping.get("required")
        if not isinstance(raw_required, list) or not all(
            isinstance(field_name, str) for field_name in raw_required
        ):
            raise ValueError(
                "delegate_tool_override.required must be a list of strings"
            )
        else:
            pass
        return cls(
            description=require_str(raw_mapping, "description"),
            required=tuple(raw_required),
        )


@dataclass(frozen=True, kw_only=True)
class FrontendContract:
    """Verified training frontend contract loaded from frontend_contract.json."""

    protocol: str
    system_prompt: str
    qa_system_prompt: str
    tool_schemas: tuple[ToolSchemaSpec, ...]
    sha256: str
    qa_sha256: str
    qa_unified_system_prompt: str = ""
    delegate_tool_override: DelegateToolOverride | None = None
    tool_text_rewrites: tuple[tuple[str, str], ...] = ()

    def frontend_tools(self, *, for_context: bool = True) -> list[JsonObject]:
        override = self.delegate_tool_override if for_context else None
        rendered_tools: list[JsonObject] = []
        for schema in self.tool_schemas:
            if override is not None and schema.name == "delegate":
                updated_parameters: JsonObject = dict(schema.parameters)
                updated_parameters["required"] = list(override.required)
                overridden_schema = ToolSchemaSpec(
                    name=schema.name,
                    description=override.description,
                    parameters=updated_parameters,
                )
                rendered_tools.append(overridden_schema.to_chat_tool())
            else:
                rendered_tools.append(schema.to_chat_tool())
        return rendered_tools

    @classmethod
    def from_file(
        cls,
        contract_path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> FrontendContract:
        resolved_path = Path(contract_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Frontend contract not found at {resolved_path}")
        else:
            pass
        raw_contract = json.loads(resolved_path.read_text(encoding="utf-8"))
        if not isinstance(raw_contract, dict):
            raise ValueError(f"Expected JSON object in {resolved_path}")
        else:
            pass

        raw_schemas = raw_contract.get("tool_schemas")
        if not isinstance(raw_schemas, list) or not all(
            isinstance(schema, Mapping) for schema in raw_schemas
        ):
            raise ValueError(f"{resolved_path}: tool_schemas must be a list of objects")
        else:
            tool_schemas = tuple(
                ToolSchemaSpec.from_mapping(schema) for schema in raw_schemas
            )

        raw_override = raw_contract.get("delegate_tool_override")
        if raw_override is None:
            delegate_override: DelegateToolOverride | None = None
        elif isinstance(raw_override, Mapping):
            delegate_override = DelegateToolOverride.from_mapping(raw_override)
        else:
            raise ValueError(
                f"{resolved_path}: delegate_tool_override must be an object or null"
            )

        raw_rewrites = raw_contract.get("tool_text_rewrites", [])
        if not isinstance(raw_rewrites, list):
            raise ValueError(f"{resolved_path}: tool_text_rewrites must be a list")
        else:
            rewrites: list[tuple[str, str]] = []
            for pair in raw_rewrites:
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or not isinstance(pair[0], str)
                    or not isinstance(pair[1], str)
                ):
                    raise ValueError(
                        f"{resolved_path}: tool_text_rewrites entries must be [old, new] strings"
                    )
                else:
                    rewrites.append((pair[0], pair[1]))

        qa_system_prompt = require_str(raw_contract, "qa_system_prompt")
        contract = cls(
            protocol=optional_str(raw_contract, "protocol", "duplex_v5"),
            system_prompt=require_str(raw_contract, "system_prompt"),
            qa_system_prompt=qa_system_prompt,
            qa_unified_system_prompt=optional_str(
                raw_contract, "qa_unified_system_prompt", qa_system_prompt
            ),
            tool_schemas=tool_schemas,
            sha256=require_str(raw_contract, "sha256"),
            qa_sha256=require_str(raw_contract, "qa_sha256"),
            delegate_tool_override=delegate_override,
            tool_text_rewrites=tuple(rewrites),
        )
        serialized_tools = json.dumps(
            contract.frontend_tools(for_context=False),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        computed_sha256 = hashlib.sha256(
            f"{contract.system_prompt}\n{serialized_tools}".encode("utf-8")
        ).hexdigest()
        if computed_sha256 != contract.sha256:
            raise ValueError(
                f"{resolved_path}: prompt and tools hash to {computed_sha256}, "
                f"expected {contract.sha256}"
            )
        else:
            pass
        computed_qa_sha256 = hashlib.sha256(
            contract.qa_system_prompt.encode("utf-8")
        ).hexdigest()
        if computed_qa_sha256 != contract.qa_sha256:
            raise ValueError(
                f"{resolved_path}: qa_system_prompt hashes to {computed_qa_sha256}, "
                f"expected {contract.qa_sha256}"
            )
        else:
            pass
        if expected_sha256 is not None and contract.sha256 != expected_sha256:
            raise ValueError(
                f"{resolved_path}: contract hash {contract.sha256} does not match "
                f"manifest hash {expected_sha256}"
            )
        else:
            pass
        return contract


@dataclass(frozen=True, kw_only=True)
class SessionToolSelection:
    """Session-specific tool schemas paired with excluded contract tool names."""

    tools: tuple[ToolSchemaSpec, ...] = ()
    without: frozenset[str] = field(default_factory=frozenset)


def parse_session_tools(
    raw_tools: object,
    contract: FrontendContract,
) -> tuple[ToolSchemaSpec, ...]:
    """Validate and rewrite client-declared session tools against a contract."""
    if raw_tools is None:
        return ()
    elif not isinstance(raw_tools, list):
        raise ValueError(
            "session_tools must be a list of {name, description, parameters} objects"
        )
    else:
        pass

    parsed_tools: list[ToolSchemaSpec] = []
    for raw_tool in raw_tools:
        if not isinstance(raw_tool, Mapping):
            raise ValueError(
                "session_tools entries must be {name, description, parameters} objects"
            )
        else:
            parsed_tools.append(ToolSchemaSpec.from_mapping(raw_tool))

    reserved_names = {schema.name for schema in contract.tool_schemas}
    declared_names = [tool.name for tool in parsed_tools]
    if len(set(declared_names)) != len(declared_names) or (
        reserved_names & set(declared_names)
    ):
        raise ValueError(
            f"session_tools names must be unique and not in {sorted(reserved_names)}"
        )
    else:
        pass

    if parsed_tools and contract.tool_text_rewrites:
        serialized = json.dumps(
            [tool.to_function_schema() for tool in parsed_tools],
            ensure_ascii=False,
        )
        for old_text, new_text in contract.tool_text_rewrites:
            serialized = serialized.replace(old_text, new_text)
        rewritten_raw = json.loads(serialized)
        assert isinstance(rewritten_raw, list)
        parsed_tools = [ToolSchemaSpec.from_mapping(entry) for entry in rewritten_raw]
    else:
        pass
    return tuple(parsed_tools)
