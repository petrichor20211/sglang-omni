# SPDX-License-Identifier: Apache-2.0
"""JSON field validation for AmphionLive manifests and session payloads."""

from __future__ import annotations

from collections.abc import Mapping

from sglang_omni.utils.json import JsonValue

JsonObject = dict[str, JsonValue]


def normalize_json_value(raw_value: object, *, field_name: str) -> JsonValue:
    if raw_value is None or isinstance(raw_value, (str, bool, int, float)):
        return raw_value
    elif isinstance(raw_value, list):
        return [
            normalize_json_value(element, field_name=field_name)
            for element in raw_value
        ]
    elif isinstance(raw_value, Mapping):
        normalized: JsonObject = {}
        for field_key, field_value in raw_value.items():
            if not isinstance(field_key, str):
                raise ValueError(f"{field_name} mapping keys must be strings")
            else:
                normalized[field_key] = normalize_json_value(
                    field_value, field_name=field_name
                )
        return normalized
    else:
        raise ValueError(
            f"{field_name} contains unsupported JSON value type {type(raw_value).__name__}"
        )


def normalize_json_object(raw_value: object, *, field_name: str) -> JsonObject:
    normalized = normalize_json_value(raw_value, field_name=field_name)
    if not isinstance(normalized, dict):
        raise ValueError(f"{field_name} must be a JSON object")
    else:
        return normalized


def require_int(mapping: Mapping[str, object], field_name: str) -> int:
    field_value = mapping.get(field_name)
    if isinstance(field_value, bool) or not isinstance(field_value, int):
        raise ValueError(f"Expected integer for {field_name!r}, got {field_value!r}")
    else:
        return field_value


def require_float(mapping: Mapping[str, object], field_name: str) -> float:
    field_value = mapping.get(field_name)
    if isinstance(field_value, bool) or not isinstance(field_value, (int, float)):
        raise ValueError(f"Expected float for {field_name!r}, got {field_value!r}")
    else:
        return float(field_value)


def require_bool(mapping: Mapping[str, object], field_name: str) -> bool:
    field_value = mapping.get(field_name)
    if not isinstance(field_value, bool):
        raise ValueError(f"Expected boolean for {field_name!r}, got {field_value!r}")
    else:
        return field_value


def require_str(mapping: Mapping[str, object], field_name: str) -> str:
    field_value = mapping.get(field_name)
    if not isinstance(field_value, str):
        raise ValueError(f"Expected string for {field_name!r}, got {field_value!r}")
    else:
        return field_value


def optional_int(mapping: Mapping[str, object], field_name: str, default: int) -> int:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_int(mapping, field_name)


def optional_float(
    mapping: Mapping[str, object], field_name: str, default: float
) -> float:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_float(mapping, field_name)


def optional_bool(
    mapping: Mapping[str, object], field_name: str, default: bool
) -> bool:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_bool(mapping, field_name)


def optional_str(mapping: Mapping[str, object], field_name: str, default: str) -> str:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_str(mapping, field_name)
