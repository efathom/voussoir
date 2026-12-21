"""JSON Schema → Pydantic model generation for MCP tool inputs.

MCP servers emit each tool's `input_schema` as a JSON Schema dict. To plug
into voussoir's Tool Protocol (which uses a Pydantic input_schema class),
we synthesize a Pydantic model class at runtime.

Supported JSON Schema features (intentionally narrow):
- type: object with properties + required
- primitive types: string, number, integer, boolean, array, object
- enum constraint → Literal
- default values
- anything else → typing.Any (so we never reject a novel schema)
"""

from __future__ import annotations

import keyword
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

_PRIMITIVES: dict[str, type] = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "object": dict,
    "array": list,
}

_RESERVED_MODEL_ATTRS = frozenset(dir(BaseModel)) | {"model_config", "model_fields"}


def _safe_field_name(prop_name: str, used: set[str]) -> tuple[str, str | None]:
    """Return `(python_field_name, alias_or_None)` safe for Pydantic `create_model`.

    Leading underscores, Python keywords, non-identifier characters, and
    BaseModel attribute names (`schema`, `model_dump`, `copy`, etc.) are
    mapped to a safe field name with `alias=prop_name` so JSON serialization
    and validation still use the remote server's exact property name.
    """
    needs_alias = (
        not prop_name.isidentifier()
        or prop_name.startswith("_")
        or keyword.iskeyword(prop_name)
        or prop_name in _RESERVED_MODEL_ATTRS
    )
    if not needs_alias and prop_name not in used:
        used.add(prop_name)
        return prop_name, None
    cleaned = "".join(c if c.isalnum() or c == "_" else "_" for c in prop_name).lstrip("_")
    base = (
        f"field_{cleaned}"
        if (
            not cleaned
            or cleaned[0].isdigit()
            or keyword.iskeyword(cleaned)
            or cleaned in _RESERVED_MODEL_ATTRS
        )
        else cleaned
    )
    candidate = base
    idx = 2
    while candidate in used or candidate in _RESERVED_MODEL_ATTRS:
        candidate = f"{base}_{idx}"
        idx += 1
    used.add(candidate)
    return candidate, prop_name


def jsonschema_to_pydantic(name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """Build a Pydantic model class from a JSON Schema 'object' definition."""
    properties: dict[str, dict[str, Any]] = schema.get("properties", {}) or {}
    required: set[str] = set(schema.get("required", []) or [])

    fields: dict[str, Any] = {}
    used_names: set[str] = set()
    for prop_name, prop_schema in properties.items():
        py_type = _resolve_type(prop_schema)
        field_name, alias = _safe_field_name(prop_name, used_names)
        is_required = prop_name in required
        field_kwargs: dict[str, Any] = {"description": prop_schema.get("description")}
        if alias is not None:
            field_kwargs["alias"] = alias
        if is_required:
            fields[field_name] = (
                py_type,
                Field(..., **field_kwargs),
            )
        else:
            default = prop_schema.get("default")
            fields[field_name] = (
                py_type | None if default is None else py_type,
                Field(default=default, **field_kwargs),
            )

    safe_name = "".join(c if c.isalnum() else "_" for c in name) or "MCPInput"
    return create_model(
        f"{safe_name}Args",
        __config__=ConfigDict(populate_by_name=True),
        **fields,
    )


def _resolve_type(prop: dict[str, Any]) -> Any:
    enum = prop.get("enum")
    if enum:
        return Literal[tuple(enum)]

    json_type = prop.get("type")
    if json_type == "array":
        item = prop.get("items", {})
        item_t = _resolve_type(item) if isinstance(item, dict) else Any
        return list[item_t]  # type: ignore[valid-type]

    if isinstance(json_type, str) and json_type in _PRIMITIVES:
        return _PRIMITIVES[json_type]

    return Any
