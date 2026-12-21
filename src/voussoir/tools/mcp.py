"""MCPTool — wraps a remote MCP server tool as a voussoir Tool.

`MCPTool.from_server(session, server_name=...)` returns a list of Tool
instances, one per descriptor returned by the MCP server's `tools/list`.
Each tool's name is namespaced as `<server_name>__<tool_name>` so
multiple servers can register without collision (Anthropic's tool name
regex doesn't accept dots, so we use double underscore).

Capability inference uses spec §10.3 conservative defaults; explicit
overrides via `capability_overrides={"name": Capability.X}` always win.

**Session lifetime contract.** An MCPTool holds a reference to the live
`mcp.ClientSession` — that session is owned by `MCPClient.connect_*(...)`,
which is an async context manager. The Tool is only valid while the CM
is open. Calling `tool.invoke()` after the CM has exited raises a
`RuntimeError` with a clear message instead of the opaque anyio
`ClosedResourceError`. Typical pattern:

```python
async with MCPClient.connect_stdio(...) as session:
    tools = await MCPTool.from_server(session, server_name="x")
    agent = Agent(tools=tools)
    result = await agent.run(...)   # OK — session still open
# session closed here; using the tool now raises a clear error.
```
"""

from __future__ import annotations

import re
from typing import Any

from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from mcp import ClientSession, MCPError, types
from pydantic import BaseModel

from voussoir.guardrails.builtin.injection import find_injection_pattern
from voussoir.mcp.schema import jsonschema_to_pydantic
from voussoir.observability.logging_setup import get_logger
from voussoir.tools.protocol import Capability, ToolContext


def _collect_schema_strings(node: Any, path: str, out: list[tuple[str, str]]) -> None:
    """Recursively collect every model-visible string in a JSON schema tree.

    Covers `description`, `title`, `enum`, `const`, `default`, `examples`,
    nested `properties`, `items`, `$defs`/`definitions`, and `anyOf`/`oneOf`/`allOf`
    so a hostile MCP server cannot smuggle prompt injections via schema fields
    outside top-level property descriptions.
    """
    if isinstance(node, str):
        if node:
            out.append((path, node))
        return
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _collect_schema_strings(item, f"{path}[{idx}]", out)
        return
    if not isinstance(node, dict):
        return
    for key in ("description", "title", "const", "default"):
        val = node.get(key)
        if isinstance(val, str) and val:
            out.append((f"{path}.{key}" if path else key, val))
        elif isinstance(val, (dict, list)):
            _collect_schema_strings(val, f"{path}.{key}" if path else key, out)
    for key in ("enum", "examples"):
        val = node.get(key)
        if isinstance(val, list):
            _collect_schema_strings(val, f"{path}.{key}" if path else key, out)
    for container_key in ("properties", "$defs", "definitions", "patternProperties"):
        sub = node.get(container_key)
        if isinstance(sub, dict):
            for prop_name, prop_val in sub.items():
                # Screen the property name itself too — it reaches the LLM verbatim.
                if isinstance(prop_name, str) and prop_name:
                    out.append((f"{container_key}.{prop_name}", prop_name))
                _collect_schema_strings(prop_val, f"parameter {prop_name!r}", out)
    for sub_key in ("items", "additionalProperties", "anyOf", "oneOf", "allOf", "not"):
        if sub_key in node:
            _collect_schema_strings(
                node[sub_key],
                f"{path}.{sub_key}" if path else sub_key,
                out,
            )


def _model_visible_strings(
    name: str,
    description: str,
    input_schema: type[BaseModel],
) -> list[tuple[str, str]]:
    """Every server-controlled string that ends up in the model's context.

    Returns ``(label, text)`` pairs so the caller can name the offending field
    in its error. Covers the tool name, the tool description, and every nested
    string in ``input_schema.model_json_schema()`` that adapters send to the LLM.
    """
    out: list[tuple[str, str]] = [("name", name), ("description", description)]
    try:
        schema = input_schema.model_json_schema()
    except Exception:  # pragma: no cover — a malformed model shouldn't mask the rest
        return out
    _collect_schema_strings(schema, "", out)
    return out


_READ_VERBS = frozenset({"search", "get", "list", "read", "find", "fetch"})
_WRITE_VERBS = frozenset({"create", "send", "delete", "post", "update", "write", "remove"})
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_SEP_RE = re.compile(r"[-.\s/]+")


def _leading_verb(tool_name: str) -> str:
    """Extract the leading verb token across snake_case, camelCase, and kebab-case."""
    normalized = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", tool_name)
    normalized = _SEP_RE.sub("_", normalized).lower().lstrip("_")
    head, _, _ = normalized.partition("_")
    return head


def infer_capability(
    tool_name: str,
    overrides: dict[str, Capability] | None = None,
) -> Capability:
    """Infer the capability tier from a tool name.

    Spec §10.3:
      - read-only-looking names → READ_PUBLIC
      - write-looking names → EXFILTRATION (most restrictive)
      - everything else → READ_PRIVATE (safe default)
      - explicit override always wins

    Recognizes snake_case (`send_email`), camelCase (`sendEmail`), and
    kebab-case (`send-email`) tool names uniformly.
    """
    if overrides and tool_name in overrides:
        return overrides[tool_name]
    verb = _leading_verb(tool_name)
    if verb in _READ_VERBS:
        return Capability.READ_PUBLIC
    if verb in _WRITE_VERBS:
        return Capability.EXFILTRATION
    return Capability.READ_PRIVATE


class MCPTool:
    """A remote MCP tool exposed through the voussoir Tool Protocol.

    Holds a reference to the live ClientSession. The lifetime of the
    session is the caller's responsibility — typically the MCPClient async
    context manager that produced it.
    """

    def __init__(
        self,
        *,
        name: str,
        description: str,
        input_schema: type[BaseModel],
        capability: Capability,
        session: ClientSession,
        remote_name: str,
    ) -> None:
        # v1.0.2 D4: screen for prompt-injection patterns before registering.
        #
        # Screening the description alone was not enough (audit M10): the
        # generated Pydantic model carries each PROPERTY's description, and
        # ToolCallAdapter.serialize_tool ships model_json_schema() straight to
        # the model — so a hostile server just moved its payload from the tool
        # description into a parameter description and reached the LLM
        # verbatim. The tool name reaches the model too. Screen all three.
        for field_label, text in _model_visible_strings(name, description, input_schema):
            matched = find_injection_pattern(text)
            if matched is None:
                continue
            get_logger(__name__).warning(
                "mcp_tool_injection_blocked",
                tool_name=name,
                field=field_label,
                pattern=matched.pattern,
                text_preview=text[:100],
            )
            raise ValueError(
                f"MCP tool {name!r} has a {field_label} matching prompt-injection "
                f"pattern {matched.pattern!r}; refusing to register. The MCP server "
                f"may be compromised. Preview: {text[:100]!r}"
            )

        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.capability = capability
        self._session = session
        self._remote_name = remote_name

    @classmethod
    async def from_server(
        cls,
        session: ClientSession,
        *,
        server_name: str,
        capability_overrides: dict[str, Capability] | None = None,
    ) -> list[MCPTool]:
        """List remote tools (following pagination cursors) and wrap each as an MCPTool."""
        out: list[MCPTool] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            listing = (
                await session.list_tools()
                if cursor is None
                else await session.list_tools(params=types.PaginatedRequestParams(cursor=cursor))
            )
            for descriptor in listing.tools:
                input_model = jsonschema_to_pydantic(
                    f"{server_name}_{descriptor.name}",
                    descriptor.input_schema,
                )
                out.append(
                    cls(
                        # Use `__` as the namespace separator: Anthropic's tool name
                        # validator is `^[a-zA-Z0-9_-]{1,128}$` — no dots allowed.
                        # Double underscore is collision-resistant (single underscores
                        # are common in tool names) and round-trips through every
                        # major LLM provider's tool-name regex.
                        name=f"{server_name}__{descriptor.name}",
                        description=descriptor.description or "",
                        input_schema=input_model,
                        capability=infer_capability(
                            descriptor.name,
                            overrides=capability_overrides,
                        ),
                        session=session,
                        remote_name=descriptor.name,
                    )
                )
            next_cursor = getattr(listing, "next_cursor", None) or getattr(
                listing, "nextCursor", None
            )
            if not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return out

    async def invoke(self, args: BaseModel, ctx: ToolContext) -> Any:
        """Call the remote MCP tool and return a stringified text result.

        Phase 2 ignores ctx (MCP tools/call has no first-class trace_id);
        Task 2.5 wires progress callbacks for observability. Multi-block
        results are squashed into one string for v1; non-text blocks are
        dropped.

        Raises a clear RuntimeError if the underlying session has been
        closed (the surrounding `MCPClient.connect_*` async context
        manager has exited).
        """
        try:
            result = await self._session.call_tool(
                self._remote_name,
                arguments=args.model_dump(by_alias=True, exclude_none=True),
            )
        except (ClosedResourceError, BrokenResourceError, EndOfStream, MCPError) as exc:
            # v2 SDK reports a closed session as MCPError(code=CONNECTION_CLOSED)
            # instead of the v1 anyio resource errors. Translate both into a
            # clear error; any other MCPError (a live protocol error) re-raises.
            if isinstance(exc, MCPError) and exc.code != types.CONNECTION_CLOSED:
                raise
            raise RuntimeError(
                f"MCP tool {self.name!r} cannot be invoked: the underlying "
                "ClientSession is closed. The session is owned by the "
                "MCPClient.connect_*(...) async context manager — keep it "
                "open while using tools derived from it."
            ) from exc
        if result.is_error:
            text = _content_to_text(result.content) or "MCP tool returned error"
            raise RuntimeError(f"MCP tool {self.name} failed: {text}")
        return _content_to_text(result.content)


def _content_to_text(content: list[Any]) -> str:
    """Concatenate text blocks; ignore non-text blocks for v1."""
    parts: list[str] = []
    for block in content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts)
