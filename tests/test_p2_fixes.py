"""Regression tests for P2 CLI, broker, A2A forwarder, YASE, pricing, and container fixes."""

from __future__ import annotations

import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import jwt
import pytest
from click.testing import CliRunner
from ctxforge.protocols.llm import LLMResponse

from voussoir.a2a.keys import EnvKeyProvider
from voussoir.agent.agent import Agent
from voussoir.agent.result import AgentResult
from voussoir.auth.a2a import DefaultJWTPrincipalMapper, SameOrgPassthroughForwarder
from voussoir.auth.authorizers.deny_by_default import DenyByDefaultAuthorizer
from voussoir.auth.brokers.chained import ChainedCredentialBroker
from voussoir.auth.brokers.env import EnvCredentialBroker
from voussoir.auth.brokers.keychain import KeychainCredentialBroker
from voussoir.auth.brokers.oauth2 import OAuth2CredentialBroker
from voussoir.auth.credentials import AuthRequirement, AuthType, Credentials
from voussoir.auth.errors import AuthenticationFailedError, MissingCredentialError
from voussoir.auth.principal import Principal
from voussoir.auth.protocol import Authorizer, CredentialBroker
from voussoir.cli.main import main
from voussoir.container.defaults import default_container
from voussoir.guardrails.protocol import IGuardrailChain
from voussoir.llm.pricing import compute_cost
from voussoir.memory.backends.yase.client import YaseClient
from voussoir.memory.backends.yase.retriever import YaseRetriever
from voussoir.memory.backends.yase.tool import make_yase_search_tool
from voussoir.testing import make_container, make_runtime_container, multi_turn_llm, stub_llm
from voussoir.tools.protocol import Capability, ToolContext

# ---------------------------------------------------------------------------
# CLI: cmd_new, cmd_run, cmd_doctor, research template
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_name",
    ["../escape", "/tmp/abs", "sub/dir", 'bad"; import os #', "-leading-dash", ""],
)
def test_p2_cmd_new_rejects_traversal_and_injection(tmp_path: Path, monkeypatch, bad_name: str):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    res = runner.invoke(main, ["new", bad_name])
    assert res.exit_code != 0


def test_p2_cmd_new_research_template_wires_dev_authorizer(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    res = runner.invoke(main, ["new", "my-research", "--template", "research"])
    assert res.exit_code == 0, res.output
    main_py = (tmp_path / "my-research" / "main.py").read_text(encoding="utf-8")
    assert "AllowAllAuthorizer" in main_py


def test_p2_cmd_run_missing_config_fails_before_reading_stdin(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    # Even with --input - (stdin), missing --config fails immediately without waiting.
    res = runner.invoke(main, ["run", "agent", "--config", str(tmp_path / "missing.yaml")])
    assert res.exit_code != 0
    assert "not found" in res.output.lower()


def test_p2_cmd_doctor_treats_base_deps_as_required(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    runner = CliRunner()
    res = runner.invoke(main, ["doctor"])
    assert res.exit_code == 0
    assert "PyJWT importable" in res.output
    assert "PyJWT (a2a optional)" not in res.output
    assert "cryptography importable" in res.output
    assert "keyring importable" in res.output


# ---------------------------------------------------------------------------
# Auth: DefaultJWTPrincipalMapper, SameOrgPassthroughForwarder, Brokers
# ---------------------------------------------------------------------------


async def test_p2_jwt_mapper_handles_string_and_none_groups():
    mapper = DefaultJWTPrincipalMapper()
    p_str = await mapper.map({"sub": "alice", "groups": "admin"})
    assert p_str.roles == ["admin"]
    p_none = await mapper.map({"sub": "bob", "groups": None, "iat": None})
    assert p_none.roles == []


async def test_p2_passthrough_forwarder_rejects_expired_and_caps_ttl(fresh_env):
    kp = EnvKeyProvider(allow_ephemeral=True)
    fwd = SameOrgPassthroughForwarder(key_provider=kp, issuer="caller", ttl_s=300)
    now = datetime.now(UTC)

    expired = Principal(
        user_id="alice",
        issued_at=now - timedelta(hours=1),
        expires_at=now - timedelta(seconds=1),
    )
    with pytest.raises(AuthenticationFailedError, match="expired"):
        await fwd.forward(expired, "https://peer/a2a", audience="peer")

    short_lived = Principal(
        user_id="alice",
        issued_at=now,
        expires_at=now + timedelta(seconds=45),
    )
    token = await fwd.forward(short_lived, "https://peer/a2a", audience="peer")
    claims = jwt.decode(
        token,
        kp.jwt_secret(),
        algorithms=[kp.jwt_algorithm()],
        audience="peer",
        issuer="caller",
    )
    assert claims["exp"] <= int(short_lived.expires_at.timestamp())  # type: ignore[union-attr]


async def test_p2_chained_broker_refresh_does_not_short_circuit_on_noop_env():
    class _StubHTTP:
        async def post(self, url: str, data: dict[str, str] | None = None) -> Any:
            del url, data
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            resp.json = MagicMock(
                return_value={
                    "access_token": "fresh-oauth",
                    "expires_in": 3600,
                    "refresh_token": "ref-2",
                }
            )
            return resp

    oauth = OAuth2CredentialBroker(
        client_id="cid",
        client_secret="csec",
        token_url="https://auth.example/token",
        scopes=[],
        http_client=_StubHTTP(),  # type: ignore[arg-type]
    )
    chained = ChainedCredentialBroker([EnvCredentialBroker(), oauth])
    stale = Credentials(
        auth_type=AuthType.OAUTH2,
        headers={"Authorization": "Bearer old"},
        expires_at=0.0,
        metadata={"refresh_token": "ref-1"},
    )
    refreshed = await chained.refresh(stale)
    assert refreshed.headers["Authorization"] == "Bearer fresh-oauth"


async def test_p2_keychain_resolve_stamps_metadata_so_refresh_works(monkeypatch):
    store: dict[tuple[str, str], str] = {("voussoir", "github"): "v1"}
    fake_keyring = types.ModuleType("keyring")
    fake_keyring.get_password = lambda ns, svc: store.get((ns, svc))  # type: ignore[attr-defined]
    fake_keyring.set_password = lambda ns, svc, val: store.__setitem__((ns, svc), val)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "keyring", fake_keyring)

    broker = KeychainCredentialBroker()
    req = AuthRequirement(auth_type=AuthType.BEARER, service="github")
    p = Principal(user_id="u", issued_at=datetime.now(UTC))
    c1 = await broker.resolve(req, p, ToolContext(run_id="r", span_id="s"))
    assert c1.metadata.get("keychain_service") == "github"
    assert c1.headers["Authorization"] == "Bearer v1"

    store[("voussoir", "github")] = "v2"
    c2 = await broker.refresh(c1)
    assert c2.headers["Authorization"] == "Bearer v2"


async def test_p2_env_broker_rejects_newlines(monkeypatch):
    monkeypatch.setenv("SVC_API_KEY", "bad\r\nX-Injected: yes")
    broker = EnvCredentialBroker()
    with pytest.raises(MissingCredentialError, match="newline"):
        await broker.resolve(
            AuthRequirement(auth_type=AuthType.API_KEY, service="svc"),
            Principal(user_id="u", issued_at=datetime.now(UTC)),
            ToolContext(run_id="r", span_id="s"),
        )


def test_p2_agent_result_to_wire_fails_closed_on_unknown_profile():
    r = AgentResult[str](
        output="ok",
        trace_id="t",
        steps=[],
        tokens_in=1,
        tokens_out=1,
        cost_usd=0.0,
        duration_ms=1.0,
        delegation_chain=[],
        cascade_history=[],
        guardrail_decisions=[],
        finish_reason="completed",
    )
    with pytest.raises(ValueError, match="Unknown wire profile"):
        r.to_wire(profile="Public")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# YASE, Pricing, Container Defaults, Testing Helpers
# ---------------------------------------------------------------------------


async def test_p2_yase_client_encodes_collection_id_and_supports_async_cm():
    seen_paths: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.raw_path.decode())
        if req.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json={"results": []})

    with pytest.raises(ValueError, match="retry_attempts"):
        YaseClient(base_url="https://yase.example", retry_attempts=0)

    async with YaseClient(base_url="https://yase.example") as client:
        client._http = httpx.AsyncClient(  # noqa: SLF001
            base_url="https://yase.example",
            transport=httpx.MockTransport(_handler),
        )
        await client.search(collection_id="../admin?x=1", query="hello")
        out = await client.delete_collection("a/b")
        assert out == {}

    assert seen_paths[0] == "/v1/collections/..%2Fadmin%3Fx%3D1/search"
    assert seen_paths[1] == "/v1/collections/a%2Fb"


def test_p2_yase_tool_accepts_custom_name_and_capability():
    retriever = YaseRetriever(client=MagicMock())
    t = make_yase_search_tool(retriever, name="internal_kb", capability=Capability.READ_PRIVATE)
    assert t.name == "internal_kb"
    assert t.capability == Capability.READ_PRIVATE


def test_p2_pricing_avoids_prefix_collisions_and_multi_segment_namespaces():
    # gpt-4.1-nano ($0.10/$0.40) must NOT price at gpt-4.1 ($2.00/$8.00).
    assert compute_cost("gpt-4.1-nano", 1_000_000, 1_000_000) == pytest.approx(0.50)
    assert compute_cost("openrouter/openai/gpt-4.1-nano", 1_000_000, 1_000_000) == pytest.approx(
        0.50
    )
    # o1-mini ($1.10/$4.40) must NOT price at o1 ($15.00/$60.00).
    assert compute_cost("o1-mini", 1_000_000, 1_000_000) == pytest.approx(5.50)
    # o3-pro ($20/$80) and o3-mini ($1.10/$4.40) distinct from o3 ($2/$8).
    assert compute_cost("o3-mini", 1_000_000, 1_000_000) == pytest.approx(5.50)
    assert compute_cost("o3-pro", 1_000_000, 1_000_000) == pytest.approx(100.00)


def test_p2_default_container_binds_and_freezes_credential_broker(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    c = default_container()
    broker = c.resolve(CredentialBroker)  # type: ignore[type-abstract]
    assert isinstance(broker, ChainedCredentialBroker)
    with pytest.raises(RuntimeError, match="frozen"):
        c.bind(CredentialBroker, EnvCredentialBroker())  # type: ignore[type-abstract]


def test_p2_make_runtime_container_has_fail_closed_defaults_and_stays_unfrozen():
    c = make_runtime_container()
    assert isinstance(c.resolve(Authorizer), DenyByDefaultAuthorizer)  # type: ignore[type-abstract]
    chain = c.resolve(IGuardrailChain)  # type: ignore[type-abstract]
    assert chain.count() > 0  # standard profile, not empty
    # Still rebindable (no freeze)
    c.bind(Authorizer, DenyByDefaultAuthorizer())  # type: ignore[type-abstract]


async def test_p2_stub_llm_and_multi_turn_llm_support_agent_stream():
    a1 = Agent("a1", container=make_container(stub_llm(content="streamed-ok")))
    tokens = [ev.payload["text"] async for ev in a1.stream("hi") if ev.kind == "token"]
    assert "".join(tokens) == "streamed-ok"

    turns = [
        LLMResponse(
            content="turn-1",
            model="stub",
            input_tokens=1,
            output_tokens=1,
            finish_reason="end_turn",
        )
    ]
    a2 = Agent("a2", container=make_container(multi_turn_llm(turns)))
    tokens2 = [ev.payload["text"] async for ev in a2.stream("hi") if ev.kind == "token"]
    assert "".join(tokens2) == "turn-1"
