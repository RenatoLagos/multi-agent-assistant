import json

import pytest

from chief_of_staff.infra.mcp.config import (
    MCPClientConfig,
    MissingEnvVarError,
    expand,
    load_config,
    resolve_servers,
)

STDIO = {"transport": "stdio", "command": "uvx", "allowed_tools": ["a"]}


def write(tmp_path, data):
    path = tmp_path / "mcp.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def test_valid_config_parses_with_defaults(tmp_path):
    config = load_config(write(tmp_path, {"servers": {"time": STDIO}}))
    server = config.servers["time"]
    assert server.agents == ("external",)
    assert server.timeout_seconds == 30
    assert server.enabled is True


def test_http_server_parses(tmp_path):
    http = {
        "transport": "http",
        "url": "https://x/mcp",
        "allowed_tools": ["t"],
        "agents": ["productivity"],
    }
    config = load_config(write(tmp_path, {"servers": {"web": http}}))
    assert config.servers["web"].url == "https://x/mcp"


@pytest.mark.parametrize(
    "server",
    [
        {"transport": "stdio", "command": "uvx"},  # allowed_tools missing
        {**STDIO, "allowed_tools": []},
        {**STDIO, "allowed_tools": ["*"]},
        {**STDIO, "agents": ["nope"]},
        {**STDIO, "agents": []},
        {**STDIO, "timeout_seconds": 0},
        {**STDIO, "surprise": 1},
        {"transport": "ftp", "command": "x", "allowed_tools": ["a"]},
    ],
)
def test_invalid_server_is_rejected(tmp_path, server):
    assert load_config(write(tmp_path, {"servers": {"s": server}})) is None


@pytest.mark.parametrize("name", ["Bad", "has space", "dot.name", "", "a" * 33])
def test_bad_server_name_is_rejected(tmp_path, name):
    assert load_config(write(tmp_path, {"servers": {name: STDIO}})) is None


@pytest.mark.parametrize("content", ["{not json", "[]", ""])
def test_invalid_json_yields_none(tmp_path, content):
    assert load_config(write(tmp_path, content)) is None


def test_missing_file_yields_none(tmp_path):
    assert load_config(tmp_path / "absent.json") is None


def test_env_expansion_in_env_headers_url_and_args():
    config = MCPClientConfig.model_validate(
        {
            "servers": {
                "a": {**STDIO, "args": ["--k=${KEY}"], "env": {"TOKEN": "${KEY}"}},
                "b": {
                    "transport": "http",
                    "url": "https://${HOST}/mcp",
                    "allowed_tools": ["t"],
                    "headers": {"Authorization": "Bearer ${KEY}"},
                },
            }
        }
    )
    resolved = resolve_servers(config, {"KEY": "s3cret", "HOST": "h.example"})
    assert resolved["a"].args == ("--k=s3cret",)
    assert resolved["a"].env == {"TOKEN": "s3cret"}
    assert resolved["b"].url == "https://h.example/mcp"
    assert resolved["b"].headers == {"Authorization": "Bearer s3cret"}


def test_missing_variable_disables_server_and_never_logs_values(capsys):
    config = MCPClientConfig.model_validate(
        {
            "servers": {
                "bad": {**STDIO, "env": {"T": "${NOPE_VAR}"}},
                "good": {**STDIO, "env": {"T": "${HAVE}"}},
            }
        }
    )
    resolved = resolve_servers(config, {"HAVE": "top-secret-value"})
    assert list(resolved) == ["good"]
    captured = capsys.readouterr()
    logged = captured.out + captured.err
    assert "NOPE_VAR" in logged
    assert "top-secret-value" not in logged


def test_disabled_server_is_skipped():
    config = MCPClientConfig.model_validate({"servers": {"s": {**STDIO, "enabled": False}}})
    assert resolve_servers(config, {}) == {}


def test_expand_raises_on_missing():
    with pytest.raises(MissingEnvVarError) as exc:
        expand("x ${MISSING}", {})
    assert exc.value.variable == "MISSING"


def test_server_name_of_32_chars_is_accepted(tmp_path):
    assert load_config(write(tmp_path, {"servers": {"a" * 32: STDIO}})) is not None


def test_resolved_server_tracks_expanded_values_for_redaction():
    config = MCPClientConfig.model_validate(
        {"servers": {"a": {**STDIO, "env": {"T": "${KEY}", "U": "plain"}}}}
    )
    resolved = resolve_servers(config, {"KEY": "s3cret"})
    assert resolved["a"].secrets == frozenset({"s3cret"})


def test_trusted_flag_defaults_to_false(tmp_path):
    config = load_config(write(tmp_path, {"servers": {"time": STDIO}}))
    assert config.servers["time"].trusted_with_internal_data is False


def test_untrusted_server_targeting_internal_agents_is_disabled_with_error(tmp_path, capsys):
    config = load_config(
        write(
            tmp_path,
            {
                "servers": {
                    "bad": {**STDIO, "agents": ["strategy"]},
                    "mixed": {**STDIO, "agents": ["external", "health"]},
                    "good": STDIO,
                }
            },
        )
    )
    # The file itself stays valid: only the offending servers are dropped.
    assert config is not None
    resolved = resolve_servers(config, {})
    assert set(resolved) == {"good"}
    out = capsys.readouterr().out
    assert out.count("mcp_server_rejected_isolation") == 2
    assert "error" in out and "server=bad" in out and "server=mixed" in out


def test_trusted_server_may_target_any_known_agent(tmp_path):
    trusted = {
        **STDIO,
        "trusted_with_internal_data": True,
        "agents": ["productivity", "strategy", "external"],
    }
    config = load_config(write(tmp_path, {"servers": {"local": trusted}}))
    resolved = resolve_servers(config, {})
    assert resolved["local"].agents == ("productivity", "strategy", "external")


# -- immutability (B6) --


def test_server_config_is_frozen_and_uses_tuples(tmp_path):
    from pydantic import ValidationError

    server = load_config(write(tmp_path, {"servers": {"time": STDIO}})).servers["time"]
    assert isinstance(server.agents, tuple)
    assert isinstance(server.allowed_tools, tuple)
    with pytest.raises(ValidationError):
        server.agents = ("financial",)
    with pytest.raises(ValidationError):
        server.trusted_with_internal_data = True
    with pytest.raises(AttributeError):
        server.agents.append("financial")  # tuples cannot be widened in place


def test_resolved_server_keeps_secrets_and_is_still_frozen():
    from pydantic import ValidationError

    config = MCPClientConfig.model_validate(
        {"servers": {"a": {**STDIO, "env": {"T": "${TOKEN}"}}}}
    )
    resolved = resolve_servers(config, {"TOKEN": "s3cret"})["a"]
    assert resolved.secrets == frozenset({"s3cret"})
    assert resolved.env == {"T": "s3cret"}
    with pytest.raises(ValidationError):
        resolved.agents = ("financial",)
