from unittest.mock import MagicMock

from chief_of_staff.domain.services.agents.base import Tool
from chief_of_staff.domain.services.agents.orchestrator_v2 import MultiAgentOrchestrator
from chief_of_staff.domain.services.agents.specialists import UNTRUSTED_TOOLS_LINE


async def _noop(**_):
    return ""


def ext(name: str) -> Tool:
    return Tool(name=name, description="d", parameters={"type": "object", "properties": {}},
                handler=_noop)


def build(external=None) -> MultiAgentOrchestrator:
    # The OpenAI client is only constructed, never called.
    return MultiAgentOrchestrator(
        openai_api_key="sk-test", session_factory=MagicMock(), external_tools=external
    )


def test_without_external_tools_behavior_is_unchanged():
    agents = build()._agents
    for agent in agents.values():
        assert UNTRUSTED_TOOLS_LINE not in agent.system_prompt
        assert not any("__" in t.name for t in agent.tools)


def test_external_tools_reach_only_the_configured_agents():
    agents = build({"productivity": [ext("srv__a")], "strategy": [ext("srv__a")]})._agents
    names = {n: {t.name for t in a.tools} for n, a in agents.items()}
    assert "srv__a" in names["productivity"]
    assert "srv__a" in names["strategy"]
    assert "srv__a" not in names["financial"]
    assert "srv__a" not in names["health"]


def test_untrusted_line_only_on_agents_with_external_tools():
    agents = build({"health": [ext("srv__a")]})._agents
    assert UNTRUSTED_TOOLS_LINE in agents["health"].system_prompt
    for name in ("financial", "productivity", "strategy"):
        assert UNTRUSTED_TOOLS_LINE not in agents[name].system_prompt


def test_empty_list_counts_as_no_external_tools():
    agents = build({"health": []})._agents
    assert UNTRUSTED_TOOLS_LINE not in agents["health"].system_prompt


def test_handoffs_are_untouched():
    agents = build({"strategy": [ext("srv__a")]})._agents
    assert agents["strategy"].available_handoffs == ["financial", "productivity", "health"]


def test_external_tool_colliding_with_internal_name_is_skipped():
    from chief_of_staff.domain.services.agents.tools import build_tools

    internal = next(iter(build_tools(MagicMock())))
    agents = build({"health": [ext(internal), ext("srv__ok")]})._agents
    health_tools = [t for t in agents["health"].tools]
    assert [t.name for t in health_tools].count(internal) <= 1
    assert "srv__ok" in {t.name for t in health_tools}
    # the internal handler is never shadowed by the external one
    shadow = [t for t in health_tools if t.name == internal]
    assert all(t.description != "d" for t in shadow)
