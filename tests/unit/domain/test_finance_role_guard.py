from chief_of_staff.domain.services.finance_insights import (
    FINANCE_DISABLED_MESSAGE,
    FinanceInsightsService,
)


class FakeLLMResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, **kwargs):
        self.calls += 1
        if self.calls % 2 == 1:
            return FakeLLMResponse('{"sql": "SELECT 1", "explanation": "x"}')
        return FakeLLMResponse("answer")


class Result:
    def __init__(self, rows):
        self._rows = rows

    def first(self):
        return self._rows[0] if self._rows else None

    def keys(self):
        return ["v"]

    def fetchmany(self, n):
        return self._rows[:n]


class Session:
    def __init__(self, factory):
        self.factory = factory

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def begin(self):
        return self

    async def execute(self, statement):
        sql = str(statement)
        self.factory.statements.append(sql)
        if "rolsuper" in sql:
            outcome = self.factory.role_outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return Result([(outcome,)])
        return Result([(1,)])


class Factory:
    def __init__(self, role_outcomes):
        self.role_outcomes = list(role_outcomes)
        self.statements: list[str] = []

    def __call__(self):
        return Session(self)

    @property
    def role_checks(self):
        return sum("rolsuper" in s for s in self.statements)


async def test_not_configured_makes_no_llm_or_db_calls():
    llm = FakeLLM()
    service = FinanceInsightsService(session_factory=None, llm=llm)

    out = await service.ask("how much?")

    assert out["answer"] == FINANCE_DISABLED_MESSAGE
    assert out["sql"] is None
    assert llm.calls == 0


async def test_superuser_role_is_refused_without_running_llm_sql():
    factory = Factory([True])
    llm = FakeLLM()
    service = FinanceInsightsService(session_factory=factory, llm=llm)

    out = await service.ask("how much?")

    assert out["answer"] == FINANCE_DISABLED_MESSAGE
    assert llm.calls == 0
    assert factory.statements and all("rolsuper" in s for s in factory.statements)


async def test_non_superuser_proceeds_and_check_is_cached():
    factory = Factory([False])
    llm = FakeLLM()
    service = FinanceInsightsService(session_factory=factory, llm=llm)

    first = await service.ask("how much?")
    second = await service.ask("again?")

    assert first["answer"] == "answer"
    assert first["sql"] == "SELECT 1"
    assert second["sql"] == "SELECT 1"
    assert factory.role_checks == 1
    assert any(s == "SELECT 1" for s in factory.statements)


async def test_check_failure_is_refused_and_retried_on_next_call():
    factory = Factory([ConnectionError("db down"), False])
    llm = FakeLLM()
    service = FinanceInsightsService(session_factory=factory, llm=llm)

    first = await service.ask("how much?")
    assert first["answer"] == FINANCE_DISABLED_MESSAGE
    assert llm.calls == 0

    second = await service.ask("how much?")
    assert second["sql"] == "SELECT 1"
    assert factory.role_checks == 2
