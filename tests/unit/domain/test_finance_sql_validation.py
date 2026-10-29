import json

import pytest

from chief_of_staff.domain.services.finance_insights import (
    MAX_ROWS,
    FinanceInsightsService,
    UnsafeSQLError,
    validate_readonly_sql,
)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT created_at, updated_at FROM expenses ORDER BY created_at DESC",
        "WITH t AS (SELECT amount FROM expenses) SELECT SUM(amount) FROM t",
        "SELECT * FROM expenses WHERE description ILIKE '%do%'",
        "SELECT * FROM expenses WHERE description ILIKE '%copy%' OR description ILIKE '%update%'",
        "SELECT 'a;b' AS v",
        "SELECT amount FROM expenses -- delete everything; drop table x",
        "SELECT amount /* insert into foo */ FROM expenses",
        "sElEcT Amount FrOm Expenses",
        "SELECT 1 UNION SELECT 2",
        "SELECT category, SUM(amount) OVER (PARTITION BY category ORDER BY transaction_date) "
        "FROM bank_transactions",
        "SELECT DATE_TRUNC('month', transaction_date) AS m, ROUND(AVG(amount), 2), COUNT(*), "
        "COALESCE(MAX(amount), 0) FROM bank_transactions "
        "WHERE transaction_date >= NOW() - INTERVAL '90 days' AND status = 'approved' "
        "GROUP BY 1 ORDER BY 1 LIMIT 12",
        "SELECT EXTRACT(MONTH FROM transaction_date), TO_CHAR(transaction_date, 'YYYY-MM'), "
        "LOWER(merchant), ABS(amount), CASE WHEN amount > 10 THEN 1 ELSE 0 END "
        "FROM bank_transactions WHERE transaction_date >= CURRENT_DATE - INTERVAL '1 month'",
        "SELECT * FROM debts",
        "SELECT * FROM expenses e JOIN incomes i ON i.created_at = e.created_at",
        "SELECT COUNT(*) FROM bank_transactions",
        "SELECT ba.institution, ba.current_balance FROM bank_accounts ba",
        "WITH a AS (SELECT amount FROM expenses), b AS (SELECT amount FROM a) SELECT * FROM b",
        "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM r WHERE n < 3) "
        "SELECT * FROM r",
        "WITH outer_cte AS (WITH inner_cte AS (SELECT amount FROM expenses) "
        "SELECT amount FROM inner_cte) SELECT SUM(amount) FROM outer_cte",
        "SELECT * FROM (SELECT amount FROM expenses) s, (SELECT amount FROM incomes) t",
        "WITH m AS (SELECT DATE_TRUNC('month', transaction_date) AS month, category, "
        "SUM(amount) AS total FROM bank_transactions WHERE direction = 'debit' "
        "AND status = 'approved' GROUP BY 1, 2) "
        "SELECT month, category, total, "
        "ROUND(100.0 * total / SUM(total) OVER (PARTITION BY month), 1) AS pct "
        "FROM m ORDER BY month DESC, total DESC",
        "SELECT 1;",
        "SELECT d::date, COALESCE(SUM(e.amount),0) FROM generate_series("
        "date_trunc('month', now()) - interval '5 months', date_trunc('month', now()), "
        "interval '1 month') d LEFT JOIN expenses e "
        "ON date_trunc('month', e.created_at) = d GROUP BY 1 ORDER BY 1",
        "SELECT generate_series(1, 3)",
        "SELECT g FROM generate_series(1, 3) AS g",
    ],
)
def test_realistic_queries_are_accepted(sql):
    assert validate_readonly_sql(sql) == sql.rstrip(";")


def test_generate_series_cannot_smuggle_other_tables_or_functions():
    for sql in (
        "SELECT * FROM generate_series(1, (SELECT 3 FROM pg_roles))",
        "SELECT * FROM generate_series(1, (SELECT count(*) FROM users))",
        "SELECT * FROM generate_series(1, pg_sleep(1))",
        "SELECT * FROM pg_sleep(1)",
    ):
        with pytest.raises(UnsafeSQLError):
            validate_readonly_sql(sql)


def test_unanalyzable_query_fails_closed(monkeypatch):
    from chief_of_staff.domain.services import finance_insights

    def boom(_tree):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(finance_insights, "traverse_scope", boom)
    with pytest.raises(UnsafeSQLError, match="Could not analyze query"):
        validate_readonly_sql("SELECT amount FROM expenses")


def test_trailing_semicolon_is_stripped():
    assert validate_readonly_sql("SELECT 1;  ") == "SELECT 1"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT set_config('statement_timeout', '0', true)",
        "SELECT pg_sleep(10)",
        "SELECT current_setting('server_version')",
        "SELECT dblink('host=x', 'select 1')",
        "SELECT query_to_xml('select * from notes', true, true, '')",
        "SELECT lo_import('/etc/passwd')",
        "SELECT * FROM notes",
        "SELECT * FROM conversation_messages",
        "SELECT * FROM feature_flags",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM public.debts",
        "SELECT * FROM public.notes",
        # CTE scoping: a CTE is only visible inside its own query.
        "SELECT * FROM notes, (WITH notes AS (SELECT 1 AS x) SELECT * FROM notes) s",
        "SELECT (SELECT count(*) FROM notes) FROM (WITH notes AS (SELECT 1) SELECT 1) s",
        "WITH a AS (SELECT * FROM notes), notes AS (SELECT 1) SELECT * FROM a",
        "SELECT * FROM (WITH t AS (SELECT 1) SELECT * FROM t) a, "
        "(SELECT * FROM t) b",
        "WITH RECURSIVE pg_shadow AS (SELECT 1) SELECT * FROM pg_shadow",
        "WITH pg_authid AS (SELECT 1 AS x) SELECT * FROM pg_authid",
        "WITH expenses AS (SELECT 1) SELECT * FROM expenses",
        "WITH t AS (SELECT 1), t AS (SELECT 2) SELECT * FROM t",
        # Sensitive columns.
        "SELECT credentials_ref FROM bank_accounts",
        "SELECT ba.credentials_ref FROM bank_accounts ba",
        "SELECT raw_payload FROM bank_transactions",
        "SELECT raw_payload->>'x' FROM bank_transactions",
        "SELECT * FROM bank_accounts",
        "SELECT ba.* FROM bank_accounts ba",
        "SELECT t.* FROM bank_transactions t",
        "SELECT ba FROM bank_accounts ba",
        "SELECT to_jsonb(ba) FROM bank_accounts ba",
        "SELECT row_to_json(bank_accounts) FROM bank_accounts",
        # Session / server info.
        "SELECT current_user, version()",
        "SELECT session_user",
        "SELECT user",
        "SELECT current_database()",
        "SELECT current_schema()",
        "SELECT inet_server_addr()",
        "SELECT * FROM pg_catalog.pg_user",
        "SELECT * FROM pg_user",
        "SELECT (SELECT count(*) FROM notes) FROM expenses",
        "WITH x AS (DELETE FROM expenses RETURNING *) SELECT * FROM x",
        "SELECT * INTO new_table FROM expenses",
        "SELECT * FROM expenses FOR UPDATE",
        "SELECT * FROM expenses FOR SHARE",
        "SELECT 1; DROP TABLE x",
        "SELECT 1; SELECT 2",
        "DELETE FROM expenses",
        "drop table expenses",
        "INSERT INTO expenses VALUES (1)",
        "VACUUM",
        "COPY expenses TO '/tmp/x'",
        "SELECT FROM WHERE",
        "  ;  ",
    ],
)
def test_unsafe_queries_are_rejected(sql):
    with pytest.raises(UnsafeSQLError):
        validate_readonly_sql(sql)


class FakeResult:
    def __init__(self, n_rows: int) -> None:
        self._rows = [(i,) for i in range(n_rows)]
        self.fetchmany_size: int | None = None

    def keys(self):
        return ["n"]

    def fetchmany(self, size):
        self.fetchmany_size = size
        return self._rows[:size]


class FakeSession:
    def __init__(self, result: FakeResult) -> None:
        self.statements: list[str] = []
        self._result = result

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def begin(self):
        return self

    async def execute(self, statement):
        self.statements.append(str(statement))
        return self._result


class FakeLLMResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeLLM:
    def __init__(self, sql: str) -> None:
        self._sql = sql
        self.calls = 0

    async def generate(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return FakeLLMResponse(json.dumps({"sql": self._sql, "explanation": "x"}))
        return FakeLLMResponse("answer")


async def test_ask_runs_read_only_first_and_caps_rows():
    result = FakeResult(MAX_ROWS + 100)
    session = FakeSession(result)
    service = FinanceInsightsService(session_factory=lambda: session, llm=FakeLLM("SELECT 1"))
    service._role_verified = True  # role check is covered in test_finance_role_guard.py

    out = await service.ask("how much?")

    assert session.statements[0] == "SET TRANSACTION READ ONLY"
    assert "statement_timeout" in session.statements[1]
    assert session.statements[2] == "SELECT 1"
    assert result.fetchmany_size == MAX_ROWS
    assert out["row_count"] == MAX_ROWS


async def test_ask_rejects_unsafe_sql_without_touching_the_database():
    def factory():
        raise AssertionError("database must not be used")

    service = FinanceInsightsService(
        session_factory=factory, llm=FakeLLM("SELECT pg_read_file('/etc/passwd')")
    )
    service._role_verified = True
    out = await service.ask("x")
    assert out["answer"] is None
    assert "pg_read_file" not in out["error"]


async def test_ask_does_not_leak_exception_text(monkeypatch):
    class Boom(FakeSession):
        async def execute(self, statement):
            raise RuntimeError("secret connection string")

    service = FinanceInsightsService(
        session_factory=lambda: Boom(FakeResult(0)), llm=FakeLLM("SELECT 1")
    )
    service._role_verified = True
    out = await service.ask("x")
    assert out["error"] == "Query failed"
    assert "secret" not in str(out)

