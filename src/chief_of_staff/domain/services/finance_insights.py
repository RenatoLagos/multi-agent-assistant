"""Finance Insights Agent — answers natural language questions about spending."""
from __future__ import annotations

import json
from typing import Any

import sqlglot
import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

logger = structlog.get_logger()

FINANCE_DISABLED_MESSAGE = (
    "Finance questions are disabled until the read-only finance database role is configured "
    "(see README: Finance Query Role)."
)
QUERY_TIMEOUT = "5s"
MAX_ROWS = 500

# Tables described in INSIGHTS_SYSTEM; the only ones generated SQL may read.
ALLOWED_TABLES = frozenset(
    {
        "bank_transactions",
        "expenses",
        "incomes",
        "debts",
        "budget_targets",
        "bank_accounts",
    }
)
# Functions sqlglot does not model (parsed as Anonymous) that are safe to call.
ALLOWED_ANONYMOUS_FUNCTIONS = frozenset({"date_part", "greatest", "least", "nullif"})
# Tables holding sensitive columns: stars and whole-row references are rejected on them.
SENSITIVE_TABLES = frozenset({"bank_accounts", "bank_transactions"})
SENSITIVE_COLUMNS = frozenset({"credentials_ref", "raw_payload"})
# Bare identifiers PostgreSQL treats as session-info functions (parsed as columns by sqlglot).
SESSION_KEYWORDS = frozenset(
    {"user", "current_user", "session_user", "current_role", "current_catalog", "current_schema"}
)
# Session/server-info functions, rejected by lowercase function name.
DENIED_FUNCTION_NAMES = frozenset(
    {
        "current_user",
        "session_user",
        "user",
        "current_role",
        "version",
        "current_version",
        "current_database",
        "current_catalog",
        "current_schema",
        "current_schemas",
        "inet_server_addr",
        "inet_server_port",
        "inet_client_addr",
        "inet_client_port",
    }
)
# Defense in depth: names rejected even if sqlglot happens to give them a type.
DENIED_FUNCTION_PREFIXES = (
    "pg_",
    "lo_",
    "dblink",
    "query_to_xml",
    "table_to_xml",
    "cursor_to_xml",
    "database_to_xml",
    "schema_to_xml",
    "xpath",
    "set_config",
    "current_setting",
    "txid_",
    "nextval",
    "setval",
    "currval",
)
_FORBIDDEN_NODES = (
    exp.DML,
    exp.DDL,
    exp.Command,
    exp.Into,
    exp.Lock,
    exp.Set,
    exp.Copy,
    exp.Transaction,
    exp.Grant,
    exp.Use,
    exp.Execute,
)


class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a single read-only query over allowed tables."""


def validate_readonly_sql(sql: str) -> str:
    """Validate that ``sql`` is one read-only query over the allowed finance tables.

    The statement is parsed (PostgreSQL dialect) and the AST is checked, so keywords inside
    string literals or comments are harmless. Rules: exactly one statement, root is a query
    (SELECT / UNION / INTERSECT / EXCEPT, CTEs allowed), no DML/DDL/commands anywhere (including
    data-modifying CTEs), no SELECT INTO, no locking clauses, only allowlisted tables (CTE
    names count as references) and no unknown or dangerous functions.

    Returns the stripped statement. Callers must still execute it in a read-only transaction.
    """
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        raise UnsafeSQLError("Empty query")
    try:
        statements = [s for s in sqlglot.parse(stripped, dialect="postgres") if s is not None]
    except sqlglot.errors.SqlglotError as exc:
        raise UnsafeSQLError("Could not parse query") from exc
    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeSQLError("Only read queries are allowed")

    _check_nodes(tree)
    _check_ctes(tree)
    _check_tables(tree)
    return stripped


def _check_ctes(tree: exp.Expression) -> None:
    """CTE names must be unique and must not shadow real tables or catalog views."""
    seen: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        name = cte.alias_or_name.lower()
        if name in seen:
            raise UnsafeSQLError(f"Duplicate CTE name: {name}")
        seen.add(name)
        if name in ALLOWED_TABLES or name.startswith("pg_") or name == "information_schema":
            raise UnsafeSQLError(f"CTE name not allowed: {name}")


def _scopes(tree: exp.Expression) -> list[Scope]:
    try:
        return list(traverse_scope(tree))
    except Exception as exc:  # sqlglot can raise non-SqlglotError on odd ASTs; fail closed
        raise UnsafeSQLError("Could not analyze query") from exc


def _check_tables(tree: exp.Expression) -> None:
    """Resolve every table reference with sqlglot's scope rules; reject anything unresolved.

    A name resolves either to a CTE visible from that scope (a ``Scope`` source) or to a real
    table, which must be allowlisted and unqualified. Name-based CTE collection is not enough:
    a CTE is only visible inside its own query.
    """
    scopes = _scopes(tree)
    covered: set[int] = set()
    sensitive_aliases: set[str] = set()
    for scope in scopes:
        for table in scope.tables:
            covered.add(id(table))
            if table.args.get("db") or table.args.get("catalog"):
                raise UnsafeSQLError(f"Schema-qualified table not allowed: {table.sql()}")
            if isinstance(table.this, exp.ExplodingGenerateSeries):
                # generate_series(...) in FROM: its arguments are still vetted by
                # _check_nodes and, for subqueries, by their own scopes.
                continue
            if not isinstance(table.this, exp.Identifier):
                raise UnsafeSQLError(f"Table expression not allowed: {table.sql()[:60]}")
            key = table.alias_or_name
            source = scope.sources.get(key)
            if isinstance(source, Scope):
                continue  # CTE visible at this point
            if source is not table:
                raise UnsafeSQLError(f"Could not resolve table: {table.name}")
            if table.name.lower() not in ALLOWED_TABLES:
                raise UnsafeSQLError(f"Table not allowed: {table.name.lower()}")
            if table.name.lower() in SENSITIVE_TABLES:
                sensitive_aliases.add(key.lower())
    for table in tree.find_all(exp.Table):
        if id(table) not in covered:
            raise UnsafeSQLError(f"Could not resolve table: {table.name}")
    _check_sensitive_columns(tree, scopes, sensitive_aliases)


def _check_sensitive_columns(
    tree: exp.Expression, scopes: list[Scope], sensitive_aliases: set[str]
) -> None:
    for node in tree.walk():
        if isinstance(node, exp.Identifier) and node.name.lower() in SENSITIVE_COLUMNS:
            raise UnsafeSQLError(f"Column not allowed: {node.name.lower()}")
        if isinstance(node, exp.Column) and not node.table:
            name = node.name.lower()
            if name in sensitive_aliases:
                raise UnsafeSQLError(f"Whole-row reference not allowed: {name}")
            if name in SESSION_KEYWORDS:
                raise UnsafeSQLError(f"Session information not allowed: {name}")
    for scope in scopes:
        touches_sensitive = any(
            isinstance(src, exp.Table) and src.name.lower() in SENSITIVE_TABLES
            for src in scope.sources.values()
        )
        if not touches_sensitive:
            continue
        for star in scope.expression.find_all(exp.Star):
            # Only stars belonging to this scope's own SELECT; COUNT(*) is harmless.
            if star.find_ancestor(exp.Select) is scope.expression and not isinstance(
                star.parent, exp.Count
            ):
                raise UnsafeSQLError("SELECT * is not allowed on tables with sensitive columns")


def _check_nodes(tree: exp.Expression) -> None:
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise UnsafeSQLError(f"Forbidden operation: {type(node).__name__}")
        if isinstance(node, exp.Anonymous):
            fname = node.name.lower()
            if fname not in ALLOWED_ANONYMOUS_FUNCTIONS:
                raise UnsafeSQLError(f"Function not allowed: {fname}")
        elif isinstance(node, exp.Func):
            names = {node.sql_name().lower(), type(node).__name__.lower()}
            if any(n.startswith(DENIED_FUNCTION_PREFIXES) for n in names) or (
                names & DENIED_FUNCTION_NAMES
            ):
                raise UnsafeSQLError(f"Function not allowed: {node.sql_name().lower()}")


INSIGHTS_SYSTEM = """\
You are a financial insights assistant. The user will ask questions about their personal finances.

You have access to these PostgreSQL tables:

bank_transactions (approved bank activity):
  id UUID, account_id UUID, amount NUMERIC(14,2), currency VARCHAR(10),
  description TEXT, merchant VARCHAR(200), transaction_date TIMESTAMPTZ,
  direction VARCHAR(10) -- 'debit' (expense) or 'credit' (income),
  category VARCHAR(50), status VARCHAR(20)

expenses (materialized from approved debits):
  id UUID, amount NUMERIC(12,2), currency VARCHAR(10),
  expense_category VARCHAR(50), description VARCHAR(500), created_at TIMESTAMPTZ

incomes (materialized from approved credits):
  id UUID, amount NUMERIC(12,2), currency VARCHAR(10),
  income_category VARCHAR(50), description VARCHAR(500), source VARCHAR(200),
  received_at TIMESTAMPTZ, created_at TIMESTAMPTZ

debts:
  id UUID, creditor VARCHAR(200), description TEXT,
  total_amount NUMERIC(14,2), remaining_amount NUMERIC(14,2),
  currency VARCHAR(10), monthly_payment NUMERIC(12,2), due_day INT,
  status VARCHAR(20), paid_at TIMESTAMPTZ

budget_targets:
  id UUID, category VARCHAR(50), monthly_limit NUMERIC(14,2), currency VARCHAR(10)

bank_accounts:
  id UUID, provider VARCHAR(30), institution VARCHAR(100),
  account_name VARCHAR(200), currency VARCHAR(10), current_balance NUMERIC(14,2)

IMPORTANT RULES:
1. For monthly analysis, use bank_transactions.transaction_date (the real date from the bank).
2. For approved transactions use status='approved'. Pending are status='pending_review'.
3. Amounts are always positive in the DB. Direction indicates debit (expense) or credit (income).
4. Currency is mostly CLP (Chilean pesos, no decimals needed) and EUR.
5. Answer in the same language the user asks in.
6. Be concise — numbers, percentages, comparisons. No essays.
7. If the question is ambiguous, make reasonable assumptions and state them.

Respond with a JSON object:
{"sql": "SELECT ...", "explanation": "brief explanation of what the query does"}

The system will execute your SQL (read-only), give you the results, and you'll produce the final answer.
"""

ANSWER_SYSTEM = """\
You are a financial insights assistant. Given SQL query results about the user's personal finances, provide a clear, concise answer. Use numbers, percentages, and comparisons. Format currency amounts properly (CLP with no decimals, EUR with 2 decimals). Answer in the same language the user asked in. Be direct — no preamble.
"""


class FinanceInsightsService:
    """Answers natural language questions about the user's finances using SQL + LLM."""

    def __init__(
        self,
        session_factory: async_sessionmaker | None,
        llm: Any,
        deep_llm: Any | None = None,
    ) -> None:
        # None means the least-privilege role is not configured: the service stays disabled.
        self._sf = session_factory
        self._llm = llm
        self._deep_llm = deep_llm or llm
        self._role_verified = False

    @staticmethod
    def _disabled_response() -> dict:
        return {"answer": FINANCE_DISABLED_MESSAGE, "sql": None, "row_count": 0}

    async def _role_is_safe(self) -> bool:
        """Fail closed unless the connected role is verifiably not a superuser.

        Only a success is cached; failures are retried on the next call.
        """
        if self._role_verified:
            return True
        try:
            async with self._sf() as session, session.begin():
                result = await session.execute(
                    text("SELECT rolsuper FROM pg_roles WHERE rolname = current_user")
                )
                row = result.first()
        except Exception:
            logger.exception("finance_role_check_failed")
            return False
        if row is None:
            logger.error("finance_role_check_failed", reason="role not found")
            return False
        if row[0]:
            logger.error(
                "finance_query_role_is_superuser",
                hint="FINANCE_QUERY_DATABASE_URL must use a non-superuser role",
            )
            return False
        self._role_verified = True
        return True

    async def ask(self, question: str, deep: bool = False) -> dict:
        """Process a natural language finance question. Returns {answer, sql, rows}.

        When deep=True, uses the deep LLM (gpt-5.4) for richer analysis
        and actionable recommendations. Default uses gpt-4o for fast answers.
        """
        if self._sf is None or not await self._role_is_safe():
            return self._disabled_response()

        llm = self._deep_llm if deep else self._llm

        # Step 1: Ask LLM to generate SQL
        try:
            sql_response = await llm.generate(
                prompt=f"User question: {question}",
                system=INSIGHTS_SYSTEM,
                max_tokens=2000 if deep else 500,
                temperature=0.0,
            )
            content = sql_response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            parsed = json.loads(content)
            sql = parsed.get("sql", "")
            explanation = parsed.get("explanation", "")
        except Exception:
            logger.exception("insights_sql_generation_failed")
            return {"error": "Failed to understand the question", "answer": None}

        if not sql:
            return {"error": "Could not generate a query", "answer": None}

        # Safety: single read-only statement only
        try:
            sql = validate_readonly_sql(sql)
        except UnsafeSQLError as e:
            logger.warning("insights_sql_rejected", reason=str(e), sql=sql)
            return {"error": "Query rejected by safety checks", "answer": None}

        # Step 2: Execute SQL in a read-only transaction with a timeout
        try:
            async with self._sf() as session, session.begin():
                await session.execute(text("SET TRANSACTION READ ONLY"))
                await session.execute(text(f"SET LOCAL statement_timeout = '{QUERY_TIMEOUT}'"))
                result = await session.execute(text(sql))
                columns = list(result.keys())
                rows = [dict(zip(columns, row, strict=True)) for row in result.fetchmany(MAX_ROWS)]
        except Exception:
            logger.exception("insights_sql_execution_failed", sql=sql)
            return {"error": "Query failed", "sql": sql, "answer": None}

        # Step 3: Ask LLM to interpret results
        try:
            # Serialize Decimal/datetime for JSON
            def serialize(obj: Any) -> Any:
                if hasattr(obj, "__float__"):
                    return float(obj)
                if hasattr(obj, "isoformat"):
                    return obj.isoformat()
                return str(obj)

            rows_str = json.dumps(rows[:50], default=serialize, indent=2)
            answer_prompt = (
                f"User question: {question}\n\n"
                f"SQL executed: {sql}\n"
                f"Explanation: {explanation}\n\n"
                f"Results ({len(rows)} rows, showing first 50):\n{rows_str}"
            )
            answer_response = await llm.generate(
                prompt=answer_prompt,
                system=ANSWER_SYSTEM,
                max_tokens=2000 if deep else 500,
                temperature=0.0,
            )
            answer = answer_response.content.strip()
        except Exception:
            logger.exception("insights_answer_failed")
            answer = f"Query returned {len(rows)} rows but I couldn't interpret them."

        return {
            "answer": answer,
            "sql": sql,
            "row_count": len(rows),
        }
