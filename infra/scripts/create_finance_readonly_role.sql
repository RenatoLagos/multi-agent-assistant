-- Least-privilege role for the finance text-to-SQL service (required for finance questions).
--
-- The password is passed as a psql variable so it never lands in this tracked file.
-- Re-runnable: the role is only created if missing, and the password is (re)set on every run.
-- Run as a superuser, connected to the application database:
--   psql -U chief -d chief_of_staff -v finance_password="$FINANCE_PW" \
--     -f infra/scripts/create_finance_readonly_role.sql
-- Then set in .env:
--   FINANCE_QUERY_DATABASE_URL=postgresql+asyncpg://finance_readonly:<password>@localhost:5432/chief_of_staff

\set ON_ERROR_STOP on

\if :{?finance_password}
\else
    \echo 'ERROR: pass the role password with -v finance_password=...'
    \quit
\endif

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'finance_readonly') THEN
        CREATE ROLE finance_readonly
            LOGIN
            NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
    END IF;
END
$$;

ALTER ROLE finance_readonly PASSWORD :'finance_password';

DO $$
BEGIN
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO finance_readonly', current_database());
END
$$;

GRANT USAGE ON SCHEMA public TO finance_readonly;

-- SELECT only, and only on the tables the finance insights prompt exposes.
GRANT SELECT ON TABLE
    expenses,
    incomes,
    debts,
    budget_targets
TO finance_readonly;

-- Column-level grants: credentials_ref (bank_accounts) and raw_payload (bank_transactions)
-- are deliberately excluded.
GRANT SELECT (
    id, provider, external_id, institution, account_name, account_type,
    currency, current_balance, status, last_synced_at, created_at
) ON TABLE bank_accounts TO finance_readonly;

GRANT SELECT (
    id, account_id, external_id, amount, currency, description, merchant,
    transaction_date, direction, category, expense_id, income_id, status, created_at
) ON TABLE bank_transactions TO finance_readonly;

ALTER ROLE finance_readonly SET statement_timeout = '5s';
ALTER ROLE finance_readonly SET idle_in_transaction_session_timeout = '10s';
ALTER ROLE finance_readonly SET default_transaction_read_only = on;
