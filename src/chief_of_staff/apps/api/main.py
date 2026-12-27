from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from chief_of_staff.apps.api.auth import AuthMiddleware, is_loopback_host
from chief_of_staff.apps.api.routes.banking import router as banking_router
from chief_of_staff.apps.api.routes.chat import router as chat_router
from chief_of_staff.apps.api.routes.health import router as health_router
from chief_of_staff.apps.api.routes.conversations import router as conversations_router
from chief_of_staff.apps.api.routes.expenses import router as expenses_router
from chief_of_staff.apps.api.routes.finance import router as finance_router
from chief_of_staff.apps.api.routes.flags import router as flags_router
from chief_of_staff.apps.api.routes.fitness import router as fitness_router
from chief_of_staff.apps.api.routes.ideas import router as ideas_router
from chief_of_staff.apps.api.routes.notes import router as notes_router
from chief_of_staff.apps.api.routes.planner import router as planner_router
from chief_of_staff.apps.api.routes.projects import router as projects_router
from chief_of_staff.apps.api.routes.reviews import router as reviews_router
from chief_of_staff.apps.api.routes.tasks import router as tasks_router
from chief_of_staff.apps.api.security_headers import DOCS_PATHS, SecurityHeadersMiddleware
from chief_of_staff.apps.container import build_container
from chief_of_staff.settings import MIN_API_KEY_LENGTH, Settings

logger = structlog.get_logger()

STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        # Same task as container.aclose() in the finally below: MCP client contexts need it.
        container = await build_container(settings, with_mcp_clients=True)
        import asyncio

        sync_task = daily_task = None
        try:
            for name in (
                "engine", "session_factory", "audio_store", "transcriber", "tts", "classifier",
                "orchestrator", "unified_chat", "embeddings", "settings", "finance_insights",
                "multi_agent", "bank_sync", "gcal", "gmail_client",
            ):
                setattr(app.state, name, getattr(container, name))

            # Background auto-sync: sync all bank-connected accounts every 4 hours
            from sqlalchemy import select as sa_select
            from chief_of_staff.infra.database.orm import BankAccountRow
            from chief_of_staff.infra.database.repositories.unit_of_work import SQLAlchemyUnitOfWork

            from chief_of_staff.apps.api.routes.flags import is_enabled

            async def auto_sync_loop():
                INTERVAL = 4 * 60 * 60  # 4 hours
                await asyncio.sleep(60)  # initial delay: let the app fully start
                while True:
                    try:
                        if not await is_enabled(app.state.session_factory, "finance_enabled", default=True):
                            logger.debug("auto_sync_skipped_finance_disabled")
                            await asyncio.sleep(INTERVAL)
                            continue
                        uow = SQLAlchemyUnitOfWork(app.state.session_factory)
                        async with uow:
                            rows = (await uow._session.execute(
                                sa_select(BankAccountRow).where(
                                    BankAccountRow.status == "active",
                                    BankAccountRow.provider != "csv",
                                )
                            )).scalars().all()
                        for acc in rows:
                            try:
                                result = await app.state.bank_sync.sync_account(acc.id)
                                logger.info("auto_sync_done", account_id=str(acc.id), institution=acc.institution, **result)
                            except Exception:
                                logger.exception("auto_sync_account_failed", account_id=str(acc.id))
                    except Exception:
                        logger.exception("auto_sync_loop_failed")
                    await asyncio.sleep(INTERVAL)

            sync_task = asyncio.create_task(auto_sync_loop())

            # Daily scheduled tasks (runs once per day at 21:00 UTC)
            from chief_of_staff.domain.services.daily_tasks import DailyScheduler
            from chief_of_staff.domain.services.notifications import notification_manager
            daily = DailyScheduler(run_hour=21)

            # Task: Nightly bank sync
            async def nightly_bank_sync():
                uow = SQLAlchemyUnitOfWork(app.state.session_factory)
                async with uow:
                    rows = (await uow._session.execute(
                        sa_select(BankAccountRow).where(BankAccountRow.status == "active", BankAccountRow.provider != "csv")
                    )).scalars().all()
                for acc in rows:
                    try:
                        result = await app.state.bank_sync.sync_account(acc.id)
                        logger.info("nightly_sync_done", account_id=str(acc.id), **result)
                    except Exception:
                        logger.exception("nightly_sync_failed", account_id=str(acc.id))

            # Task: Notify unapproved expenses
            async def notify_pending_expenses():
                from chief_of_staff.infra.database.orm import BankTransactionRow
                from sqlalchemy import func as sa_func
                uow = SQLAlchemyUnitOfWork(app.state.session_factory)
                async with uow:
                    count = (await uow._session.execute(
                        sa_select(sa_func.count()).select_from(BankTransactionRow).where(
                            BankTransactionRow.status == "pending_review"
                        )
                    )).scalar() or 0
                if count > 0:
                    await notification_manager.broadcast({
                        "type": "notification",
                        "level": "reminder",
                        "title": f"{count} unapproved transaction{'s' if count != 1 else ''}",
                        "message": "Review and approve your pending expenses in Finance.",
                    })
                    logger.info("pending_expenses_notification", count=count)

            daily.register("bank_sync", nightly_bank_sync)
            daily.register("pending_expenses", notify_pending_expenses)
            app.state.daily_scheduler = daily
            daily_task = asyncio.create_task(daily.run_loop())

            logger.info("app_started", api_port=settings.api_port, auto_sync="enabled_4h", daily_tasks=list(daily._tasks.keys()))
            yield
        finally:
            # Also runs when startup fails midway, so MCP clients and DB engines never leak.
            background = [t for t in (daily_task, sync_task) if t is not None]
            for task in background:
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            await container.aclose()
        logger.info("app_stopped")

    app = FastAPI(
        title="Chief of Staff",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.api_docs_enabled else None,
        redoc_url="/redoc" if settings.api_docs_enabled else None,
        openapi_url="/openapi.json" if settings.api_docs_enabled else None,
    )
    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(banking_router)
    app.include_router(conversations_router)
    app.include_router(notes_router)
    app.include_router(tasks_router)
    app.include_router(expenses_router)
    app.include_router(finance_router)
    app.include_router(fitness_router)
    app.include_router(ideas_router)
    app.include_router(planner_router)
    app.include_router(projects_router)
    app.include_router(reviews_router)
    app.include_router(flags_router)
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    # Added last so it is the outermost layer: wraps every route and the static mount.
    app.add_middleware(
        AuthMiddleware,
        api_key=settings.api_key.get_secret_value() if settings.api_key else None,
        tailscale_logins=settings.auth_tailscale_logins,
        allowed_origins=settings.auth_allowed_origins,
        trust_tailscale_identity=is_loopback_host(settings.api_host),
    )
    # Outermost of all: even 401/403 answers and static files get the security headers.
    app.add_middleware(
        SecurityHeadersMiddleware,
        docs_paths=DOCS_PATHS if settings.api_docs_enabled else frozenset(),
    )
    _log_auth_mode(settings)
    return app


def _log_auth_mode(settings: Settings) -> None:
    if settings.api_key_problem:
        logger.error(
            "auth_api_key_rejected",
            reason=settings.api_key_problem,
            hint=f"COS_API_KEY must be ASCII and at least {MIN_API_KEY_LENGTH} characters; "
            "generate one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\"",
        )
    has_key = settings.api_key is not None
    logins = len([x for x in settings.auth_tailscale_logins if x.strip()])
    if not is_loopback_host(settings.api_host):
        # Without `tailscale serve` in front, anyone who can reach the port can forge the header.
        logger.error(
            "auth_tailscale_header_disabled",
            reason="api_host_not_loopback",
            hint="Tailscale header auth is disabled because API_HOST is not a loopback address; "
            "set API_HOST=127.0.0.1 and expose the API with `tailscale serve` "
            "(bearer API key auth still works)",
        )
        logins = 0
    if not has_key and logins == 0:
        logger.error(
            "auth_not_configured",
            hint="every route except /health will return 401; "
            "set COS_API_KEY and/or AUTH_TAILSCALE_LOGINS",
        )
    else:
        logger.info(
            "auth_configured",
            api_key=has_key,
            tailscale_logins=logins,
            extra_origins=len(settings.auth_allowed_origins),
        )
