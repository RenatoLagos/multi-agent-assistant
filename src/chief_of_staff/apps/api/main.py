from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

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
from chief_of_staff.apps.container import build_container
from chief_of_staff.settings import Settings

logger = structlog.get_logger()

STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        container = await build_container(settings)
        for name in (
            "engine", "session_factory", "audio_store", "transcriber", "tts", "classifier",
            "orchestrator", "unified_chat", "embeddings", "settings", "finance_insights",
            "multi_agent", "bank_sync", "gcal", "gmail_client",
        ):
            setattr(app.state, name, getattr(container, name))

        # Background auto-sync: sync all bank-connected accounts every 4 hours
        import asyncio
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
        try:
            yield
        finally:
            background = (daily_task, sync_task)
            for task in background:
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            await container.aclose()
            logger.info("app_stopped")

    app = FastAPI(
        title="Chief of Staff",
        version="0.1.0",
        lifespan=lifespan,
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
    return app
