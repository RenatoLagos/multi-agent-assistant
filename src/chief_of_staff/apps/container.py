"""Composition root: builds every long-lived service shared by the app entrypoints.

Both the FastAPI app and the MCP server build their dependencies here so wiring lives in
one place. Background loops (bank auto-sync, daily scheduler) are NOT part of the container;
they belong to the FastAPI lifespan.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import structlog

from chief_of_staff.domain.services.agents.orchestrator_v2 import MultiAgentOrchestrator
from chief_of_staff.domain.services.bank_sync import BankSyncService
from chief_of_staff.domain.services.classifier import ClassifierService
from chief_of_staff.domain.services.finance_insights import FinanceInsightsService
from chief_of_staff.domain.services.orchestrator import OrchestratorService
from chief_of_staff.domain.services.unified_chat import UnifiedChatService
from chief_of_staff.infra.database.engine import build_engine, build_session_factory
from chief_of_staff.infra.llm.anthropic import AnthropicClassifier, AnthropicLLM
from chief_of_staff.infra.llm.fallback import FallbackLLM
from chief_of_staff.infra.llm.openai_chat import OpenAIClassifier, OpenAILLM
from chief_of_staff.infra.llm.openai_embeddings import OpenAIEmbeddings
from chief_of_staff.infra.mcp.client import MCPClientManager
from chief_of_staff.infra.mcp.config import KNOWN_AGENTS
from chief_of_staff.infra.storage.filesystem import LocalAudioStore

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

    from chief_of_staff.domain.services.agents.base import Tool
    from chief_of_staff.settings import Settings

logger = structlog.get_logger()


@dataclass
class Container:
    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker
    audio_store: LocalAudioStore
    classifier: ClassifierService
    orchestrator: OrchestratorService
    unified_chat: UnifiedChatService
    embeddings: OpenAIEmbeddings
    finance_insights: FinanceInsightsService
    multi_agent: MultiAgentOrchestrator
    bank_sync: BankSyncService
    gcal: Any | None
    gmail_client: Any | None
    finance_engine: AsyncEngine | None = None
    # Audio components are only built when requested (local Whisper loads a model).
    transcriber: Any | None = None
    tts: Any | None = None
    mcp_clients: MCPClientManager | None = None

    async def aclose(self) -> None:
        """Release external resources (MCP clients, Gmail HTTP client, DB engines).

        Each step is independent: a failure is logged and never skips the others.
        """
        steps: list[tuple[str, Any]] = []
        if self.mcp_clients is not None:
            steps.append(("mcp_clients", self.mcp_clients.aclose))
        if self.gmail_client:
            steps.append(("gmail_client", self.gmail_client.close))
        if self.finance_engine is not None:
            steps.append(("finance_engine", self.finance_engine.dispose))
        steps.append(("engine", self.engine.dispose))
        for name, close in steps:
            try:
                await close()
            except Exception:
                logger.exception("container_close_failed", resource=name)


async def build_container(
    settings: Settings, *, with_audio: bool = True, with_mcp_clients: bool = False
) -> Container:
    """Build the shared services.

    ``with_mcp_clients`` starts connections to external MCP servers (``MCP_CLIENT_CONFIG``).
    MCP client contexts are bound to the task that opened them, so the caller must run
    ``build_container`` and ``Container.aclose`` in the same task.
    """
    mcp_clients: MCPClientManager | None = None
    external_tools: dict[str, list[Tool]] = {}
    if with_mcp_clients and settings.mcp_client_config is not None:
        mcp_clients = MCPClientManager.from_config_file(settings.mcp_client_config)
    if mcp_clients is None:
        return await _assemble(settings, with_audio, None, external_tools)
    try:
        await mcp_clients.start()
        external_tools = {agent: mcp_clients.tools_for(agent) for agent in KNOWN_AGENTS}
        return await _assemble(settings, with_audio, mcp_clients, external_tools)
    except BaseException:
        # Never leak runner tasks / subprocesses when startup or a later step fails.
        await mcp_clients.aclose()
        raise


async def _assemble(
    settings: Settings,
    with_audio: bool,
    mcp_clients: MCPClientManager | None,
    external_tools: dict[str, list[Tool]],
) -> Container:
    engine = build_engine(
        settings.database_url,
        pool_size=settings.database_pool_size,
        echo=settings.database_echo,
    )
    session_factory = build_session_factory(engine)
    audio_store = LocalAudioStore(settings.audio_storage_path)

    transcriber: Any | None = None
    tts: Any | None = None
    if with_audio:
        # STT: Groq Whisper (fast, ~25ms) if key available, else local Whisper (slow, ~1s)
        groq_key = settings.groq_api_key.get_secret_value()
        if groq_key:
            from chief_of_staff.infra.audio.groq_whisper import GroqWhisperTranscriber

            transcriber = GroqWhisperTranscriber(api_key=groq_key)
            logger.info("stt_provider", provider="groq_whisper")
        else:
            from chief_of_staff.infra.audio.whisper import WhisperTranscriber

            transcriber = WhisperTranscriber(
                model_size=settings.whisper_model,
                device=settings.whisper_device,
                compute_type=settings.whisper_compute_type,
            )
            logger.info("stt_provider", provider="local_whisper")

        from chief_of_staff.infra.audio.openai_tts import OpenAITextToSpeech

        tts = OpenAITextToSpeech(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.tts_model,
            voice=settings.tts_voice,
        )

    # LLM services — OpenAI primary, Anthropic fallback
    anthropic_key = settings.anthropic_api_key.get_secret_value()
    openai_key = settings.openai_api_key.get_secret_value()

    classifier_llm = FallbackLLM(
        primary=OpenAIClassifier(api_key=openai_key),
        fallback=AnthropicClassifier(api_key=anthropic_key),
    )
    orchestrator_llm = FallbackLLM(
        primary=OpenAILLM(api_key=openai_key, model="gpt-4o"),
        fallback=AnthropicLLM(api_key=anthropic_key),
    )

    classifier = ClassifierService(classifier_llm)
    orchestrator = OrchestratorService(orchestrator_llm)
    # Unified classify+respond — single LLM call for chat flow
    unified_chat = UnifiedChatService(llm=orchestrator_llm)
    embeddings = OpenAIEmbeddings(api_key=openai_key)

    # Optional separate least-privilege connection for LLM-generated SQL
    finance_engine: AsyncEngine | None = None
    # No fallback to the main connection: without the role, finance SQL stays disabled.
    finance_session_factory = None
    if settings.finance_query_database_url is not None:
        finance_engine = build_engine(
            settings.finance_query_database_url.get_secret_value(),
            pool_size=2,
            echo=False,
        )
        finance_session_factory = build_session_factory(finance_engine)
        logger.info("finance_query_readonly_role_enabled")
    else:
        logger.warning(
            "finance_query_disabled",
            reason="FINANCE_QUERY_DATABASE_URL is not set; see README: Finance Query Role",
        )

    # Finance insights agent — gpt-4o for quick queries, deeper model for deep analysis
    finance_insights = FinanceInsightsService(
        session_factory=finance_session_factory,
        llm=OpenAILLM(api_key=openai_key, model="gpt-4o"),
        deep_llm=OpenAILLM(api_key=openai_key, model=settings.evaluator_model),
    )

    # Multi-agent orchestrator for analytical queries
    multi_agent = MultiAgentOrchestrator(
        openai_api_key=openai_key,
        session_factory=session_factory,
        router_model="gpt-4o-mini",
        agent_model="gpt-4o",
        finance_insights=finance_insights,
        external_tools=external_tools,
    )

    # Banking sync service with Fintoc + N26 email adapters
    from chief_of_staff.infra.banking.fintoc import FintocAdapter

    providers: dict = {
        "fintoc": FintocAdapter(api_key=settings.fintoc_api_key.get_secret_value()),
    }

    # N26 email adapter and Google Calendar — only if Gmail credentials are configured
    gcal: Any | None = None
    gmail_client: Any | None = None
    gmail_client_id = settings.gmail_client_id
    gmail_secret = settings.gmail_client_secret.get_secret_value()
    gmail_refresh = settings.gmail_refresh_token.get_secret_value()
    if gmail_client_id and gmail_secret and gmail_refresh:
        from chief_of_staff.infra.google.calendar import GoogleCalendarClient

        gcal = GoogleCalendarClient(
            client_id=gmail_client_id,
            client_secret=gmail_secret,
            refresh_token=gmail_refresh,
        )
        logger.info("gcal_enabled")

        from chief_of_staff.infra.banking.gmail_client import GmailClient
        from chief_of_staff.infra.banking.n26_email import N26EmailAdapter

        gmail_client = GmailClient(
            client_id=gmail_client_id,
            client_secret=gmail_secret,
            refresh_token=gmail_refresh,
        )
        providers["n26_email"] = N26EmailAdapter(gmail=gmail_client)
        logger.info("n26_email_provider_enabled")
    else:
        logger.info("n26_email_provider_disabled", reason="missing Gmail credentials")

    bank_sync = BankSyncService(
        session_factory=session_factory,
        providers=providers,
        categorizer_llm=classifier_llm,
    )

    return Container(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        audio_store=audio_store,
        classifier=classifier,
        orchestrator=orchestrator,
        unified_chat=unified_chat,
        embeddings=embeddings,
        finance_insights=finance_insights,
        multi_agent=multi_agent,
        bank_sync=bank_sync,
        gcal=gcal,
        gmail_client=gmail_client,
        finance_engine=finance_engine,
        transcriber=transcriber,
        tts=tts,
        mcp_clients=mcp_clients,
    )
