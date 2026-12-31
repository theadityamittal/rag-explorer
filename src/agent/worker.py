"""Agent Worker Lambda — processes SQS messages and runs the orchestrator."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import boto3
from slack_sdk import WebClient

from agent.greeting import RESTART_PHRASE, greet_new_member, restart_onboarding
from slack.client import SlackClient, SlackUser

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

BUTTON_ANSWERS = {
    "calendar_confirm": "Yes, please book it.",
    "calendar_skip": "No, skip that for now.",
}

# Must match maxReceiveCount in infra/template.yaml
MAX_RECEIVE_COUNT = 3
RETRY_DELAY_SECONDS = 10

FAILURE_MESSAGE = (
    "Sorry, something went wrong on my side and I couldn't answer that. "
    "Please send it again in a few minutes."
)

_cached_secrets: dict[str, str] | None = None


def _get_state_store() -> Any:
    """Get DynamoStateStore for the configured table."""
    from state.dynamo import DynamoStateStore

    table_name = os.environ.get("DYNAMODB_TABLE_NAME", "sherpa")
    table = boto3.resource("dynamodb").Table(table_name)
    return DynamoStateStore(table=table)


def _get_app_secrets() -> dict[str, str]:
    """Read consolidated secrets from Secrets Manager. Cached per cold start."""
    global _cached_secrets  # noqa: PLW0603
    if _cached_secrets is not None:
        return _cached_secrets

    secret_arn = os.environ.get("APP_SECRETS_ARN", "")
    logger.debug(
        "_get_app_secrets: APP_SECRETS_ARN=%s",
        secret_arn[:20] if secret_arn else "(empty)",
    )
    if not secret_arn:
        msg = "APP_SECRETS_ARN not set"
        raise ValueError(msg)

    client = boto3.client("secretsmanager")
    response = client.get_secret_value(SecretId=secret_arn)
    _cached_secrets = json.loads(response["SecretString"])
    logger.debug("_get_app_secrets: loaded %d keys", len(_cached_secrets))
    return _cached_secrets


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Process SQS messages, one per invocation (BatchSize is 1).

    A failure is raised, not returned: SQS only retries a message, and only moves
    it to the dead-letter queue, when the function errors.
    """
    for record in event.get("Records", []):
        try:
            _process_record(record, context)
        except Exception:
            logger.exception("Failed to process SQS message")
            _after_failure(record)
            raise

    return {"statusCode": 200, "body": "OK"}


def _process_record(record: dict[str, Any], context: Any) -> None:
    """Parse → kill switch → middleware → setup, greeting or conversation."""
    from admin.kill_switch_check import is_kill_switch_active
    from middleware.inbound.chain import WorkerMiddlewareChain
    from slack.models import EventType, SlackEvent

    message = json.loads(record["body"])
    workspace_id = message["workspace_id"]
    user_id = message["user_id"]
    channel_id = message["channel_id"]
    text = message["text"]
    event_type = EventType(message.get("event_type", "message"))
    metadata = message.get("metadata") or {}
    action_id = metadata.get("action_id")
    action_value = metadata.get("action_value") or ""

    logger.info(
        "Processing message workspace=%s user=%s channel=%s event_type=%s",
        workspace_id,
        user_id,
        channel_id,
        event_type.value,
    )

    try:
        state_store = _get_state_store()
        if is_kill_switch_active(state_store):
            logger.info("Kill switch active, skipping message processing")
            return

        slack_client = SlackClient(
            web_client=WebClient(token=_get_bot_token(workspace_id))
        )

        mw_result = WorkerMiddlewareChain(state_store=state_store).run(
            SlackEvent(
                event_id=message.get("event_id", ""),
                workspace_id=workspace_id,
                user_id=user_id,
                channel_id=channel_id,
                text=text,
                event_type=event_type,
                timestamp=message.get("timestamp", ""),
                is_bot=False,
                thread_ts=metadata.get("thread_ts") or message.get("thread_ts"),
            )
        )
        if not mw_result.allowed:
            logger.info("Worker middleware rejected: %s", mw_result.reason)
            if mw_result.should_respond and mw_result.reason and channel_id:
                _try_send_ephemeral(slack_client, channel_id, user_id, mw_result.reason)
            return

        setup_state = _get_setup_state(workspace_id=workspace_id)
        if setup_state is not None:
            if user_id == setup_state.admin_user_id:
                # Dropdowns put the selection in action_value
                is_interaction = event_type == EventType.INTERACTION
                _call_process_setup_message(
                    text=action_value if is_interaction and action_value else text,
                    action_id=action_id,
                    setup_state=setup_state,
                    slack_client=slack_client,
                    workspace_id=workspace_id,
                    lambda_context=context,
                )
            elif channel_id:
                slack_client.send_ephemeral(
                    channel=channel_id,
                    user=user_id,
                    text="Setup is in progress. Please wait for the admin to complete workspace configuration.",
                )
            return

        if event_type == EventType.INTERACTION:
            if action_id in (
                "calendar_enable",
                "calendar_skip_setup",
                "calendar_relink",
            ):
                _handle_calendar_interaction(
                    action_id=action_id,
                    workspace_id=workspace_id,
                    user_id=user_id,
                    slack_client=slack_client,
                    state_store=state_store,
                )
                return
            # Buttons on an event the bot proposed are answers in a conversation
            text = BUTTON_ANSWERS.get(action_id or "", "")

        if event_type == EventType.TEAM_JOIN:
            greet_new_member(
                workspace_id=workspace_id,
                user_id=user_id,
                user_name=_get_user(slack_client, user_id).name,
                slack_client=slack_client,
                state_store=state_store,
            )
            return

        if text.strip().lower() == RESTART_PHRASE:
            restart_onboarding(
                workspace_id=workspace_id,
                user_id=user_id,
                channel_id=channel_id,
                slack_client=slack_client,
                state_store=state_store,
            )
            return

        if not text.strip():
            logger.info("Nothing to answer in an empty message")
            return

        orchestrator = _create_orchestrator(
            workspace_id=workspace_id,
            user_id=user_id,
            channel_id=channel_id,
            slack_client=slack_client,
        )
        response_text = orchestrator.process_turn(user_message=text)
        slack_client.send_message(channel=channel_id, text=response_text)
        logger.info("Response sent to %s/%s", workspace_id, user_id)
    finally:
        _release_user_lock(workspace_id=workspace_id, user_id=user_id)


def _after_failure(record: dict[str, Any]) -> None:
    """Bring the retry forward, and tell the volunteer when it was the last one.

    A failed message otherwise stays hidden for the queue's full 15 minutes, and
    the volunteer's later messages wait behind it, because the queue keeps them in
    order. After the last try that includes the wait for the dead-letter queue.
    """
    attempts = int(record.get("attributes", {}).get("ApproximateReceiveCount", 1))
    is_last = attempts >= MAX_RECEIVE_COUNT
    try:
        queue_url = os.environ.get("SQS_QUEUE_URL", "")
        if queue_url and record.get("receiptHandle"):
            boto3.client("sqs").change_message_visibility(
                QueueUrl=queue_url,
                ReceiptHandle=record["receiptHandle"],
                VisibilityTimeout=0 if is_last else RETRY_DELAY_SECONDS * attempts,
            )
    except Exception:
        logger.exception("Could not bring the retry forward")

    if not is_last:
        return
    try:
        message = json.loads(record["body"])
        if message["text"].strip():
            SlackClient(
                web_client=WebClient(token=_get_bot_token(message["workspace_id"]))
            ).send_message(channel=message["channel_id"], text=FAILURE_MESSAGE)
    except Exception:
        logger.exception("Could not tell the volunteer about the failure")


def _try_send_ephemeral(
    slack_client: SlackClient, channel_id: str, user_id: str, text: str
) -> None:
    """Send a note only the user sees. Failing to is not worth a retry."""
    try:
        slack_client.send_ephemeral(channel=channel_id, user=user_id, text=text)
    except Exception:
        logger.exception("Failed to send ephemeral rejection")


def _release_user_lock(*, workspace_id: str, user_id: str) -> None:
    """Release the per-user processing lock in DynamoDB."""
    try:
        store = _get_state_store()
        store.release_lock(workspace_id=workspace_id, user_id=user_id)
        logger.debug("Released lock for workspace=%s user=%s", workspace_id, user_id)
    except Exception:
        logger.exception(
            "Failed to release lock for workspace=%s user=%s", workspace_id, user_id
        )


def _get_bot_token(workspace_id: str) -> str:
    """Get bot token: DynamoDB SECRETS (KMS) → plaintext WorkspaceConfig fallback."""
    from security.crypto import FieldEncryptor

    kms_key_id = os.environ.get("KMS_KEY_ID", "")
    store = _get_state_store()

    # Tier 1: DynamoDB SECRETS record (KMS-encrypted, per-workspace)
    if kms_key_id:
        try:
            encryptor = FieldEncryptor(kms_key_id=kms_key_id)
            token = store.get_bot_token(workspace_id=workspace_id, encryptor=encryptor)
            logger.debug("_get_bot_token: found via DynamoDB SECRETS")
            return str(token)
        except ValueError:
            pass

    # Tier 2: plaintext WorkspaceConfig (legacy, triggers lazy migration)
    config = store.get_workspace_config(workspace_id=workspace_id)
    if config and config.bot_token:
        logger.debug("_get_bot_token: found in plaintext workspace config")
        return str(config.bot_token)

    msg = f"No bot token found for workspace {workspace_id}"
    raise ValueError(msg)


def _get_setup_state(*, workspace_id: str) -> Any:
    """Return the active SETUP record for the workspace, or None if absent."""
    store = _get_state_store()
    result = store.get_setup_state(workspace_id=workspace_id)
    logger.debug(
        "_get_setup_state: workspace=%s found=%s", workspace_id, result is not None
    )
    return result


def _call_process_setup_message(
    *,
    text: str,
    action_id: str | None,
    setup_state: Any,
    slack_client: Any,
    workspace_id: str,
    lambda_context: Any = None,
) -> None:
    """Build minimal SetupDependencies and delegate to process_setup_message."""
    from admin.setup import SetupDependencies, process_setup_message

    state_store = _get_state_store()
    secrets = _get_app_secrets()

    sqs_queue_url = os.environ.get("SQS_QUEUE_URL", "")
    google_client_id = secrets.get("google_client_id", "")
    google_oauth_redirect_uri = secrets.get("google_oauth_redirect_uri", "")

    deps = SetupDependencies(
        state_store=state_store,
        slack_client=slack_client,
        encryptor=None,
        sqs_queue_url=sqs_queue_url,
        google_client_id=google_client_id,
        google_oauth_redirect_uri=google_oauth_redirect_uri,
        google_client_secret=secrets.get("google_client_secret", ""),
        lambda_context=lambda_context,
        sqs_client=boto3.client("sqs") if sqs_queue_url else None,
        rag_pipeline=_build_rag_pipeline(secrets),
    )

    logger.debug(
        "_call_process_setup_message: workspace=%s step=%s action_id=%s",
        workspace_id,
        setup_state.step,
        action_id,
    )
    process_setup_message(
        text=text,
        action_id=action_id,
        setup_state=setup_state,
        deps=deps,
    )


def _build_rag_pipeline(secrets: dict[str, str]) -> Any:
    """The website index: written during setup, read by the search_kb tool."""
    from config.settings import get_settings
    from rag.pipeline import RAGPipeline
    from rag.storage import S3Storage
    from rag.vectorstore import PineconeVectorStore

    settings = get_settings()
    return RAGPipeline(
        vectorstore=PineconeVectorStore(
            api_key=secrets["pinecone_api_key"],
            index_name=settings.pinecone_index_name,
        ),
        storage=S3Storage(
            bucket_name=settings.s3_bucket_name, region=settings.aws_region
        ),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


def _create_orchestrator(
    *,
    workspace_id: str,
    user_id: str,
    channel_id: str,
    slack_client: SlackClient,
) -> Any:
    """Wire up the orchestrator with all dependencies."""
    from agent.orchestrator import Orchestrator
    from agent.tools.assign_channel import AssignChannelTool
    from agent.tools.create_plan import CreatePlanTool
    from agent.tools.manage_progress import ManageProgressTool
    from agent.tools.search_kb import SearchKBTool
    from agent.tools.send_message import SendMessageTool
    from config.settings import get_settings
    from llm.gemini import GeminiProvider
    from llm.router import LLMRouter
    from middleware.agent.turn_budget import TurnBudgetEnforcer

    settings = get_settings()
    secrets = _get_app_secrets()
    state_store = _get_state_store()
    config = state_store.get_workspace_config(workspace_id=workspace_id)
    user = _get_user(slack_client, user_id)

    router = LLMRouter(
        provider=GeminiProvider(api_key=secrets["gemini_api_key"]),
        reasoning_model_id=settings.reasoning_model_id,
        generation_model_id=settings.generation_model_id,
    )

    tools: dict[str, Any] = {
        "search_kb": SearchKBTool(
            pipeline=_build_rag_pipeline(secrets),
            workspace_id=workspace_id,
            min_confidence=settings.min_confidence,
        ),
        "send_message": SendMessageTool(
            slack_client=slack_client, channel_id=channel_id
        ),
        "manage_progress": ManageProgressTool(
            state_store=state_store,
            workspace_id=workspace_id,
            user_id=user_id,
            router=router,
        ),
    }

    # The rest depends on what the admin set up
    if config and config.channel_mapping:
        tools["assign_channel"] = AssignChannelTool(
            slack_client=slack_client,
            user_id=user_id,
            channels=dict(config.channel_mapping),
        )
    if config and config.calendar_enabled:
        from agent.tools.calendar_event import CalendarEventTool
        from gcal.client import GoogleCalendarClient
        from security.crypto import FieldEncryptor

        tools["calendar_event"] = CalendarEventTool(
            gcal_client=GoogleCalendarClient(
                client_id=secrets.get("google_client_id", ""),
                client_secret=secrets.get("google_client_secret", ""),
            ),
            encryptor=FieldEncryptor(kms_key_id=os.environ.get("KMS_KEY_ID", "")),
            state_store=state_store,
            workspace_id=workspace_id,
            attendee_email=user.email,
            time_zone=user.time_zone,
        )
    tools["create_plan"] = CreatePlanTool(
        state_store=state_store,
        router=router,
        workspace_id=workspace_id,
        user_id=user_id,
        step_tools=set(tools) & {"search_kb", "assign_channel", "calendar_event"},
    )

    return Orchestrator(
        router=router,
        state_store=state_store,
        tools=tools,
        workspace_id=workspace_id,
        user_id=user_id,
        channel_id=channel_id,
        budget=TurnBudgetEnforcer(
            max_reasoning_calls=settings.max_reasoning_calls_per_turn,
            max_generation_calls=settings.max_generation_calls_per_turn,
            max_tool_calls=settings.max_tool_calls_per_turn,
            max_output_tokens=settings.max_total_output_tokens_per_turn,
        ),
        help_contact=f"<@{config.admin_user_id}>"
        if config and config.admin_user_id
        else "",
        time_zone=user.time_zone,
        user_name=user.name,
    )


def _get_user(slack_client: SlackClient, user_id: str) -> SlackUser:
    """Read the volunteer's profile. The conversation works without it."""
    try:
        return slack_client.get_user(user_id=user_id)
    except Exception:
        logger.exception("Could not read the profile of %s", user_id)
        return SlackUser()


def _handle_calendar_interaction(
    *,
    action_id: str,
    workspace_id: str,
    user_id: str,
    slack_client: SlackClient,
    state_store: Any,
) -> None:
    """Handle calendar_enable/skip/relink interactions outside the setup flow."""
    from gcal.oauth import build_authorization_url

    logger.info(
        "Handling post-setup calendar interaction: action_id=%s workspace=%s",
        action_id,
        workspace_id,
    )

    if action_id in ("calendar_enable", "calendar_relink"):
        secrets = _get_app_secrets()
        google_client_id = secrets.get("google_client_id", "")
        google_client_secret = secrets.get("google_client_secret", "")
        redirect_uri = secrets.get("google_oauth_redirect_uri", "")

        if not (google_client_id and google_client_secret and redirect_uri):
            logger.error(
                "Missing Google OAuth config: client_id=%s client_secret=%s "
                "redirect_uri=%s",
                bool(google_client_id),
                bool(google_client_secret),
                bool(redirect_uri),
            )
            slack_client.send_message(
                channel=user_id,
                text="Google Calendar integration is not configured. Please contact support.",
            )
            return

        oauth_url = build_authorization_url(
            client_id=google_client_id,
            redirect_uri=redirect_uri,
            workspace_id=workspace_id,
            state_secret=google_client_secret,
        )
        slack_client.send_message(
            channel=user_id,
            text=f"Please authorize Google Calendar access:\n{oauth_url}",
        )

    elif action_id == "calendar_skip_setup":
        state_store.update_workspace_config(
            workspace_id=workspace_id,
            updates={"calendar_enabled": False},
        )
        slack_client.send_message(
            channel=user_id,
            text="Calendar integration skipped. You can enable it later with `/sherpa-calendar`.",
        )
