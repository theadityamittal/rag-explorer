"""Slack OAuth Lambda.

GET /slack/install         starts an install: sends the admin to Slack
GET /slack/oauth/callback  finishes it: exchanges the code for a bot token

The install page puts the same random value in a signed state and in a cookie. The
callback wants both, so it only finishes an install that this browser started.
"""

from __future__ import annotations

import json
import logging
import os
import secrets as random_secrets
from http.cookies import SimpleCookie
from typing import Any
from urllib.parse import urlencode

import boto3
from slack_sdk import WebClient

from security.crypto import FieldEncryptor
from security.oauth_state import InvalidStateError, sign_state, verify_state
from state.dynamo import DynamoStateStore
from state.models import SetupState

logger = logging.getLogger(__name__)

BOT_SCOPES = (
    "app_mentions:read",
    "channels:join",  # the bot has to be in a channel to invite someone to it
    "channels:manage",
    "channels:read",
    "chat:write",
    "chat:write.public",
    "commands",
    "groups:read",
    "im:history",
    "im:read",
    "im:write",
    "usergroups:read",
    "users:read",
    "users:read.email",
)

_COOKIE = "sherpa_install"
_INSTALL_TTL_SECONDS = 600


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Route between starting an install and finishing one."""
    if (event.get("path") or "").endswith("/slack/install"):
        return _start_install()
    return _finish_install(event)


def _start_install() -> dict[str, Any]:
    """Send the admin to Slack's permission page."""
    client_id, client_secret = _get_client_credentials()
    nonce = random_secrets.token_urlsafe(16)
    query = urlencode(
        {
            "client_id": client_id,
            "scope": ",".join(BOT_SCOPES),
            "state": sign_state(
                {"nonce": nonce}, secret=client_secret, ttl_seconds=_INSTALL_TTL_SECONDS
            ),
        }
    )
    return {
        "statusCode": 302,
        "headers": {
            "Location": f"https://slack.com/oauth/v2/authorize?{query}",
            "Set-Cookie": (
                f"{_COOKIE}={nonce}; Max-Age={_INSTALL_TTL_SECONDS}; Path=/; "
                "Secure; HttpOnly; SameSite=Lax"
            ),
        },
        "body": "",
    }


def _started_here(event: dict[str, Any], state: str) -> bool:
    """Whether this browser started the install that the state belongs to."""
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    cookie = SimpleCookie(headers.get("cookie", "")).get(_COOKIE)
    try:
        nonce = verify_state(state, secret=_get_client_credentials()[1])["nonce"]
    except InvalidStateError as e:
        logger.warning("Rejected Slack OAuth callback: %s", e)
        return False
    return cookie is not None and cookie.value == nonce


def _finish_install(event: dict[str, Any]) -> dict[str, Any]:
    """Handle GET /slack/oauth/callback."""
    params = event.get("queryStringParameters") or {}

    # User denied access
    if params.get("error"):
        return _html_response(200, "Installation cancelled. You can close this tab.")

    code = params.get("code", "")
    if not code:
        return _html_response(400, "Missing authorization code.")

    if not _started_here(event, params.get("state", "")):
        return _html_response(
            400, "This install link has expired. Please start again from the beginning."
        )

    # Exchange code for token
    token_response = _exchange_code_for_token(code)

    if not token_response.get("ok"):
        error = token_response.get("error", "unknown")
        logger.error("OAuth token exchange failed: %s", error)
        return _html_response(400, f"Installation failed: {error}")

    # Save workspace config
    _save_workspace_config(token_response)

    team_name = token_response.get("team", {}).get("name", "your workspace")
    return _html_response(
        200,
        f"Sherpa installed successfully in {team_name}! You can close this tab.",
    )


def _exchange_code_for_token(code: str) -> dict[str, Any]:
    """Exchange an OAuth code for a bot token via Slack API."""
    client_id, client_secret = _get_client_credentials()
    response = WebClient().oauth_v2_access(
        client_id=client_id, client_secret=client_secret, code=code
    )
    result: dict[str, Any] = dict(response.data)  # type: ignore[arg-type]
    return result


def _get_client_credentials() -> tuple[str, str]:
    """The Slack app's client id and secret, from Secrets Manager or the environment."""
    secret_arn = os.environ.get("APP_SECRETS_ARN", "")
    stored = _get_secret(secret_arn) if secret_arn else {}
    return (
        stored.get("client_id") or os.environ.get("SLACK_CLIENT_ID", ""),
        stored.get("client_secret") or os.environ.get("SLACK_CLIENT_SECRET", ""),
    )


def _save_workspace_config(token_response: dict[str, Any]) -> None:
    """Store workspace config, encrypted secrets, setup state and send welcome DM."""
    table_name = os.environ.get("DYNAMODB_TABLE_NAME", "sherpa")
    kms_key_id = os.environ.get("KMS_KEY_ID", "")

    table = boto3.resource("dynamodb").Table(table_name)
    store = DynamoStateStore(table=table)
    encryptor = FieldEncryptor(kms_key_id)

    team = token_response.get("team", {})
    workspace_id = team.get("id", "")
    bot_token = token_response.get("access_token", "")
    bot_user_id = token_response.get("bot_user_id", "")
    admin_user_id = token_response.get("authed_user", {}).get("id", "")

    # Installing again (say, to grant a new permission) must not undo the setup
    existing = store.get_workspace_config(workspace_id=workspace_id)
    if existing is not None and existing.setup_complete:
        stored = store.get_workspace_secrets(
            workspace_id=workspace_id, encryptor=encryptor
        )
        store.save_workspace_secrets(
            workspace_id=workspace_id,
            secrets_blob={**(stored or {}), "bot_token": bot_token},
            encryptor=encryptor,
        )
        store.update_workspace_config(
            workspace_id=workspace_id, updates={"bot_user_id": bot_user_id}
        )
        return

    # Save workspace config without bot_token (stored in SECRETS instead)
    store.save_workspace_config(
        workspace_id=workspace_id,
        team_name=team.get("name", ""),
        bot_user_id=bot_user_id,
        bot_token=None,
        admin_user_id=admin_user_id,
        setup_complete=False,
    )

    # Encrypt and store bot_token in SECRETS record
    store.save_workspace_secrets(
        workspace_id=workspace_id,
        secrets_blob={"bot_token": bot_token},
        encryptor=encryptor,
    )

    # Create initial SETUP record
    store.save_setup_state(
        setup_state=SetupState(
            workspace_id=workspace_id,
            step="awaiting_url",  # the DM below already asks for the website
            admin_user_id=admin_user_id,
        )
    )

    # Send welcome DM to admin
    slack_client = WebClient(token=bot_token)
    slack_client.chat_postMessage(
        channel=admin_user_id,
        text=(
            "Welcome to Sherpa! Let's set up your workspace. "
            "Send me your company website URL to get started."
        ),
    )


def _get_secret(secret_arn: str) -> dict[str, Any]:
    """Retrieve a JSON secret from Secrets Manager."""
    client = boto3.client("secretsmanager")
    response = client.get_secret_value(SecretId=secret_arn)
    result: dict[str, Any] = json.loads(response["SecretString"])
    return result


def _html_response(status_code: int, message: str) -> dict[str, Any]:
    """Build an API Gateway response with HTML body."""
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "text/html"},
        "body": f"<html><body><h2>{message}</h2></body></html>",
    }
