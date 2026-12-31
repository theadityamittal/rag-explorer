"""One volunteer, from "Add to Slack" to a finished plan.

Every request goes through the real Lambda handlers, and AWS is moto: DynamoDB, the
FIFO queue with its dead-letter queue, S3, KMS and Secrets Manager. Four things are
stand-ins: Slack, Pinecone, Google, and the model.

The model is a script, so this proves the wiring and not the model's judgment. It is
strict about the wiring, though: it only calls tools it was offered, and its
arguments have to fit the schema that came with them.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlencode, urlparse

import boto3
import pytest
from slack_sdk.errors import SlackApiError

import admin.kill_switch_check
import agent.worker
import gcal.callback
import slack.handler
import slack.oauth
from llm.provider import LLMResponse, ToolCall
from state.models import PlanStatus

SITE = {
    "https://foodbank.example": '<p>We feed 900 families.</p><a href="/kitchen">K</a>',
    "https://foodbank.example/kitchen": "<p>Kitchen shifts start at 9 AM.</p>",
}
PLAN = [
    {"title": "Meet the food bank", "requires_tool": "search_kb"},
    {"title": "Join your channel", "requires_tool": "assign_channel"},
    {"title": "Orientation", "requires_tool": "calendar_event"},
]


class FakeSlack:
    """Slack's Web API, with the refusals that caught the bot out."""

    def __init__(self):
        self.sent: list[tuple[str, str]] = []
        self.members = {"C_GENERAL": set(), "C_KITCHEN": set()}
        self.users = {
            "U_BOB": {"profile": {"first_name": "Bob"}},
            "U_MAYA": {
                "tz": "America/New_York",
                "profile": {"first_name": "Maya", "email": "maya@example.com"},
            },
        }

    def chat_postMessage(self, *, channel, text, blocks=None):  # noqa: N802
        if not channel:
            raise SlackApiError("channel_not_found", MagicMock())
        self.sent.append((channel.replace("D_", "U_"), text))
        return {"ts": "1"}

    def chat_postEphemeral(self, *, channel, user, text):  # noqa: N802
        self.sent.append((user, text))

    def conversations_open(self, *, users):
        return {"channel": {"id": users.replace("U_", "D_")}}

    def conversations_list(self, **_):
        names = {"C_GENERAL": "general", "C_KITCHEN": "kitchen"}
        return {"channels": [{"id": i, "name": n} for i, n in names.items()]}

    def conversations_join(self, *, channel):
        self.members[channel].add("BOT")

    def conversations_invite(self, *, channel, users):
        if "BOT" not in self.members[channel]:
            raise SlackApiError("not_in_channel", MagicMock())
        self.members[channel].add(users)

    def usergroups_list(self):
        return {"usergroups": []}

    def users_info(self, *, user):
        return {"user": self.users[user]}

    def oauth_v2_access(self, **_):
        return SimpleNamespace(
            data={
                "ok": True,
                "team": {"id": "W1", "name": "City Food Bank"},
                "access_token": "xoxb-1",
                "bot_user_id": "BOT",
                "authed_user": {"id": "U_ADMIN"},
            }
        )

    def last_to(self, user: str) -> str:
        return [text for to, text in self.sent if to == user][-1]


class FakeIndex:
    """Pinecone, matching on shared words."""

    def __init__(self):
        self.namespaces: dict[str, list[dict]] = {}

    def upsert_records(self, *, namespace, records):
        self.namespaces.setdefault(namespace, []).extend(records)

    def search(self, *, namespace, query):
        words = set(re.findall(r"\w{4,}", query["inputs"]["text"].lower()))
        hits = [
            {"_id": r["_id"], "_score": 0.8, "fields": r}
            for r in self.namespaces.get(namespace, [])
            if words & set(re.findall(r"\w{4,}", r["chunk_text"].lower()))
        ]
        return {"result": {"hits": hits}}


class ScriptedModel:
    """Maps what the volunteer says to the tool a sensible model would call."""

    script = {
        "I'm joining the kitchen": ("create_plan", {"role": "kitchen"}),
        "When do kitchen shifts start?": ("search_kb", {"query": "kitchen shifts"}),
        "Can I land a helicopter?": ("search_kb", {"query": "helicopter landing"}),
        "Add me to my channel": ("assign_channel", {"team": "kitchen"}),
        "Tuesday at 10 works": (
            "calendar_event",
            {
                "title": "Orientation",
                "date": "2027-01-05",
                "time": "10:00",
                "duration_minutes": 30,
            },
        ),
        **{
            f"Done with step {n}": (
                "manage_progress",
                {"action": "complete_step", "step_id": n},
            )
            for n in (1, 2, 3)
        },
    }

    def __init__(self):
        self.down = False

    def invoke(self, *, messages, model_id, max_tokens=0, tools=None):
        if self.down:
            raise RuntimeError("model is down")
        system, last = messages[0]["content"], messages[-1]
        if "You are a planner" in system:
            return self._reply(json.dumps(PLAN), model_id)
        if tools is None:  # writing the reply: pass on what the tools returned
            _, _, results = system.partition("## Tool Results\n")
            return self._reply(results or "Which team are you joining?", model_id)
        if last["role"] == "user" and last["content"] in self.script:
            name, arguments = self.script[last["content"]]
            self._check(name, arguments, tools)
            call = ToolCall(id="call_1", name=name, arguments=json.dumps(arguments))
            return self._reply("", model_id, (call,))
        return self._reply("Tell them", model_id)

    @staticmethod
    def _reply(text, model_id, calls=()):
        return LLMResponse(
            text=text,
            input_tokens=500,
            output_tokens=50,
            model_id=model_id,
            tool_calls=calls,
        )

    @staticmethod
    def _check(name, arguments, tools):
        offered = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        assert name in offered, f"{name} was not offered, only {sorted(offered)}"
        properties = offered[name]["properties"]
        assert set(offered[name]["required"]) <= set(arguments) <= set(properties)
        for key, value in arguments.items():
            assert value in properties[key].get("enum", [value])


class World:
    """The deployed app, and the people using it."""

    def __init__(self, monkeypatch, store):
        self.store = store
        self.slack, self.index, self.model = FakeSlack(), FakeIndex(), ScriptedModel()
        self.google_requests: list[dict] = []
        self._events = 0
        self._create_aws(monkeypatch)
        self._replace_the_outside_world(monkeypatch)

    def _create_aws(self, monkeypatch):
        boto3.client("s3").create_bucket(Bucket="docs")
        key = boto3.client("kms").create_key()["KeyMetadata"]["KeyId"]
        secret = boto3.client("secretsmanager").create_secret(
            Name="sherpa",
            SecretString=json.dumps(
                {
                    "signing_secret": "slack-signing",
                    "client_id": "cid",
                    "client_secret": "slack-client",
                    "gemini_api_key": "g",
                    "pinecone_api_key": "p",
                    "google_client_id": "gid",
                    "google_client_secret": "google-client",
                    "google_oauth_redirect_uri": "https://api.example/google",
                }
            ),
        )
        self.sqs = boto3.client("sqs")
        fifo = {"FifoQueue": "true"}
        self.dlq = self.sqs.create_queue(QueueName="dlq.fifo", Attributes=fifo)[
            "QueueUrl"
        ]
        dlq_arn = self.sqs.get_queue_attributes(
            QueueUrl=self.dlq, AttributeNames=["QueueArn"]
        )["Attributes"]["QueueArn"]
        redrive = {
            "deadLetterTargetArn": dlq_arn,
            "maxReceiveCount": agent.worker.MAX_RECEIVE_COUNT,
        }
        self.queue = self.sqs.create_queue(
            QueueName="queue.fifo",
            Attributes={**fifo, "RedrivePolicy": json.dumps(redrive)},
        )["QueueUrl"]
        for name, value in {
            "DYNAMODB_TABLE_NAME": "sherpa",
            "S3_BUCKET_NAME": "docs",
            "PINECONE_INDEX_NAME": "sherpa",
            "KMS_KEY_ID": key,
            "APP_SECRETS_ARN": secret["ARN"],
            "SQS_QUEUE_URL": self.queue,
        }.items():
            monkeypatch.setenv(name, value)

    def _replace_the_outside_world(self, monkeypatch):
        for module in (slack.handler, slack.oauth, agent.worker, gcal.callback):
            monkeypatch.setattr(module, "WebClient", lambda **_: self.slack)
        monkeypatch.setattr(
            "rag.vectorstore.Pinecone",
            lambda **_: SimpleNamespace(Index=lambda _: self.index),
        )
        monkeypatch.setattr("llm.gemini.GeminiProvider", lambda **_: self.model)
        monkeypatch.setattr("rag.scraper.httpx.get", self._website)
        monkeypatch.setattr("gcal.client.httpx.post", self._google)
        monkeypatch.setattr(agent.worker, "_cached_secrets", None)
        monkeypatch.setattr(agent.worker, "RETRY_DELAY_SECONDS", 0)
        monkeypatch.setitem(admin.kill_switch_check._cache, "checked_at", 0.0)

    @staticmethod
    def _website(url, **_):
        return MagicMock(text=SITE[url], url=url, headers={"content-type": "text/html"})

    def _google(self, url, **request):
        response = MagicMock(status_code=200)
        if "token" in url:
            response.json.return_value = {
                "access_token": "a",
                "refresh_token": "r",
                "expires_in": 3600,
            }
        else:
            self.google_requests.append(request["json"])
            response.json.return_value = {"id": request["json"]["id"]}
        return response

    # -- what people do --------------------------------------------------------

    def install(self):
        start = slack.oauth.lambda_handler({"path": "/slack/install"}, None)
        query = parse_qs(urlparse(start["headers"]["Location"]).query)
        done = slack.oauth.lambda_handler(
            {
                "path": "/slack/oauth/callback",
                "queryStringParameters": {"code": "c", "state": query["state"][0]},
                "headers": {"Cookie": start["headers"]["Set-Cookie"].split(";")[0]},
            },
            None,
        )
        assert done["statusCode"] == 200

    def join(self, user):
        self._slack_event(type="team_join", user={"id": user})

    def say(self, user, text) -> str:
        """Send the bot a DM and return the last thing it said back."""
        self._slack_event(
            type="message", user=user, channel=user.replace("U_", "D_"), text=text
        )
        return self.slack.last_to(user)

    def press(self, user, action_id, value=""):
        payload = {
            "type": "block_actions",
            "user": {"id": user},
            "team": {"id": "W1"},
            "channel": {"id": user.replace("U_", "D_")},
            "message": {"ts": str(self._next())},
            "actions": [{"action_id": action_id, "selected_option": {"value": value}}],
        }
        self._post("/slack/interactions", urlencode({"payload": json.dumps(payload)}))
        self.run_worker()

    def command(self, user, name) -> str:
        body = {"command": name, "user_id": user, "team_id": "W1", "channel_id": "D"}
        return json.loads(self._post("/slack/commands", urlencode(body))["body"])[
            "text"
        ]

    # -- what AWS does ---------------------------------------------------------

    def run_worker(self):
        """Deliver messages the way Lambda does: delete on success, else redeliver."""
        for _ in range(20):
            messages = self.sqs.receive_message(
                QueueUrl=self.queue,
                AttributeNames=["All"],
                MaxNumberOfMessages=1,
            ).get("Messages")
            if not messages:
                return
            message = messages[0]
            record = {
                "body": message["Body"],
                "receiptHandle": message["ReceiptHandle"],
                "attributes": message["Attributes"],
            }
            try:
                agent.worker.lambda_handler({"Records": [record]}, None)
            except RuntimeError:
                continue
            self.sqs.delete_message(
                QueueUrl=self.queue, ReceiptHandle=message["ReceiptHandle"]
            )
        raise AssertionError("the queue never emptied")

    def _slack_event(self, **event):
        body = {
            "team_id": "W1",
            "event_id": f"Ev{self._next()}",
            "event": {"event_ts": "1", **event},
        }
        self._post("/slack/events", json.dumps(body))
        self.run_worker()

    def _post(self, path, body):
        timestamp = str(int(time.time()))
        digest = hmac.new(
            b"slack-signing", f"v0:{timestamp}:{body}".encode(), hashlib.sha256
        ).hexdigest()
        response = slack.handler.lambda_handler(
            {
                "path": path,
                "body": body,
                "headers": {
                    "X-Slack-Request-Timestamp": timestamp,
                    "X-Slack-Signature": f"v0={digest}",
                },
            },
            None,
        )
        assert response["statusCode"] == 200
        return response

    def _next(self):
        self._events += 1
        return self._events


@pytest.fixture
def world(monkeypatch, store):
    return World(monkeypatch, store)


@pytest.fixture
def ready(world):
    """A workspace whose admin has finished setup, calendar included."""
    world.install()
    assert "website URL" in world.slack.last_to("U_ADMIN")
    world.say("U_ADMIN", "https://foodbank.example")
    world.say("U_ADMIN", "Kitchen")
    world.press("U_ADMIN", "channel_map_kitchen", "C_KITCHEN")
    world.press("U_ADMIN", "channel_mapping_confirm")
    world.press("U_ADMIN", "calendar_enable")
    link = next(t for _, t in world.slack.sent if "accounts.google.com" in t)
    state = parse_qs(urlparse(link.split("\n")[1]).query)["state"][0]
    connected = gcal.callback.lambda_handler(
        {"queryStringParameters": {"code": "c", "state": state}}, None
    )
    assert connected["statusCode"] == 200
    return world


@pytest.mark.integration
class TestVolunteerJourney:
    def test_from_joining_to_a_finished_plan(self, ready):
        ready.join("U_MAYA")
        assert "Hi Maya, welcome to City Food Bank!" in ready.slack.last_to("U_MAYA")

        ready.say("U_MAYA", "I'm joining the kitchen")
        status = ready.command("U_MAYA", "/sherpa-status")
        assert "0/3 steps" in status
        assert "Meet the food bank" in status

        reply = ready.say("U_MAYA", "When do kitchen shifts start?")
        assert "9 AM" in reply
        assert "https://foodbank.example/kitchen" in reply

        # Not on the website, so the model is told to say it doesn't know
        reply = ready.say("U_MAYA", "Can I land a helicopter?")
        assert '"answer_found": false' in reply

        ready.say("U_MAYA", "Add me to my channel")
        assert ready.slack.members["C_KITCHEN"] == {"BOT", "U_MAYA"}

        ready.say("U_MAYA", "Tuesday at 10 works")
        event = ready.google_requests[-1]
        assert event["start"] == {
            "dateTime": "2027-01-05T10:00:00",
            "timeZone": "America/New_York",
        }
        assert event["attendees"] == [{"email": "maya@example.com"}]

        for step in (1, 2, 3):
            ready.say("U_MAYA", f"Done with step {step}")
        assert "3/3 steps (100%)" in ready.command("U_MAYA", "/sherpa-status")
        plan = ready.store.get_plan(workspace_id="W1", user_id="U_MAYA")
        assert plan.status == PlanStatus.COMPLETED

        assert ready.store.get_daily_usage_turns(workspace_id="W1", user_id="U_MAYA")
        assert ready.store.get_monthly_usage_cost(workspace_id="W1") > 0

    def test_someone_who_joined_during_setup_is_greeted_after_it(self, world):
        world.install()
        world.join("U_BOB")
        assert "still setting up" in world.slack.last_to("U_BOB")

        for text in ("https://foodbank.example", "Kitchen"):
            world.say("U_ADMIN", text)
        world.press("U_ADMIN", "channel_mapping_confirm")
        world.press("U_ADMIN", "calendar_skip_setup")

        assert "Hi Bob, welcome" in world.slack.last_to("U_BOB")

    def test_a_model_outage_is_retried_then_explained(self, ready):
        ready.join("U_MAYA")
        ready.model.down = True

        reply = ready.say("U_MAYA", "When do kitchen shifts start?")

        assert reply == agent.worker.FAILURE_MESSAGE
        said = [t for to, t in ready.slack.sent if to == "U_MAYA"]
        assert said.count(agent.worker.FAILURE_MESSAGE) == 1
        parked = ready.sqs.receive_message(QueueUrl=ready.dlq).get("Messages", [])
        assert "kitchen shifts" in parked[0]["Body"]

        # The next message isn't stuck behind the failed one
        ready.model.down = False
        assert "9 AM" in ready.say("U_MAYA", "When do kitchen shifts start?")

    def test_an_outage_that_ends_in_time_goes_unnoticed(self, ready):
        ready.join("U_MAYA")
        answers = iter([RuntimeError("model is down")])
        invoke = ready.model.invoke

        def flaky(**kwargs):
            if error := next(answers, None):
                raise error
            return invoke(**kwargs)

        ready.model.invoke = flaky

        assert "9 AM" in ready.say("U_MAYA", "When do kitchen shifts start?")

    def test_starting_over(self, ready):
        ready.join("U_MAYA")
        ready.say("U_MAYA", "I'm joining the kitchen")

        assert "confirm restart" in ready.command("U_MAYA", "/sherpa-restart")
        ready.say("U_MAYA", "confirm restart")

        assert "no active" in ready.command("U_MAYA", "/sherpa-status")
        ready.say("U_MAYA", "I'm joining the kitchen")
        assert "0/3 steps" in ready.command("U_MAYA", "/sherpa-status")
