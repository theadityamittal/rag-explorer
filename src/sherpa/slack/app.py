"""Listen to Slack.

Listeners only save what happened and return, so Slack has its answer well within
three seconds. Because ``process_before_response`` is on, that answer goes out after
the event is saved, never before.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from slack_bolt import App
from slack_sdk.errors import SlackApiError, SlackClientError

from sherpa.jobs import CARRY_ON
from sherpa.models import Approval
from sherpa.personal import has_name
from sherpa.plugins import PluginError
from sherpa.report import as_rows
from sherpa.slack import views
from sherpa.slack.events import mention_job, message_job
from sherpa.store import SYSTEM

if TYPE_CHECKING:
    from collections.abc import Callable

    from slack_bolt import Ack
    from slack_sdk import WebClient

    from sherpa.jobs import Jobs, Services

logger = logging.getLogger(__name__)

Body = dict[str, Any]


def build_app(
    services: Services, jobs: Jobs, *, web: WebClient, wake: Callable[[], None]
) -> App:
    """Connect every event, button and form."""
    store, slack = services.store, services.slack
    app = App(
        client=web,
        # Both only matter for requests over HTTP. Socket Mode arrives signed in.
        signing_secret="not-used-with-socket-mode",
        request_verification_enabled=False,
        process_before_response=True,
    )

    def add(**job: Any) -> None:
        if store.add_job(**job):
            wake()

    def confirm(**message: Any) -> None:
        """Say that a press worked. It did even if this doesn't go out, and an error
        here would show the person that it hadn't."""
        try:
            slack.post_once(**message)
        except (SlackClientError, OSError) as e:
            logger.warning("Couldn't confirm a press: %s", e)

    # --- Events ---

    @app.event("message")
    def on_message(event: Body) -> None:
        if event.get("channel_type") == "im" and (job := message_job(event)):
            add(**job)

    @app.event("app_mention")
    def on_mention(event: Body) -> None:
        if job := mention_job(event):
            add(**job)

    @app.event("team_join")
    def on_join(event: Body) -> None:
        user_id = event["user"]["id"]
        add(key=f"greet:{user_id}", user_id=user_id, kind="greet")

    @app.event("app_home_opened")
    def on_home(event: Body) -> None:
        if event.get("tab") == "home":
            jobs.show_home(event["user"])

    @app.event("agent_session_stopped")
    def on_stop(event: Body) -> None:
        store.request_stop(channel_id=event["channel"], thread_ts=event["thread_ts"])

    # --- Buttons ---

    @app.action("stop_answer")
    def on_stop_answer(ack: Ack, body: Body) -> None:
        ack()
        key = body["actions"][0]["value"]
        if not store.request_stop_of(key, user_id=body["user"]["id"]):
            return
        try:
            slack.change_working(
                key=key,
                channel=body["channel"]["id"],
                ts=body["message"]["ts"],
                text=views.STOPPING,
                can_stop=False,
            )
        except (SlackClientError, OSError) as e:
            logger.info("Couldn't show that it's stopping: %s", e)

    @app.action("open_setup")
    def on_open_setup(ack: Ack, body: Body, client: WebClient) -> None:
        ack()
        if not _is_allowed(jobs, body):
            return
        _open(
            client,
            body,
            _setup_form(services, body["user"]["id"]),
        )

    @app.action("read_website")
    def on_read_website(ack: Ack, body: Body) -> None:
        ack()
        if _is_allowed(jobs, body):
            add(
                key=f"website:{_moment(body)}",
                user_id=SYSTEM,
                kind="read_website",
                payload={"tell": body["user"]["id"]},
            )

    @app.action("show_progress")
    def on_show_progress(ack: Ack, body: Body, client: WebClient) -> None:
        ack()
        if _is_allowed(jobs, body):
            rows = as_rows(store.progress(), now=services.now())
            _open(client, body, views.progress_view(rows))

    @app.action("remove_source")
    def on_remove_source(ack: Ack, body: Body) -> None:
        ack()
        if _is_allowed(jobs, body):
            store.remove_source(int(body["actions"][0]["value"]))
            jobs.show_home(body["user"]["id"])

    @app.action("remove_playbook")
    def on_remove_playbook(ack: Ack, body: Body) -> None:
        ack()
        if _is_allowed(jobs, body):
            store.remove_playbook(int(body["actions"][0]["value"]))
            jobs.show_home(body["user"]["id"])

    @app.action("open_tool")
    def on_open_tool(ack: Ack, body: Body, client: WebClient) -> None:
        ack()
        if not _is_allowed(jobs, body):
            return
        server, tool = json.loads(body["actions"][0]["value"])
        for definition, approval in services.plugins.all():
            if (definition.server.name, definition.tool) == (server, tool):
                _open(client, body, views.tool_form(definition, approval))

    @app.action("run_call")
    def on_run_call(ack: Ack, body: Body) -> None:
        """Queued behind what they wrote before, and known by its card, so a second
        press does nothing."""
        ack()
        call = int(body["actions"][0]["value"])
        user_id = body["user"]["id"]
        add(
            key=f"run_call:{call}:{user_id}",
            user_id=user_id,
            kind="run_call",
            payload={
                "call": call,
                "channel": body["channel"]["id"],
                "thread_ts": body["message"].get("thread_ts", ""),
            },
        )

    @app.action("drop_call")
    def on_drop_call(ack: Ack, body: Body) -> None:
        ack()
        user_id = body["user"]["id"]
        call = store.waiting_call(user_id)
        if call and str(call.id) == body["actions"][0]["value"]:
            store.drop_waiting_calls(user_id)
            confirm(
                key=f"call_dropped:{call.id}",
                channel=body["channel"]["id"],
                thread_ts=body["message"].get("thread_ts", ""),
                text="All right, I won't.",
            )

    @app.action("allow_place")
    def on_allow_place(ack: Ack, body: Body) -> None:
        ack()
        if not _is_allowed(jobs, body):
            return
        place, user_id = body["actions"][0]["value"], body["user"]["id"]
        jobs.allow_place(place)
        wake()
        jobs.show_home(user_id)
        confirm(
            key=f"allowed:{place}:{_moment(body)}",
            channel=slack.open_dm(user_id),
            text=f"All right, I may now use {place}.",
        )

    @app.action("picked_questions")
    def on_pick_question(ack: Ack) -> None:
        ack()  # read when they press the button

    @app.action("suggest_questions")
    def on_suggest_questions(ack: Ack, body: Body) -> None:
        ack()
        if not _is_allowed(jobs, body):
            return
        user_id = body["user"]["id"]
        add(
            key=f"questions:{user_id}:{_moment(body)}",
            user_id=user_id,
            kind="suggest_questions",
        )
        confirm(
            key=f"questions_soon:{user_id}:{_moment(body)}",
            channel=slack.open_dm(user_id),
            text="I'm looking for good questions in your handbook. That can take a few "
            "minutes.",
        )

    @app.action("save_questions")
    def on_save_questions(ack: Ack, body: Body) -> None:
        ack()
        if not _is_allowed(jobs, body):
            return
        user_id, action = body["user"]["id"], body["actions"][0]
        state = body.get("state", {}).get("values", {})
        boxes = state.get("questions", {}).get("picked_questions", {})
        picked = [int(o["value"]) for o in boxes.get("selected_options") or []]
        count = jobs.save_questions(int(action["value"]), picked)
        jobs.show_home(user_id)
        confirm(
            key=f"questions_saved:{action['value']}:{_moment(body)}",
            channel=slack.open_dm(user_id),
            text=f"Saved. {count} of your own questions are in the test from now on. To "
            "try them on the AI I use today, press Test the AI on my Home tab."
            if count
            else "There's a newer list of questions, so please pick from that one."
            if count is None
            else "All right, none of your own questions are in the test.",
        )

    @app.action("test_model")
    def on_test_model(ack: Ack, body: Body) -> None:
        ack()
        if not _is_allowed(jobs, body):
            return
        user_id = body["user"]["id"]
        services.switch.test_again()
        jobs.show_home(user_id)
        confirm(
            key=f"test:{_moment(body)}",
            channel=slack.open_dm(user_id),
            text=f"I'll test {services.switch.new_name} now, between people's messages. "
            "That can take half an hour, and I'll tell you how it went.",
        )

    @app.action("use_model")
    def on_use_model(ack: Ack, body: Body) -> None:
        ack()
        if not _is_allowed(jobs, body):
            return
        which, user_id = body["actions"][0]["value"], body["user"]["id"]
        name = services.switch.new_name
        is_done = services.switch.use_anyway(which)
        jobs.show_home(user_id)
        confirm(
            key=f"use:{which}:{_moment(body)}",
            channel=slack.open_dm(user_id),
            text=f"All right, I use {name} from now on."
            if is_done
            else f"The settings have changed since then, so I'm still using "
            f"{services.switch.in_use}.",
        )

    @app.action("answer_question")
    def on_answer_question(ack: Ack, body: Body, client: WebClient) -> None:
        ack()
        if not _is_allowed(jobs, body):
            return
        question = store.question(int(body["actions"][0]["value"]))
        if question is None or question.answer is not None:
            slack.post(
                channel=body["channel"]["id"],
                text="That question is already dealt with.",
            )
            return
        _open(client, body, views.answer_form(question))

    @app.action("start_over")
    def on_start_over(ack: Ack, body: Body) -> None:
        ack()
        user_id = body["user"]["id"]
        add(key=f"restart:{user_id}:{_moment(body)}", user_id=user_id, kind="restart")

    @app.action("delete_my_data")
    def on_delete(ack: Ack, body: Body) -> None:
        ack()
        user_id = body["user"]["id"]
        add(key=f"erase:{user_id}:{_moment(body)}", user_id=user_id, kind="erase")

    @app.action("forget_conversation")
    def on_forget_conversation(ack: Ack, body: Body) -> None:
        ack()
        user_id = body["user"]["id"]
        add(
            key=f"forget:{user_id}:{_moment(body)}",
            user_id=user_id,
            kind="forget_conversation",
        )

    @app.action("forget_fact")
    def on_forget_fact(ack: Ack, body: Body) -> None:
        ack()
        user_id = body["user"]["id"]
        store.forget_fact(user_id, body["actions"][0]["value"])
        jobs.show_home(user_id)

    @app.action("check_in_continue")
    def on_carry_on(ack: Ack, body: Body) -> None:
        ack()
        channel, ts = body["channel"]["id"], body["message"]["ts"]
        thread_ts = body["message"].get("thread_ts", "")
        add(
            key=f"carry_on:{channel}:{ts}",
            user_id=body["user"]["id"],
            kind="message",
            payload={
                "channel": channel,
                "ts": ts,
                "thread_ts": thread_ts,
                "text": CARRY_ON,
            },
        )

    @app.action("check_in_stop")
    def on_no_check_ins(ack: Ack, body: Body) -> None:
        ack()
        store.update_person(body["user"]["id"], check_ins_off=True)
        confirm(
            key=f"check_ins_off:{body['message']['ts']}",
            channel=body["channel"]["id"],
            text="All right, no more check-ins. I'm here whenever you write.",
        )

    @app.action("post_introduction")
    def on_post_introduction(ack: Ack, body: Body) -> None:
        ack()
        draft = int(body["actions"][0]["value"])
        add(
            key=f"introduction:{draft}",
            user_id=body["user"]["id"],
            kind="introduction",
            payload={"draft": draft},
        )

    @app.action("discard_introduction")
    def on_discard_introduction(ack: Ack, body: Body) -> None:
        ack()
        draft = store.introduction(int(body["actions"][0]["value"]))
        if draft and draft.user_id == body["user"]["id"]:
            store.move_introduction(draft.id, old="draft", new="discarded")
            confirm(
                key=f"introduction_discarded:{draft.id}",
                channel=body["channel"]["id"],
                thread_ts=body["message"].get("thread_ts", ""),
                text="Fine, I won't post it.",
            )

    @app.action("rate_answer")
    def on_rate(ack: Ack, body: Body) -> None:
        ack()
        rating, _, key = body["actions"][0]["value"].partition(":")
        store.add_feedback(
            message_key=key, user_id=body["user"]["id"], good=rating == "good"
        )

    # --- Forms ---

    @app.view("setup")
    def on_setup(ack: Ack, body: Body) -> None:
        values = body["view"]["state"]["values"]
        form = views.read_setup_form(values)
        if form["website"] and not form["website"].startswith(("http://", "https://")):
            ack(
                response_action="errors",
                errors={"website": "Start with https://, like https://example.org"},
            )
            return
        user_id = body["user"]["id"]
        slots = {name: moment.isoformat() for name, moment in form["slots"].items()}
        shown = [b.removeprefix("slot_") for b in values if b.startswith("slot_")]
        add(
            key=f"setup:{body['view']['id']}",
            user_id=user_id,
            kind="setup",
            payload={**form, "slots": slots, "slots_shown": shown},
        )
        ack()

    @app.view("tool")
    def on_tool(ack: Ack, body: Body) -> None:
        if not _is_allowed(jobs, body):
            ack()
            return
        server, tool, pin = json.loads(body["view"]["private_metadata"])
        values = body["view"]["state"]["values"]
        state = values["state"]["value"]["selected_option"]["value"]
        approval = Approval(
            server,
            tool,
            pin,
            for_everyone=state == "everyone",
            only_looks=bool(values["looks"]["value"].get("selected_options")),
        )
        user_id = body["user"]["id"]
        if state == "off":
            store.switch_off(server, tool)
        else:
            try:
                services.plugins.approve(approval, by=user_id)
            except PluginError as e:
                ack(response_action="errors", errors={"state": str(e)})
                return
        ack()
        jobs.show_home(user_id)

    @app.view("answer")
    def on_answer(ack: Ack, body: Body) -> None:
        view = body["view"]
        values = view["state"]["values"]
        question = store.question(int(view["private_metadata"]))
        answer = values["answer"]["value"]["value"].strip()
        saved_as = values["question"]["value"]["value"].strip()
        saved_answer = (values["saved_answer"]["value"].get("value") or "").strip()
        is_shared = bool(values["share"]["value"].get("selected_options"))
        if is_shared and question:
            try:
                asker = slack.user(question.user_id)
            except (SlackClientError, OSError) as e:
                logger.warning("Couldn't look up who asked: %s", e)
                again = "Slack didn't answer. Press Send once more."
                ack(response_action="errors", errors={"answer": again})
                return
            errors = {
                block: f"Others will read this, and it has {asker.name}'s name in it."
                for block, words in (
                    ("question", saved_as),
                    ("saved_answer", saved_answer or answer),
                )
                if has_name(f"{asker.name} {asker.real_name}", words)
            }
            if errors:
                ack(response_action="errors", errors=errors)
                return
        add(
            key=f"answer:{view['id']}",
            # In the asker's own line of jobs, so it doesn't cut into a conversation
            user_id=question.user_id if question else SYSTEM,
            kind="question_answered",
            payload={
                "question": int(view["private_metadata"]),
                "by": body["user"]["id"],
                "answer": answer,
                "saved_as": saved_as,
                "saved_answer": saved_answer,
                "share": is_shared,
            },
        )
        ack()

    @app.error
    def on_error(error: Exception) -> None:
        logger.error("A listener failed", exc_info=error)

    return app


def _open(client: WebClient, body: Body, view: Body) -> None:
    """Show a form. A press works for one form, once, and only for three seconds."""
    try:
        client.views_open(trigger_id=body["trigger_id"], view=view)
    except SlackApiError as e:
        if "trigger" not in str(e.response.get("error")):
            raise
        logger.info("Too late or already opened: %s", e.response.get("error"))


def _setup_form(services: Services, user_id: str) -> Body:
    store = services.store
    return views.setup_form(
        store.setup(),
        store.slots()[: views.MAX_SLOTS],
        suggested_name=store.get("team_name", ""),
        user_id=user_id,
        uses=services.places.uses,
    )


def _is_allowed(jobs: Jobs, body: Body) -> bool:
    """These controls are only shown to coordinators, but a press proves nothing."""
    return jobs.is_coordinator(body["user"]["id"])


def _moment(body: Body) -> str:
    """Tells one press from another. Slack repeats it if it sends the press again."""
    return str(body["actions"][0].get("action_ts") or body["trigger_id"])
