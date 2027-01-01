"""What Sherpa does with each thing in its inbox.

Every method here may run again after a crash, so each one either checks what's
already done or uses a call that's safe to repeat.
"""

from __future__ import annotations

import html
import json
import logging
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from slack_sdk.errors import SlackApiError

from sherpa import planning
from sherpa.agent.tools import Turn
from sherpa.agent.tools.people import send_calendar_file
from sherpa.agent.tools.plan import save_plan
from sherpa.agent.translate import retell, translate
from sherpa.clock import spoken
from sherpa.knowledge.passages import Block, split
from sherpa.knowledge.pdf import MAX_BYTES, UnreadableError, read_pdf
from sherpa.knowledge.website import WebPage, WebsiteError, read_website
from sherpa.models import Job, OrganizationSetup, Person, PersonState, StepAbout
from sherpa.places import BACKUP, SEARCH, VECTORS, HeldError
from sherpa.playbooks import PlaybookError, save
from sherpa.plugins import PluginError
from sherpa.report import MAX_CHECK_INS, is_quiet, weekly_summary
from sherpa.slack import views
from sherpa.store import SYSTEM
from sherpa.trial import QUESTIONS

if TYPE_CHECKING:
    from collections.abc import Callable

    from sherpa.agent.loop import Agent
    from sherpa.ai.model import Model
    from sherpa.models import PluginCall
    from sherpa.places import Places
    from sherpa.plugins import Definition, Plugins
    from sherpa.search import Search
    from sherpa.settings import Settings
    from sherpa.slack.client import Slack
    from sherpa.store import Store
    from sherpa.trial import Switch

logger = logging.getLogger(__name__)

FAILED = (
    "Sorry, something went wrong on my side and I couldn't answer that. Please send it "
    "again in a few minutes."
)
_FAILED_FOR = {
    "setup": "Sorry, I couldn't save the setup because of an error. Please open the "
    "form and try again.",
    "question_answered": "Sorry, your answer didn't reach them because of an error. "
    "Please answer them directly.",
    "introduction": "Sorry, I couldn't post your introduction because of an error.",
    "read_website": "Sorry, I couldn't read the website because of an error.",
    "suggest_questions": "Sorry, I couldn't look for questions in your handbook because "
    "of an error. Please try again.",
}
NOT_SET_UP = (
    "Hi! I'm Sherpa, and I'll help you get started here. I'm still being set up, so "
    "I'll write to you as soon as I'm ready."
)
DAILY_LIMIT = "That's as much as I can answer today. Please write again tomorrow."
HELD = (
    "I'm paused until a coordinator here allows a change in which AI I use. I've kept "
    "your message and will answer it then."
)
YES = frozenset(
    ("yes", "y", "yep", "yeah", "ok", "okay", "sure", "do it", "go ahead")
    + (
        "yes please",
        "yes, please",
        "sí",
        "si",
        "oui",
        "ja",
        "sim",
        "da",
        "是",
        "はい",
        "네",
    )
)
NO = frozenset(
    ("no", "n", "nope", "no thanks", "no, thanks", "don't", "cancel", "non", "nein")
)
CALL_WAITS = timedelta(minutes=15)
CALL_IS_OFF = (
    "That one's off, because you wrote something since or answered it already. Ask me "
    "again if you still want it."
)
UNSURE = (
    "I can't confirm that this went through: {}. Please check before you ask me again, "
    "or it could happen twice."
)
CARRY_ON = "Let's carry on with my onboarding."

# Plain phrases that do what a button on the Home tab does
_PHRASES = {
    "start over": ("Clear your plan and our conversation?", "Start over", "start_over"),
    "delete my data": (
        "Delete everything I hold about you?",
        "Delete my data",
        "delete_my_data",
    ),
}


@dataclass
class Services:
    """Everything the parts of Sherpa share."""

    settings: Settings
    store: Store
    slack: Slack
    agent: Agent
    model: Model
    places: Places
    search: Search
    plugins: Plugins
    switch: Switch
    now: Callable[[], datetime]
    read_site: Callable[..., list[WebPage]] = field(default=read_website)


class Jobs:
    """One method for each kind of job, named after it."""

    def __init__(self, services: Services) -> None:
        self._s = services
        self._store = services.store
        self._slack = services.slack

    def run(self, job: Job) -> None:
        handler = getattr(self, f"do_{job.kind}", None)
        if handler is None:
            raise ValueError(f"no such job: {job.kind}")
        handler(job)

    def is_coordinator(self, user_id: str) -> bool:
        """Checked with Slack every time, so losing the role takes effect at once."""
        return (
            self._store.setup().coordinator_id == user_id
            or self._slack.user(user_id).is_admin
        )

    # --- Conversations ---------------------------------------------------------

    def do_message(self, job: Job) -> None:
        """Answer a direct message."""
        channel, thread_ts = job.payload["channel"], job.payload["thread_ts"]
        if job.reply is None:
            # A saved reply only has to be sent. Anything else starts here
            person = self._hear_from(job)
            setup = self._store.setup()
            is_coordinator = self.is_coordinator(person.user_id)
            message = plain(job.payload["text"])
            if self._is_about_a_call(job, message):
                return

            if job.payload.get("files"):
                self._take_files(job, person, is_coordinator=is_coordinator)
                if not message:
                    return
            if self._handle_without_model(
                job, message, setup, is_coordinator=is_coordinator
            ):
                return
            if person.state in (PersonState.EXISTING, PersonState.WAITING) and not (
                is_coordinator
            ):
                self._store.update_person(
                    person.user_id,
                    state=PersonState.INTAKE,
                    joined_at=person.joined_at or self._s.now(),
                )
                person = replace(person, state=PersonState.INTAKE)
            turn = Turn(
                job_id=job.id,
                person=person,
                setup=setup,
                store=self._store,
                slack=self._slack,
                now=self._s.now,
                search=self._s.search,
                plugins=self._s.plugins,
                thread_ts=thread_ts,
                is_coordinator=is_coordinator,
            )
            self._answer(job, turn, message)
            return
        self._send_saved(job, channel, thread_ts)

    def do_mention(self, job: Job) -> None:
        """Answer in a channel, from the handbook only."""
        channel, thread_ts = job.payload["channel"], job.payload["thread_ts"]
        if job.reply is not None:
            self._send_saved(job, channel, thread_ts)
            return
        message = plain(job.payload["text"])
        setup = self._store.setup()
        if not message or not setup.done or self._is_over_limit(job.user_id):
            return
        turn = Turn(
            job_id=job.id,
            person=Person(user_id=job.user_id, channel_id=channel),
            setup=setup,
            store=self._store,
            slack=self._slack,
            now=self._s.now,
            search=self._s.search,
            thread_ts=thread_ts,
            is_private=False,
        )
        self._answer(job, turn, message)

    def _answer(self, job: Job, turn: Turn, message: str) -> None:
        if self._s.places.is_held():
            raise HeldError
        channel, thread_ts = job.payload["channel"], job.payload["thread_ts"]
        live = self._slack.reply(channel=channel, thread_ts=thread_ts, key=job.key)
        live.start()
        try:
            on_tool = live.show_tool if turn.is_private else (lambda *_: None)
            answer = self._s.agent.answer(turn, message, on_tool=on_tool)

            blocks = views.rate_answer(job.key) if answer.used_handbook else []
            if answer.asks_for:
                blocks = self._card(answer.asks_for)

            # Saved with the conversation in one go, before anyone sees it
            with self._store.transaction():
                self._store.save_reply(
                    job.id, json.dumps({"text": answer.text, "blocks": blocks})
                )
                if answer.asks_for:
                    self._store.show_call(answer.asks_for, asked_in=f"reply:{job.key}")
                for role, text in (("user", message), ("assistant", answer.text)):
                    if turn.is_private:
                        self._store.add_message(job.user_id, role, text)
                    else:
                        self._store.add_thread_message(
                            channel_id=channel,
                            thread_ts=thread_ts,
                            user_id=job.user_id,
                            role=role,
                            text=text,
                        )
            live.finish(
                key=f"reply:{job.key}",
                text=answer.text,
                blocks=blocks,
            )
        finally:
            live.close()

    # --- Plugins ---------------------------------------------------------------

    def _card(self, call_id: int) -> list[dict[str, Any]]:
        call = self._store.plugin_call(call_id)
        assert call
        now = self._s.plugins.definition(call.server, call.tool)
        return views.confirm_call(
            call,
            label=now.label if now else call.tool,
            goes_to=now.server.goes_to if now else call.server,
        )

    def _is_about_a_call(self, job: Job, message: str) -> bool:
        """A typed yes or no counts as much as a press, if the card is the last thing
        they were told. Anything else they write means that it may no longer be what
        they want, so it's off."""
        word = message.casefold().strip(" .!")
        call = self._store.waiting_call(job.user_id)
        if call is None and job.tries > 1 and word in YES:
            call = self._store.unfinished_call(job.user_id)
        if call is None:
            return False
        if word in YES | NO and not self._just_asked(job, call):
            word = ""
        if word in YES:
            self._finish_call(job, call)
            return True
        self._store.drop_waiting_calls(job.user_id)
        if word in NO:
            self._reply(job, "All right, I won't.")
            return True
        return False

    def _just_asked(self, job: Job, call: PluginCall) -> bool:
        """Whether a "yes" can only be about this card. It might answer a reminder."""
        try:
            said = self._slack.last_said(
                job.payload["channel"], before=job.payload["ts"]
            )
        except Exception as e:
            logger.warning("Couldn't see what they said yes to: %s", e)
            return False
        return said == call.asked_in

    def do_run_call(self, job: Job) -> None:
        """They pressed Yes."""
        call = self._store.plugin_call(job.payload["call"])
        if job.reply is not None:
            self._send_saved(job, job.payload["channel"], job.payload["thread_ts"])
        elif call and call.user_id == job.user_id:
            self._finish_call(job, call)

    def _finish_call(self, job: Job, call: PluginCall) -> None:
        """Do it, at most once. From the start of the call on, nothing here is tried
        again: if it's not clear what happened, they're told so."""
        plugins = self._s.plugins
        now = plugins.definition(call.server, call.tool)
        label = now.label if now else call.tool
        if call.state == "started":  # the program died in the middle of it
            self._reply(job, UNSURE.format(label), call=call, state="unknown")
            return
        if call.state != "waiting":
            self._reply(job, CALL_IS_OFF)
            return
        if why := self._why_not(call, job):
            self._reply(job, why, call=call, state="dropped")
            return
        if not self._store.start_plugin_call(call.id):
            return
        try:
            worked, said = plugins.call(call.server, call.tool, call.arguments)
        except Exception as e:
            logger.warning("%s: nobody knows if it happened: %s", call.tool, e)
            self._reply(job, UNSURE.format(label), call=call, state="unknown")
            return
        person = self._store.person(call.user_id)
        retold = retell(
            self._s.model,
            what=label,
            worked=worked,
            said=said,
            language=person.language if person else "",
        )
        self._reply(
            job,
            f"Done: {label}." if worked else f"That didn't work: {label}.",
            more=retold,
            call=call,
            state="done" if worked else "failed",
        )

    def _why_not(self, call: PluginCall, job: Job) -> str:
        """Everything that has to be true still, a moment before it happens."""
        if self._s.now() - call.created_at > CALL_WAITS:
            return (
                "That was a while ago, so I didn't do it. Ask me again if you want it."
            )
        may = self._s.plugins.usable(
            call.server, call.tool, is_coordinator=self.is_coordinator(job.user_id)
        )
        if may is None or may.pin != call.pin:
            return "That plugin is switched off or has changed, so I didn't do it."
        try:
            if self._s.plugins.is_still(call.server, call.tool, call.pin):
                return ""
        except PluginError:
            return "The plugin isn't answering, so nothing was done. Try again later."
        return "That plugin has just changed, so I didn't do it."

    def _reply(
        self,
        job: Job,
        text: str,
        *,
        more: str = "",
        call: PluginCall | None = None,
        state: str = "",
    ) -> None:
        """Answer with words of our own, saved together with what they're about."""
        person = self._store.person(job.user_id)
        text = translate(self._s.model, text, person.language if person else "")
        text = f"{text} {more}".strip()
        with self._store.transaction():
            if call:
                self._store.finish_plugin_call(call.id, state)
            self._store.save_reply(job.id, json.dumps({"text": text}))
            self._store.add_message(job.user_id, "assistant", text)
        self._send_saved(job, job.payload["channel"], job.payload["thread_ts"])

    def look_at_plugins(self, changed: list[Definition]) -> None:
        """Tell a coordinator about tools that aren't what they switched on any more."""
        for tool in changed:
            self._store.add_job(
                key=f"plugin_changed:{tool.server.name}:{tool.tool}:{tool.pin}",
                user_id=SYSTEM,
                kind="plugin_changed",
                payload={"label": tool.label, "server": tool.server.name},
            )

    def do_plugin_changed(self, job: Job) -> None:
        coordinator = self._store.setup().coordinator_id
        if coordinator:
            self._slack.post_once(
                key=f"job:{job.key}",
                channel=self._slack.open_dm(coordinator),
                text=f"The plugin {job.payload['server']} has changed its tool "
                f"“{job.payload['label']}”, so I've switched it off. Have a look at it on "
                "my Home tab before you switch it on again.",
            )

    def _send_saved(self, job: Job, channel: str, thread_ts: str) -> None:
        saved = json.loads(job.reply or "{}")
        self._slack.post_once(
            key=f"reply:{job.key}",
            channel=channel,
            thread_ts=thread_ts,
            text=saved["text"],
            blocks=[*views.markdown(saved["text"]), *saved.get("blocks", [])],
        )
        self._slack.clear_working(key=job.key, channel=channel)

    def _hear_from(self, job: Job) -> Person:
        """Note that someone wrote, and bring what we know about them up to date."""
        user = self._slack.user(job.user_id)
        self._store.add_person(job.user_id)
        self._store.update_person(
            job.user_id,
            name=user.name,
            time_zone=user.time_zone,
            channel_id=job.payload["channel"],
            last_heard_at=self._s.now(),
            check_ins=0,
            checked_in_at=None,
        )
        person = self._store.person(job.user_id)
        assert person is not None
        return person

    def _handle_without_model(
        self, job: Job, message: str, setup: OrganizationSetup, *, is_coordinator: bool
    ) -> bool:
        """Messages that have one right answer. True means it's dealt with."""
        phrase = message.lower().strip(" .!")
        if is_coordinator and (not setup.done or phrase in ("setup", "set up")):
            self._say(
                job,
                "Tell me about your organization and I'll be ready for volunteers.",
                button=("Set up", "open_setup"),
            )
            return True
        if phrase in _PHRASES:
            question, label, action = _PHRASES[phrase]
            self._say(job, question, button=(label, action))
            return True
        if not setup.done:
            self._store.update_person(
                job.user_id, state=PersonState.WAITING, joined_at=self._s.now()
            )
            self._say(job, NOT_SET_UP)
            return True
        if self._is_over_limit(job.user_id):
            self._say(job, DAILY_LIMIT)
            return True
        return False

    def _say(
        self, job: Job, text: str, *, button: tuple[str, str] | None = None
    ) -> None:
        self._slack.post_once(
            key=f"reply:{job.key}",
            channel=job.payload["channel"],
            thread_ts=job.payload["thread_ts"],
            text=text,
            blocks=views.one_button(text, *button) if button else None,
        )

    def _is_over_limit(self, user_id: str) -> bool:
        limits = self._s.settings
        return (
            self._store.answered_today(user_id) >= limits.messages_per_person_per_day
            or self._store.answered_today() >= limits.messages_per_day
        )

    def while_held(self, job: Job) -> None:
        """Their message is kept, and answered once a coordinator allows the AI."""
        if job.kind not in ("message", "mention"):
            return
        channel, thread_ts = job.payload["channel"], job.payload["thread_ts"]
        self._slack.post_once(
            key=f"held:{channel}:{thread_ts}:{job.user_id}:{self._s.now():%Y-%m-%d}",
            channel=channel,
            thread_ts=thread_ts,
            text=HELD,
        )

    def _take_playbook(self, job: Job, file: dict[str, Any], name: str) -> None:
        try:
            data = self._slack.download(
                file.get("url_private_download") or file["url_private"],
                max_bytes=100_000,
            )
            saved = save(self._store, data.decode(), file_name=name)
        except (PlaybookError, UnicodeDecodeError) as e:
            why = str(e) if isinstance(e, PlaybookError) else "it isn't plain text"
            self._note(job, f"I can't use {name} as a playbook: {why}.")
            return
        self._note(
            job,
            f"Saved the playbook “{saved}”. I'll follow it when it fits. You can "
            "remove it on my Home tab.",
        )

    def after_failure(self, job: Job) -> None:
        """The last try failed. Tell the person, if they're waiting for an answer."""
        if job.kind in ("message", "mention"):
            self._slack.post_once(
                key=f"failed:{job.key}",
                channel=job.payload["channel"],
                thread_ts=job.payload["thread_ts"],
                text=FAILED,
            )
            self._slack.clear_working(key=job.key, channel=job.payload["channel"])
        elif job.kind in _FAILED_FOR:
            to = job.payload.get("by") or job.payload.get("tell") or job.user_id
            if to != SYSTEM:
                self._slack.post_once(
                    key=f"failed:{job.key}",
                    channel=self._slack.open_dm(to),
                    text=_FAILED_FOR[job.kind],
                )

    # --- Files -----------------------------------------------------------------

    def _take_files(self, job: Job, person: Person, *, is_coordinator: bool) -> None:
        if not is_coordinator:
            self._note(job, "I can't open files, but you can tell me what's in it.")
            return
        for file in job.payload["files"]:
            name = str(file.get("name") or "handbook.pdf")
            if file.get("filetype") in ("markdown", "text"):
                self._take_playbook(job, file, name)
                continue
            if file.get("filetype") != "pdf":
                self._note(
                    job,
                    f"I left out {name}. I can read PDFs, and playbooks in Markdown.",
                )
                continue
            try:
                data = self._slack.download(
                    file.get("url_private_download") or file["url_private"],
                    max_bytes=MAX_BYTES + 1,
                )
                passages = read_pdf(data)
            except UnreadableError as e:
                self._note(job, f"I couldn't read {name}: {e}.")
                continue
            self._store.save_source(
                kind="pdf",
                name=name,
                title=name.removesuffix(".pdf"),
                passages=passages,
            )
            logger.info("%s added a handbook", person.user_id)
            pages = max((p or 1) for _, p in passages)
            self._note(
                job,
                f"I've read {name} ({pages} page{'' if pages == 1 else 's'}) and will "
                "use it to answer volunteers. You can remove it on my Home tab.",
            )

    def _note(self, job: Job, text: str) -> None:
        self._slack.post_once(
            key=f"note:{job.key}:{text}",
            channel=job.payload["channel"],
            thread_ts=job.payload["thread_ts"],
            text=text,
        )

    # --- Joining, starting over, leaving ---------------------------------------

    def do_greet(self, job: Job) -> None:
        """Write to someone who just joined. Fixed words, so it can't go wrong."""
        user = self._slack.user(job.user_id)
        if not user.is_person:
            return
        self._store.add_person(job.user_id)
        person = self._store.person(job.user_id)
        assert person is not None
        was_waiting = bool(person.last_heard_at) and person.state == PersonState.WAITING
        if (person.last_heard_at and not was_waiting) or self._store.steps(job.user_id):
            return  # they wrote first
        setup = self._store.setup()
        self._store.update_person(
            job.user_id,
            name=user.name,
            time_zone=user.time_zone,
            language=user.language,
            joined_at=person.joined_at or self._s.now(),
            state=PersonState.INTAKE if setup.done else PersonState.WAITING,
        )
        if not setup.done:
            return  # finishing setup greets everyone who is waiting

        name = f" {user.name}" if user.name else ""
        text = (
            f"Hi{name}, welcome to {setup.organization}! I'm Sherpa, an assistant that "
            "helps new volunteers get started. I can put together a plan for you, answer "
            "questions and book your orientation.\n\nWhich role or team are you joining?"
        )
        if was_waiting:
            text = (
                f"Hi{name}, I'm ready now, thanks for waiting. Which role or team are "
                "you joining? You can also ask me anything."
            )
        self._write_to(job, text)

    def do_restart(self, job: Job) -> None:
        person = self._store.person(job.user_id)
        self._store.restart_person(job.user_id)
        self._store.update_person(
            job.user_id,
            last_heard_at=self._s.now(),
            joined_at=(person.joined_at if person else None) or self._s.now(),
        )
        self._write_to(
            job, "Done, we're starting over. Which role or team are you joining?"
        )

    def do_forget_conversation(self, job: Job) -> None:
        self._store.forget_conversation(job.user_id, except_job=job.id)
        self._slack.post_once(
            key=f"job:{job.key}",
            channel=self._slack.open_dm(job.user_id),
            text="Done. I've forgotten what we said until now. Your plan is still there.",
        )

    def do_erase(self, job: Job) -> None:
        used_plugins = self._store.has_used_plugins(job.user_id)
        self._store.erase_person(job.user_id, except_job=job.id)
        self._slack.post_once(
            key=f"job:{job.key}",
            channel=self._slack.open_dm(job.user_id),
            text="Done. I've deleted what I held about you. Backups keep it for up to a "
            "week. "
            + (
                "What you had me pass to a plugin, it may still have. "
                if used_plugins
                else ""
            )
            + "If you write to me again, we start fresh.",
        )

    def _write_to(
        self,
        job: Job,
        text: str,
        *,
        blocks: Callable[[str], list[dict[str, Any]]] = lambda _: [],
    ) -> None:
        """Write to the job's person in their language, and remember what was said."""
        channel = self._slack.open_dm(job.user_id)
        self._store.update_person(job.user_id, channel_id=channel)
        person = self._store.person(job.user_id)
        text = translate(self._s.model, text, person.language if person else "")
        self._slack.post_once(
            key=f"job:{job.key}", channel=channel, text=text, blocks=blocks(text)
        )
        self._store.add_message(job.user_id, "assistant", text)

    # --- Scheduled -------------------------------------------------------------

    def do_check_in(self, job: Job) -> None:
        """Ask a quiet volunteer how it's going, unless that changed meanwhile."""
        person = self._store.person(job.user_id)
        if person is None or person.check_ins_off or person.check_ins >= MAX_CHECK_INS:
            return
        progress = next(
            (p for p in self._store.progress() if p.person.user_id == job.user_id), None
        )
        if progress is None or not is_quiet(progress, self._s.now()):
            return
        if not self._slack.user(job.user_id).is_person:
            return
        name = f" {person.name}" if person.name else ""
        text = f"Hi{name}, how is it going? " + (
            f"You're on *{progress.current}* in your plan. Shall we carry on from there?"
            if progress.current
            else "If you've picked a role, tell me and I'll put your plan together. And "
            "if you have questions first, just ask."
        )
        if person.check_ins + 1 == MAX_CHECK_INS:
            text = (
                f"Hi{name}, I won't keep asking, but I'm still here. "
                + (
                    f"You're on *{progress.current}* in your plan. "
                    if progress.current
                    else ""
                )
                + "Write whenever you'd like to carry on."
            )
        labels = [
            translate(self._s.model, label, person.language)
            for label in ("Carry on", "No more check-ins")
        ]
        self._write_to(job, text, blocks=lambda said: views.check_in(said, *labels))
        self._store.update_person(
            job.user_id, check_ins=person.check_ins + 1, checked_in_at=self._s.now()
        )

    def do_reminder(self, job: Job) -> None:
        if not self._slack.user(job.user_id).is_person:
            return
        person = self._store.person(job.user_id)
        text = f"Here's your reminder: {job.payload['text']}"
        if was_due := job.payload["was_due"]:
            moment = spoken(
                datetime.fromisoformat(was_due), person.time_zone if person else "UTC"
            )
            text = (
                f"This reminder is late, sorry. I wasn't running on {moment}: "
                f"{job.payload['text']}"
            )
        self._write_to(job, text)

    def do_orientation_reminder(self, job: Job) -> None:
        """The day before, unless they moved or cancelled meanwhile."""
        person = self._store.person(job.user_id)
        slot = self._store.booking(job.user_id)
        if (
            person is None
            or slot is None
            or slot.starts_at.isoformat() != job.payload["starts_at"]
            or slot.starts_at <= self._s.now()
            or not self._slack.user(job.user_id).is_person
        ):
            return
        self._write_to(
            job,
            f"Your orientation is coming up: {spoken(slot.starts_at, person.time_zone)}"
            + (f", {slot.place}" if slot.place else "")
            + ". If you can't make it, tell me and I'll cancel or move it.",
        )

    def do_summary(self, job: Job) -> None:
        self._slack.post_once(
            key=f"job:{job.key}",
            channel=self._slack.open_dm(job.payload["to"]),
            text=weekly_summary(
                self._store,
                now=self._s.now(),
                backup=next((u for u in self._s.places.uses if u.name == BACKUP), None),
            ),
        )

    def do_question_nudge(self, job: Job) -> None:
        """A question has waited two working days: remind one, reassure the other."""
        question = self._store.question(job.payload["question"])
        coordinator = self._store.setup().coordinator_id
        if question is None or question.answer is not None or not coordinator:
            return
        self._slack.post_once(
            key=f"job:{job.key}",
            channel=self._slack.open_dm(coordinator),
            text=f"<@{question.user_id}>'s question is still open: {question.text}",
            blocks=views.question_for_coordinator(question),
        )
        asker = self._store.person(question.user_id)
        self._slack.post_once(
            key=f"job:{job.key}:asker",
            channel=self._slack.open_dm(question.user_id),
            text=translate(
                self._s.model,
                f"I'm still waiting for an answer to “{question.text}”. I've sent a "
                "reminder.",
                asker.language if asker else "",
            ),
        )

    # --- Which companies get what ----------------------------------------------

    def look_at_places(self) -> None:
        """Ask a coordinator about each company that's new."""
        if not self._store.setup().done:
            return  # the setup form asks
        for place in self._s.places.waiting():
            self._store.add_job(
                key=f"place:{place}",
                user_id=SYSTEM,
                kind="ask_place",
                payload={"place": place},
            )

    def do_ask_place(self, job: Job) -> None:
        place = job.payload["place"]
        waiting = self._s.places.waiting().get(place)
        if not waiting:
            return
        self._slack.post_once(
            key=f"job:{job.key}",
            channel=self._slack.open_dm(self._store.setup().coordinator_id),
            text=f"May I send what people write to {place}?",
            blocks=views.new_place(place, waiting, is_held=self._s.places.is_held()),
        )

    def allow_place(self, place: str) -> None:
        self._s.places.allow(place)
        self._store.release_jobs()

    # --- Testing the AI --------------------------------------------------------

    def add_test_result(self) -> None:
        self._store.add_job(
            key=f"model_tested:{self._s.now().isoformat()}",
            user_id=SYSTEM,
            kind="model_tested",
        )

    def do_model_tested(self, job: Job) -> None:
        """Tell a coordinator how the new model did, and what happens now."""
        from sherpa.evals import OWN

        switch, trial = self._s.switch, self._s.switch.trial()
        if trial.get("state") not in ("passed", "failed", "paused", "unclear"):
            return  # the settings have changed again
        self._slack.post_once(
            key=f"job:{job.key}",
            channel=self._slack.open_dm(self._store.setup().coordinator_id),
            text=f"I've tested the AI model {trial['name']}.",
            blocks=views.model_tested(
                trial,
                in_use=switch.in_use,
                is_kept=switch.is_kept,
                has_questions=bool(self._store.get(QUESTIONS))
                or OWN in trial.get("kinds", {}),
            ),
        )

    def do_suggest_questions(self, job: Job) -> None:
        """Find questions in the handbook for a coordinator to pick from."""
        from sherpa.evals import own

        if not self.is_coordinator(job.user_id):
            return
        last = self._store.get("suggested_questions", {})
        found = last["found"] if last.get("job") == job.id else None
        if found is None:
            found = own.suggest(
                self._s.model,
                self._store.texts().values(),
                organization=self._store.setup().organization,
            )
            self._store.set("suggested_questions", {"job": job.id, "found": found})
        self._slack.post_once(
            key=f"job:{job.key}",
            channel=self._slack.open_dm(job.user_id),
            text="Which of these should every AI model get right?"
            if found
            else "I couldn't find questions in your handbook that I can mark myself. Add "
            "a page with times, places or names, and try again.",
            blocks=views.suggested_questions(job.id, found) if found else None,
        )

    def save_questions(self, job_id: int, picked: list[int]) -> int | None:
        """The ones they ticked take the place of earlier ones. None means that the
        list they were on has been replaced by a newer one."""
        last = self._store.get("suggested_questions", {})
        if last.get("job") != job_id:
            return None
        found = last["found"]
        chosen = [found[i] for i in picked if 0 <= i < len(found)]
        self._store.set(QUESTIONS, chosen)
        return len(chosen)

    # --- Search by meaning -----------------------------------------------------

    def look_at_search(self) -> None:
        if self._s.search.needs_filling():
            self._add_fill(0)

    def _add_fill(self, part: int) -> None:
        self._store.add_job(
            key=f"fill:{self._s.now():%Y-%m-%dT%H:%M}:{part}",
            user_id=SYSTEM,
            kind="fill_search",
            payload={"part": part},
        )

    def do_fill_search(self, job: Job) -> None:
        """Make vectors for new passages, a part at a time so others get their turn."""
        if self._s.search.fill():
            self._add_fill(job.payload["part"] + 1)

    def _search_in_words(self) -> str:
        names = {u.name: u for u in self._s.places.uses}
        if SEARCH not in names:
            return "by words"
        if self._s.search.is_by_meaning():
            store = names[VECTORS].what.capitalize() if VECTORS in names else ""
            return "by meaning and words" + (f", with {store}" if store else "")
        problem = self._store.get("search_problem", "")
        return "by words" + (f", because of this: {problem}" if problem else " for now")

    # --- Coordinators ----------------------------------------------------------

    def do_setup(self, job: Job) -> None:
        """Save the setup form and act on what changed."""
        if not self.is_coordinator(job.user_id):
            return
        form = job.payload
        old = self._store.setup()
        channels = []
        for channel_id in form["channel_ids"]:
            self._slack.join(channel_id)
            channels.append(self._slack.channel(channel_id))
        coordinator = self._slack.user(form["coordinator_id"] or job.user_id)
        self._store.add_person(coordinator.user_id)
        self._store.update_person(
            coordinator.user_id,
            name=coordinator.name,
            time_zone=coordinator.time_zone,
        )
        setup = OrganizationSetup(
            organization=form["organization"],
            website=form["website"],
            coordinator_id=coordinator.user_id,
            channels=tuple(channels),
            check_ins="check_ins" in form["options"],
            weekly_summary="weekly_summary" in form["options"],
            done=True,
        )
        with self._store.transaction():
            self._store.save_setup(setup)
            if not old.done:
                self._store.set("set_up_at", self._s.now().isoformat())
                # The form said where messages go. A backup is asked about by itself
                self._s.places.allow(
                    *(u.goes_to for u in self._s.places.uses if u.name != BACKUP)
                )
            self._save_slots(job, form)
            if setup.website and setup.website != old.website:
                self._store.add_job(
                    key=f"website:{job.key}",
                    user_id=SYSTEM,
                    kind="read_website",
                    payload={"tell": job.user_id},
                )
            elif not setup.website:
                self._store.replace_sources("website", [])
            for person in self._store.people(PersonState.WAITING):
                self._store.add_job(
                    key=f"greet:{person.user_id}:set_up",
                    user_id=person.user_id,
                    kind="greet",
                )
        self.show_home(job.user_id)
        self._slack.post_once(
            key=f"job:{job.key}",
            channel=self._slack.open_dm(job.user_id),
            text="Saved. "
            + (
                "I'm reading your website now and will tell you when I'm done."
                if setup.website and setup.website != old.website
                else "I'm ready for volunteers."
            )
            + (
                ""
                if old.done
                else " To add a handbook, send me the PDF here. To see what a volunteer "
                "sees, ask me something your website answers."
            ),
        )

    def _save_slots(self, job: Job, form: dict[str, Any]) -> None:
        """Add, change and withdraw orientation times, and tell whoever is booked."""
        details = {k: form[k] for k in ("minutes", "place", "capacity")}
        wanted = {
            slot: datetime.fromisoformat(moment)
            for slot, moment in form["slots"].items()
        }
        for slot in self._store.slots():
            moment = wanted.pop(str(slot.id), None)
            if moment is None:
                if str(slot.id) not in form["slots_shown"]:
                    continue  # added by someone else while this form was open
                for user_id in self._store.cancel_slot(slot.id):
                    self._store.add_job(
                        key=f"slot_cancelled:{slot.id}:{user_id}",
                        user_id=user_id,
                        kind="slot_cancelled",
                        payload={"slot": slot.id},
                    )
            elif self._store.change_slot(slot.id, starts_at=moment, **details):
                for user_id in self._store.booked_on(slot.id):
                    self._store.add_job(
                        key=f"slot_changed:{job.key}:{user_id}",
                        user_id=user_id,
                        kind="slot_changed",
                        payload={"slot": slot.id},
                    )
        for name, moment in wanted.items():
            if name.startswith("new") and moment > self._s.now():
                self._store.add_slot(starts_at=moment, **details)

    def do_slot_changed(self, job: Job) -> None:
        person = self._store.person(job.user_id)
        slot = self._store.booking(job.user_id)
        if person is None or slot is None or slot.id != job.payload["slot"]:
            return
        channel = self._slack.open_dm(job.user_id)
        self._write_to(
            job,
            f"Your orientation has changed. It's now "
            f"{spoken(slot.starts_at, person.time_zone)}, {slot.minutes} minutes"
            + (f", {slot.place}" if slot.place else "")
            + ". Here's a new calendar file. If that doesn't suit you, tell me.",
        )
        send_calendar_file(self._turn(job, replace(person, channel_id=channel)), slot)

    def _turn(self, job: Job, person: Person) -> Turn:
        return Turn(
            job_id=job.id,
            person=person,
            setup=self._store.setup(),
            store=self._store,
            slack=self._slack,
            now=self._s.now,
            search=self._s.search,
        )

    def do_slot_cancelled(self, job: Job) -> None:
        person = self._store.person(job.user_id)
        slot = self._store.slot(job.payload["slot"])
        if person is None or slot is None or self._store.booking(job.user_id):
            return  # they've booked another time already
        steps = planning.reopen(self._store.steps(job.user_id), StepAbout.ORIENTATION)
        save_plan(self._turn(job, person), steps)
        self._write_to(
            job,
            f"The orientation on {spoken(slot.starts_at, person.time_zone)} has been "
            "cancelled, so please take it off your calendar. Ask me for the other times "
            "whenever you like.",
        )

    def do_read_website(self, job: Job) -> None:
        setup = self._store.setup()
        if not setup.website:
            return
        before = sum(1 for s in self._store.sources() if s["kind"] == "website")
        first_time = self._store.get("website_read") != setup.website
        problem = ""
        try:
            pages = self._s.read_site(
                setup.website, max_pages=self._s.settings.max_pages
            )
            if not first_time and len(pages) * 2 < before:
                problem = f"only {len(pages)} of {before} pages answered"
        except WebsiteError as e:
            pages, problem = [], str(e)

        self._store.set("website_read_at", self._s.now().isoformat())
        if problem:
            text = f"I couldn't read {setup.website}: {problem}."
            if before and not first_time:
                text += " I'm still using what I read before."
            else:
                text += (
                    " Check the address in the setup form, or send me your handbook as "
                    "a PDF."
                )
        else:
            count = self._store.replace_sources(
                "website",
                [
                    {
                        "name": p.url,
                        "title": p.title,
                        "url": p.url,
                        "passages": p.passages,
                    }
                    for p in pages
                ],
            )
            self._store.set("website_read", setup.website)
            text = (
                f"I've read {count} page{'' if count == 1 else 's'} of "
                f"{setup.website}, so I can answer questions from it."
            )
        tell = job.payload.get("tell") or (setup.coordinator_id if problem else "")
        if tell:
            self._slack.post_once(
                key=f"job:{job.key}", channel=self._slack.open_dm(tell), text=text
            )

    def do_question_answered(self, job: Job) -> None:
        """A coordinator answered: pass it on, and keep it if they said so."""
        question = self._store.question(job.payload["question"])
        by = job.payload["by"]
        if question is None:
            text = "They've withdrawn that question, so I didn't send your answer."
        elif not self.is_coordinator(by):
            return
        elif question.answer and (question.answered_by, question.answer) != (
            by,
            job.payload["answer"],
        ):
            text = (
                f"<@{question.answered_by}> answered that already, so I didn't send "
                "yours."
            )
        else:
            answer = job.payload["answer"]
            self._store.answer_question(question.id, answer=answer, by=by)
            if job.payload["share"]:
                self._store.save_source(
                    kind="answer",
                    name=f"question {question.id}",
                    title=job.payload["saved_as"] or question.text,
                    passages=[
                        (p, None)
                        for p in split([Block(job.payload["saved_answer"] or answer)])
                    ],
                )
            self._write_to(
                job,
                f"There's an answer to “{question.text}”\n\n<@{by}> says: {answer}",
            )
            text = "Sent." + (
                " I'll also use it when others ask." if job.payload["share"] else ""
            )
        self._slack.post_once(
            key=f"job:{job.key}:by", channel=self._slack.open_dm(by), text=text
        )

    def do_introduction(self, job: Job) -> None:
        """Post an approved introduction. In public, so at most once, never twice."""
        draft = self._store.introduction(job.payload["draft"])
        if draft is None or draft.user_id != job.user_id:
            return
        channel = next(
            (c for c in self._store.setup().channels if c.id == draft.channel_id), None
        )
        if draft.state == "posting":
            text = (
                f"I'm not sure your introduction reached <#{draft.channel_id}>. Please "
                "have a look, and post it yourself if it isn't there."
            )
        elif channel is None:
            text = "That channel isn't on the list any more, so I didn't post it."
        elif draft.state == "discarded":
            text = "There's a newer draft of that, so I didn't post this one."
        elif not self._store.move_introduction(draft.id, old="draft", new="posting"):
            return
        else:
            self._slack.join(channel.id)
            try:
                self._slack.post(
                    channel=channel.id,
                    text=f"Meet <@{draft.user_id}>: {views.escape(draft.text)}",
                    blocks=views.introduction(draft.user_id, draft.text),
                )
            except SlackApiError:  # refused, so a retry can't post it twice
                self._store.move_introduction(draft.id, old="posting", new="draft")
                raise
            self._store.move_introduction(draft.id, old="posting", new="posted")
            text = f"Posted in <#{channel.id}>."
        self._write_to(job, text)

    # --- Home tab --------------------------------------------------------------

    def show_home(self, user_id: str) -> None:
        self._slack.publish_home(
            user_id,
            views.home(
                setup=self._store.setup(),
                person=self._store.person(user_id),
                steps=self._store.steps(user_id),
                booking=self._store.booking(user_id),
                is_coordinator=self.is_coordinator(user_id),
                sources=[dict(s) for s in self._store.sources()],
                uses=self._s.places.uses,
                waiting=self._s.places.waiting(),
                search=self._search_in_words(),
                playbooks=self._store.playbooks(),
                plugins=self._s.plugins,
                trial=self._s.switch.trial(),
                questions=len(self._store.get(QUESTIONS, [])),
            ),
        )


def plain(text: str) -> str:
    """A Slack message as the person typed it."""
    text = re.sub(r"<@[A-Z0-9]+(\|[^>]*)?>", "", text)
    text = re.sub(r"<#[A-Z0-9]+\|([^>]*)>", r"#\1", text)
    text = re.sub(r"<((?:https?|mailto|tel):[^>|]+)(?:\|[^>]*)?>", r"\1", text)
    return html.unescape(text).strip()
