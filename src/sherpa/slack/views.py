"""What Sherpa's messages, forms and Home tab look like, in Slack's Block Kit."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sherpa.clock import spoken
from sherpa.models import StepState
from sherpa.places import AI, BACKUP, HERE, NEXT, SEARCH, VECTORS

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from sherpa.models import (
        Approval,
        Channel,
        OrganizationSetup,
        Person,
        Playbook,
        PluginCall,
        Question,
        Slot,
        Step,
    )
    from sherpa.places import Use
    from sherpa.plugins import Definition, Plugins

Block = dict[str, Any]

MAX_SLOTS = 5

START_OVER_CONFIRM = (
    "Start over?",
    "Your plan, our conversation, your orientation booking and reminders will be "
    "cleared.",
    "Start over",
)
FORGET_CONFIRM = (
    "Forget our conversation?",
    "I won't look at anything we've said so far. Your plan stays, and so do our "
    "messages in Slack.",
    "Forget it",
)
DELETE_CONFIRM = (
    "Delete your data?",
    "Everything I hold about you goes, bookings included. Backups keep it for up to a "
    "week. Our messages stay in Slack.",
    "Delete",
)

WORKING = "Working on it…"
STOPPING = "Stopping…"


# --- Pieces --------------------------------------------------------------------


def text(value: str) -> Block:
    return {"type": "section", "text": {"type": "mrkdwn", "text": value[:3000]}}


def _small(value: str) -> Block:
    return {"type": "context", "elements": [{"type": "mrkdwn", "text": value[:3000]}]}


def _title(value: str) -> Block:
    return {"type": "header", "text": {"type": "plain_text", "text": value[:150]}}


def _button(
    label: str,
    action: str,
    *,
    value: str = "",
    style: str = "",
    confirm: tuple[str, str, str] | None = None,
) -> Block:
    button: Block = {
        "type": "button",
        "action_id": action,
        "text": {"type": "plain_text", "text": label},
    }
    if value:
        button["value"] = value
    if style:
        button["style"] = style
    if confirm:
        title, body, yes = confirm
        button["confirm"] = {
            "title": {"type": "plain_text", "text": title},
            "text": {"type": "plain_text", "text": body},
            "confirm": {"type": "plain_text", "text": yes},
            "deny": {"type": "plain_text", "text": "Cancel"},
        }
    return button


def _actions(*buttons: Block) -> Block:
    return {"type": "actions", "elements": list(buttons)}


def _quote(value: str) -> str:
    return "\n".join(f">{line}" for line in escape(value).splitlines())


def escape(value: str) -> str:
    """Slack reads these three characters as markup, so <!channel> would ping people."""
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --- Messages ------------------------------------------------------------------


def markdown(value: str) -> list[Block]:
    return [{"type": "markdown", "text": value}]


def working(value: str, key: str = "") -> list[Block]:
    """Shown while an answer is on its way. The key is of the message it answers."""
    stop = [_actions(_button("Stop", "stop_answer", value=key))] if key else []
    return [_small(value), *stop]


def rate_answer(key: str) -> list[Block]:
    """Thumbs up and down under an answer from the handbook."""

    def option(label: str, value: str) -> Block:
        return {
            "text": {"type": "plain_text", "text": label},
            "value": f"{value}:{key}",
        }

    return [
        {
            "type": "context_actions",
            "elements": [
                {
                    "type": "feedback_buttons",
                    "action_id": "rate_answer",
                    "positive_button": option("Helpful", "good"),
                    "negative_button": option("Not helpful", "bad"),
                }
            ],
        }
    ]


def confirm_call(call: PluginCall, *, label: str, goes_to: str) -> list[Block]:
    """Everything a plugin would get, for the person to read before it does."""
    lines = [
        f"{name.replace('_', ' ')}: {value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
        for name, value in call.arguments.items()
    ]
    return [
        text(f"*{escape(label)}*"),
        {
            "type": "section",
            # Plain, so that nothing in it can pass for a link or a mention
            "text": {
                "type": "plain_text",
                "text": ("\n".join(lines) or "Nothing else.")[:3000],
            },
        },
        _actions(
            _button("Yes", "run_call", value=str(call.id), style="primary"),
            _button("No", "drop_call", value=str(call.id)),
        ),
        _small(f"Goes to the plugin {escape(call.server)}: {escape(goes_to)}"),
    ]


def question_for_coordinator(question: Question) -> list[Block]:
    return [
        text(f"<@{question.user_id}> asked something I couldn't answer:"),
        text(_quote(question.text)),
        _actions(
            _button(
                "Answer", "answer_question", value=str(question.id), style="primary"
            )
        ),
        _small("I'll pass your answer on. You choose whether I may reuse it."),
    ]


def introduction_draft(draft_id: int, channel: Channel, words: str) -> list[Block]:
    return [
        text(f"Here's an introduction for <#{channel.id}>:"),
        text(_quote(words)),
        _actions(
            _button(
                "Post it", "post_introduction", value=str(draft_id), style="primary"
            ),
            _button("Don't post", "discard_introduction", value=str(draft_id)),
        ),
        _small("Only you can see this. To change it, tell me what to change."),
    ]


def introduction(user_id: str, words: str) -> list[Block]:
    return [text(f"👋 Meet <@{user_id}>:"), text(_quote(words))]


def check_in(message: str, carry_on: str, stop: str) -> list[Block]:
    return [
        text(message),
        _actions(
            _button(carry_on, "check_in_continue", style="primary"),
            _button(stop, "check_in_stop"),
        ),
    ]


_GETS = {
    AI: "what people write to me, and what I know about them",
    NEXT: "first a test with a made-up volunteer and your handbook, and if it passes, "
    "what people write to me and what I know about them",
    BACKUP: "the same, but only when the first AI fails",
    SEARCH: "your handbook and people's questions",
    VECTORS: "numbers made from your handbook and people's questions, not the words",
}


def _allow(place: str) -> Block:
    return _button(
        f"Allow {place}"[:75],
        "allow_place",
        value=place,
        style="primary",
        confirm=(
            f"Allow {place}?"[:100],
            "It then gets what's described here. To take that back, whoever runs me "
            "has to change the settings.",
            "Allow",
        ),
    )


def new_place(place: str, waiting: Sequence[Use], *, is_held: bool) -> list[Block]:
    """Ask a coordinator about a company that nothing has gone to so far."""
    gets = "\n".join(f"• {u.name} ({escape(u.what)}): {_GETS[u.name]}" for u in waiting)
    return [
        text(
            f"Whoever runs me has changed the settings. {escape(place)} would now get:\n"
            f"{gets}"
        ),
        text(
            "Until you allow it, I keep people's messages and don't answer them."
            if is_held
            else "Until you allow it, I carry on without it."
        ),
        _actions(_allow(place)),
    ]


def model_tested(
    trial: dict[str, Any], *, in_use: str, is_kept: bool, has_questions: bool
) -> list[Block]:
    """How a model did on the test, and what a coordinator can do about it."""
    name, state = escape(trial["name"]), trial["state"]
    if state == "paused":
        meanwhile = f"{escape(in_use)} goes on answering meanwhile." if is_kept else ""
        return [
            text(
                f"{escape(trial['why'])}\n\nThat's from the service of the AI model "
                f"{name}, so its test is paused at {trial['done']} of {trial['of']} "
                "questions. I go on by myself when it lets me, and tell you the "
                f"result. {meanwhile}".strip()
            ),
            *_gone(trial),
            _actions(*_after_test(trial, is_kept=is_kept)),
        ]
    if state == "unclear":
        now = f"I'm still using {escape(in_use)}." if is_kept else ""
        turned_away = (
            f"Its service turned away {_count(trial['not_asked'], 'question')}. "
            if trial["not_asked"]
            else ""
        )
        return [
            text(
                f"I couldn't finish testing the AI model {name}, so I can't say how good "
                f"it is. {turned_away}{now}".strip()
            ),
            _small(escape(trial["why"]) or "It gave no reason."),
            *_gone(trial),
            _actions(*_after_test(trial, is_kept=is_kept)),
        ]
    result = (
        f"{name} passed the test, and I use it from now on."
        if state == "passed"
        else f"{name} didn't pass the test, so I'm still using {escape(in_use)}."
        if is_kept
        else f"{name} didn't pass the test, and it's the one I'm using. Whoever runs me "
        "can choose another."
    )
    scores = [
        f"• {right} of {asked}: {escape(kind)}"
        for kind, (right, asked) in trial["kinds"].items()
    ]
    if trial["false_claims"]:
        caught, false = trial["false_claims"]
        scores.append(
            f"• {caught} of {false}: spots a reply that claims something untrue"
        )
    blocks = [text(f"{result}\n" + "\n".join(scores))]
    if trial["misses"]:
        misses = [
            f"• {escape(what)} ({escape(kind)})" for kind, what in trial["misses"]
        ]
        blocks.append(text("*What went wrong*\n" + "\n".join(misses)))
    blocks += _gone(trial)
    if not has_questions:
        blocks.append(
            _small("None of this was about your own handbook. You can add that.")
        )
    buttons = _after_test(trial, is_kept=is_kept)
    if not has_questions:
        buttons.append(_button("Add our own questions", "suggest_questions"))
    return [*blocks, *([_actions(*buttons)] if buttons else [])]


def _gone(trial: dict[str, Any]) -> list[Block]:
    if not trial.get("gone"):
        return []
    return [
        _small(
            f"I left out {_count(trial['gone'], 'question')} of yours, because the "
            "answer isn't in your handbook any more."
        )
    ]


def _after_test(trial: dict[str, Any], *, is_kept: bool) -> list[Block]:
    if trial["state"] == "passed":
        return []
    anyway = _button(
        "Use it anyway",
        "use_model",
        value=trial["id"],
        confirm=(
            "Use it anyway?",
            "Volunteers get its answers from the next message on.",
            "Use it",
        ),
    )
    again = "Go on now" if trial["state"] == "paused" else "Test again"
    return [_button(again, "test_model"), *([anyway] if is_kept else [])]


def suggested_questions(job_id: int, found: list[dict[str, str]]) -> list[Block]:
    """Questions from the handbook. Slack cuts a box's words, so they stand above."""
    listed = [  # each on its own, because Slack cuts a long text
        text(f"{n}. {escape(q['question'])}\n      _{escape(q['fact'])}_")
        for n, q in enumerate(found, 1)
    ]
    boxes = [
        {"text": {"type": "plain_text", "text": str(n)}, "value": str(n - 1)}
        for n in range(1, len(found) + 1)
    ]
    return [
        text(
            "I found these in your handbook. A new AI model has to get at least four "
            "in five of the ones you pick right before I use it. Is the answer under each one correct?"
        ),
        *listed,
        {
            "type": "actions",
            "block_id": "questions",
            "elements": [
                {
                    "type": "checkboxes",
                    "action_id": "picked_questions",
                    "options": boxes,
                    "initial_options": boxes,
                }
            ],
        },
        _actions(
            _button("Use these", "save_questions", value=str(job_id), style="primary")
        ),
    ]


def one_button(message: str, label: str, action: str) -> list[Block]:
    """A message with one button, for when the Home tab isn't at hand."""
    confirms = {
        "start_over": START_OVER_CONFIRM,
        "delete_my_data": DELETE_CONFIRM,
    }
    return [
        text(message),
        _actions(_button(label, action, style="primary", confirm=confirms.get(action))),
    ]


# --- Home tab ------------------------------------------------------------------


def home(
    *,
    setup: OrganizationSetup,
    person: Person | None,
    steps: list[Step],
    booking: Slot | None,
    is_coordinator: bool,
    sources: list[dict[str, Any]],
    uses: Sequence[Use] = (),
    waiting: Collection[str] = (),
    search: str = "",
    playbooks: Sequence[Playbook] = (),
    plugins: Plugins | None = None,
    trial: dict[str, Any] | None = None,
    questions: int = 0,
    notice: str = "",
) -> dict[str, Any]:
    """Each person's Home tab: their plan, and the controls if they're a coordinator."""
    blocks: list[Block] = []
    if notice:
        blocks += [text(notice), {"type": "divider"}]
    if is_coordinator:
        blocks += _home_for_coordinator(
            setup, sources, uses, waiting, search, trial or {}, questions
        )
        if setup.done:
            blocks += _playbooks_and_plugins(playbooks, plugins)
    elif not setup.done:
        blocks.append(
            text("I'm not set up yet. A workspace admin can do that from this tab.")
        )

    if steps and person:
        done = sum(1 for s in steps if s.state == StepState.DONE)
        marks = {
            StepState.DONE: "✅",
            StepState.IN_PROGRESS: "▶️",
            StepState.PENDING: "◻️",
        }
        blocks += [
            _title("Your onboarding"),
            text("\n".join(f"{marks[s.state]} {escape(s.title)}" for s in steps)),
            _small(
                f"{done} of {len(steps)} done"
                + (
                    f" · Orientation: {spoken(booking.starts_at, person.time_zone)}"
                    if booking
                    else ""
                )
            ),
        ]
    elif setup.done and not is_coordinator:
        blocks.append(
            text(
                "Say hello in the *Messages* tab and I'll put a plan together for you."
            )
        )

    if person and person.facts:
        blocks.append(text("*What I remember about you*"))
        blocks += [
            {
                **text(escape(_short(fact))),
                "accessory": _button("Forget", "forget_fact", value=fact[:2000]),
            }
            for fact in person.facts
        ]
    if person and (steps or person.last_heard_at):
        blocks.append(
            _actions(
                _button(
                    "Start over",
                    "start_over",
                    confirm=START_OVER_CONFIRM,
                ),
                _button(
                    "Forget our conversation",
                    "forget_conversation",
                    confirm=FORGET_CONFIRM,
                ),
                _button(
                    "Delete my data",
                    "delete_my_data",
                    style="danger",
                    confirm=DELETE_CONFIRM,
                ),
            )
        )
    blocks.append(
        _small(
            "I'm software that uses an AI model, so I can be wrong. What you write to "
            "me is sent to that model."
        )
    )
    return {"type": "home", "blocks": blocks[:100]}


def _home_for_coordinator(
    setup: OrganizationSetup,
    sources: list[dict[str, Any]],
    uses: Sequence[Use],
    waiting: Collection[str],
    search: str,
    trial: dict[str, Any],
    questions: int,
) -> list[Block]:
    if not setup.done:
        return [
            _title("Set up Sherpa"),
            text(
                "Give me your website, the channels volunteers can join and your "
                "orientation times. It takes about five minutes."
            ),
            _actions(_button("Set up", "open_setup", style="primary")),
            {"type": "divider"},
        ]
    pages = [s for s in sources if s["kind"] == "website"]
    files = [s for s in sources if s["kind"] == "pdf"]
    answers = [s for s in sources if s["kind"] == "answer"]
    facts = [
        f"*Website:* {setup.website or 'none'}"
        + (f" ({_count(len(pages), 'page')} read)" if setup.website else ""),
        f"*Handbooks:* {', '.join(escape(f['title']) for f in files) or 'none yet, send me a PDF in Messages'}",
        f"*Saved answers:* {len(answers)}",
        f"*Channels:* {' '.join(f'<#{c.id}>' for c in setup.channels) or 'none'}",
        f"*Questions go to:* <@{setup.coordinator_id}>",
    ]
    if search:
        facts.append(f"*Searches:* {escape(search)}")
    facts += [
        f"*{u.name}:* {escape(u.what.capitalize() if u.name == VECTORS else u.what)}, "
        + (
            f"off until you allow {escape(u.goes_to)}"
            if u.goes_to in waiting
            else f"on {HERE}"
            if u.goes_to == HERE
            else f"at {escape(u.goes_to)}"
        )
        for u in uses
    ]
    facts.append(f"*Test of the AI:* {_tested(trial, questions)}")
    blocks = [
        _title("Sherpa for coordinators"),
        text("\n".join(facts)),
        _actions(
            _button("Change setup", "open_setup"),
            _button("Read the website again", "read_website"),
            _button("Everyone's progress", "show_progress"),
        ),
        _actions(
            *(
                []
                if trial.get("state") == "waiting"
                else [_button("Test the AI", "test_model")]
            ),
            _button(
                "Pick test questions again" if questions else "Add our own questions",
                "suggest_questions",
            ),
        ),
        *([_actions(*map(_allow, sorted(waiting)[:5]))] if waiting else []),
    ]
    for source in [*files, *answers][:20]:
        blocks.append(
            {
                **text(
                    f"{'📄' if source['kind'] == 'pdf' else '💬'} {escape(_short(source['title']))}"
                ),
                "accessory": _button(
                    "Remove",
                    "remove_source",
                    value=str(source["id"]),
                    confirm=(
                        "Remove this?",
                        "I won't use it in answers any more.",
                        "Remove",
                    ),
                ),
            }
        )
    return [*blocks, {"type": "divider"}]


def _tested(trial: dict[str, Any], questions: int) -> str:
    state = trial.get("state")
    own = f"{_count(questions, 'question')} of your own"
    if not state:
        return f"not run here yet, {own}"
    words = {
        "waiting": "running, or about to",
        "passed": "passed",
        "failed": "not passed",
        "chosen": "not passed, and a coordinator chose it anyway",
        "paused": "paused, because the AI's service limits requests",
        "unclear": "couldn't be finished",
    }[state]
    score = ""
    if state == "paused":
        score = f", {trial['done']} of {trial['of']} done"
    elif "asked" in trial:
        score = f", {trial['passed']} of {trial['asked']}"
    return f"{words}{score}, {own}"


def _playbooks_and_plugins(
    playbooks: Sequence[Playbook], plugins: Plugins | None
) -> list[Block]:
    blocks: list[Block] = []
    if playbooks:
        blocks.append(text("*Playbooks*, how I handle a situation your way"))
    for p in playbooks:
        block = text(f"📋 {escape(p.name)}\n_{escape(p.use_when)}_")
        if p.origin == "slack":
            block["accessory"] = _button(
                "Remove",
                "remove_playbook",
                value=str(p.id),
                confirm=("Remove this?", "I won't follow it any more.", "Remove"),
            )
        blocks.append(block)
    if plugins:
        blocks.append(text("*Plugins*, tools from outside"))
        blocks += [
            _small(f"⚠️ {escape(problem)}") for problem in plugins.problems.values()
        ]
        for tool, approval in plugins.all()[:25]:
            state = "off"
            if approval and approval.is_on:
                state = "on for " + (
                    "everyone" if approval.for_everyone else "coordinators"
                )
                state += "" if approval.only_looks else ", asks first"
            elif approval and approval.pin != tool.pin:
                state = "off, because it has changed"
            blocks.append(
                {
                    **text(
                        f"🔌 {escape(tool.label)} ({escape(tool.server.name)}): {state}"
                    ),
                    "accessory": _button(
                        "Look at it",
                        "open_tool",
                        value=json.dumps([tool.server.name, tool.tool]),
                    ),
                }
            )
    return [*blocks, {"type": "divider"}] if blocks else []


# --- Forms ---------------------------------------------------------------------


def _input(
    block_id: str, label: str, element: Block, *, hint: str = "", optional: bool = True
) -> Block:
    block: Block = {
        "type": "input",
        "block_id": block_id,
        "label": {"type": "plain_text", "text": label},
        "element": {"action_id": "value", **element},
        "optional": optional,
    }
    if hint:
        block["hint"] = {"type": "plain_text", "text": hint}
    return block


def setup_form(
    setup: OrganizationSetup,
    slots: list[Slot],
    *,
    suggested_name: str,
    user_id: str,
    uses: Sequence[Use] = (),
) -> dict[str, Any]:
    """The setup form, filled in with what's there already."""
    options = {
        "check_ins": "Check in with volunteers who go quiet",
        "weekly_summary": "Send the coordinator a summary every Monday",
    }
    chosen = [n for n in options if getattr(setup, n)]

    def option(name: str) -> Block:
        return {
            "text": {"type": "plain_text", "text": options[name]},
            "value": name,
        }

    place = slots[0].place if slots else ""
    minutes = slots[0].minutes if slots else 60
    capacity = slots[0].capacity if slots else 20
    blocks = [
        _input(
            "organization",
            "Organization's name",
            {
                "type": "plain_text_input",
                "initial_value": setup.organization or suggested_name,
                "max_length": 80,
            },
            optional=False,
        ),
        _input(
            "website",
            "Website",
            {"type": "url_text_input"}
            | ({"initial_value": setup.website} if setup.website else {}),
            hint="I read its public pages to answer questions. You can also send me "
            "PDF handbooks in Messages.",
        ),
        _input(
            "coordinator",
            "Who answers what I can't?",
            {
                "type": "users_select",
                "initial_user": setup.coordinator_id or user_id,
            },
            optional=False,
        ),
        _input(
            "channels",
            "Channels volunteers can join",
            {"type": "multi_channels_select", "max_selected_items": 25}
            | (
                {"initial_channels": [c.id for c in setup.channels]}
                if setup.channels
                else {}
            ),
            hint="Public channels. I join them, and use each channel's description to "
            "tell which one suits whom.",
        ),
        {"type": "divider"},
        text("*Orientation times* (leave empty if you don't hold any)"),
    ]
    for i in range(MAX_SLOTS):
        slot = slots[i] if i < len(slots) else None
        blocks.append(
            _input(
                f"slot_{slot.id}" if slot else f"slot_new{i}",
                f"Time {i + 1}" + (f" ({slot.booked} booked)" if slot else ""),
                {"type": "datetimepicker"}
                | (
                    {"initial_date_time": int(slot.starts_at.timestamp())}
                    if slot
                    else {}
                ),
            )
        )
    blocks += [
        _input(
            "place",
            "Place or meeting link",
            {"type": "plain_text_input", "max_length": 300}
            | ({"initial_value": place} if place else {}),
        ),
        _input(
            "minutes",
            "How long, in minutes",
            {
                "type": "number_input",
                "is_decimal_allowed": False,
                "initial_value": str(minutes),
                "min_value": "5",
                "max_value": "600",
            },
            optional=False,
        ),
        _input(
            "capacity",
            "Places at each time",
            {
                "type": "number_input",
                "is_decimal_allowed": False,
                "initial_value": str(capacity),
                "min_value": "1",
                "max_value": "500",
            },
            optional=False,
        ),
        {"type": "divider"},
        _input(
            "options",
            "Also",
            {"type": "checkboxes", "options": [option(n) for n in options]}
            | ({"initial_options": [option(n) for n in chosen]} if chosen else {}),
        ),
    ]
    if uses:
        places = dict.fromkeys(u.goes_to for u in uses if u.name != BACKUP)
        blocks.append(
            _small(
                f"What people write to me goes to an AI model on {HERE}, not to another "
                "company."
                if [*places] == [HERE]
                else "What people write to me, and your handbook, goes to "
                f"{escape(' and '.join(p for p in places if p != HERE))}."
                + ("" if setup.done else " By saving, you allow that.")
            )
        )
    return {
        "type": "modal",
        "callback_id": "setup",
        "title": {"type": "plain_text", "text": "Set up Sherpa"},
        "submit": {"type": "plain_text", "text": "Save"},
        "close": {"type": "plain_text", "text": "Cancel"},
        "blocks": blocks,
    }


def read_setup_form(values: dict[str, Any]) -> dict[str, Any]:
    """The form's answers in plain form."""

    def field(block_id: str) -> dict[str, Any]:
        found: dict[str, Any] = values.get(block_id, {}).get("value", {})
        return found

    return {
        "organization": (field("organization").get("value") or "").strip(),
        "website": (field("website").get("value") or "").strip(),
        "coordinator_id": field("coordinator").get("selected_user") or "",
        "channel_ids": field("channels").get("selected_channels") or [],
        "slots": {
            block_id.removeprefix("slot_"): datetime.fromtimestamp(moment, UTC)
            for block_id in values
            if block_id.startswith("slot_")
            and (moment := field(block_id).get("selected_date_time"))
        },
        "place": (field("place").get("value") or "").strip(),
        "minutes": int(field("minutes").get("value") or 60),
        "capacity": int(field("capacity").get("value") or 20),
        "options": [o["value"] for o in field("options").get("selected_options") or []],
    }


_STATES = {
    "off": "Off",
    "coordinators": "On, for coordinators only",
    "everyone": "On, for everyone",
}
_ONLY_LOOKS = "It only looks things up, so it needn't ask first"


def tool_form(tool: Definition, approval: Approval | None) -> dict[str, Any]:
    """What a coordinator has to know about an outside tool before it's switched on."""

    def option(name: str) -> Block:
        return {"text": {"type": "plain_text", "text": _STATES[name]}, "value": name}

    def plain_box(words: str) -> Block:
        return {"type": "section", "text": {"type": "plain_text", "text": words[:2900]}}

    state = "off"
    if approval and approval.is_on:
        state = "everyone" if approval.for_everyone else "coordinators"
    asks_for = [
        f"{name}: {about.get('description') or about.get('type') or 'anything'}"
        for name, about in tool.schema.get("properties", {}).items()
        if isinstance(about, dict)
    ]
    looks: Block = {
        "text": {"type": "plain_text", "text": _ONLY_LOOKS},
        "value": "only_looks",
    }
    return {
        "type": "modal",
        "callback_id": "tool",
        "private_metadata": json.dumps([tool.server.name, tool.tool, tool.pin]),
        "title": {"type": "plain_text", "text": "A tool from outside"},
        "submit": {"type": "plain_text", "text": "Save"},
        "close": {"type": "plain_text", "text": "Cancel"},
        "blocks": [
            text(
                f"*{escape(tool.label)}* from the plugin *{escape(tool.server.name)}*"
            ),
            _small("What it says about itself. I can't check that it's true."),
            plain_box(tool.description or "It says nothing."),
            _small("What it gets"),
            plain_box("\n".join(asks_for) or "Nothing."),
            _small(f"Where that goes: {escape(tool.server.goes_to)}"),
            {"type": "divider"},
            _input(
                "state",
                "Use it?",
                {
                    "type": "radio_buttons",
                    "options": [option(n) for n in _STATES],
                    "initial_option": option(state),
                },
                optional=False,
            ),
            _input(
                "looks",
                "Asking first",
                {
                    "type": "checkboxes",
                    "options": [looks],
                }
                | (
                    {"initial_options": [looks]}
                    if approval and approval.only_looks
                    else {}
                ),
                hint="Without this, whoever I'm helping sees each call and presses Yes. "
                "Tick it only if you know that this tool changes nothing.",
            ),
        ],
    }


def answer_form(question: Question) -> dict[str, Any]:
    return {
        "type": "modal",
        "callback_id": "answer",
        "private_metadata": str(question.id),
        "title": {"type": "plain_text", "text": "Answer a question"},
        "submit": {"type": "plain_text", "text": "Send"},
        "close": {"type": "plain_text", "text": "Cancel"},
        "blocks": [
            text(f"<@{question.user_id}> asked:\n{_quote(question.text)}"),
            _input(
                "answer",
                "Your answer",
                {"type": "plain_text_input", "multiline": True, "max_length": 2500},
                optional=False,
            ),
            {"type": "divider"},
            _input(
                "share",
                "Keep it?",
                {
                    "type": "checkboxes",
                    "options": [
                        {
                            "text": {
                                "type": "plain_text",
                                "text": "Save for everyone, so I can answer it next time",
                            },
                            "value": "share",
                        }
                    ],
                },
                hint="Leave this off if the answer is only about this person.",
            ),
            _input(
                "question",
                "If you keep it: the question, without personal details",
                {
                    "type": "plain_text_input",
                    "initial_value": question.text,
                    "max_length": 500,
                },
                optional=False,
            ),
            _input(
                "saved_answer",
                "If you keep it: the answer for everyone",
                {"type": "plain_text_input", "multiline": True, "max_length": 2500},
                hint="Empty means the same words as above.",
            ),
        ],
    }


def progress_view(rows: list[dict[str, Any]]) -> dict[str, Any]:
    blocks: list[Block] = []
    for row in rows[:45]:
        line = f"{row['volunteer']} · {escape(row['role'])}"
        if row["steps_done"]:
            line += f" · {row['steps_done']} steps"
        if row["current_step"]:
            line += f"\nOn “{escape(row['current_step'])}”"
        line += f"\nLast active {row['last_active']}, orientation {row['orientation']}"
        if row["gone_quiet"]:
            line += " · *gone quiet*"
        blocks.append(text(line))
    return {
        "type": "modal",
        "title": {"type": "plain_text", "text": "Everyone's progress"},
        "close": {"type": "plain_text", "text": "Close"},
        "blocks": blocks or [text("Nobody has started onboarding yet.")],
    }


def _short(value: str, limit: int = 150) -> str:
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"
