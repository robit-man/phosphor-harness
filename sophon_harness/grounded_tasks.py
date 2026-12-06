"""Completion evidence for named browser links and fresh device-clock requests."""

from dataclasses import dataclass, field
from datetime import date, datetime, time
import json

from .learned_skills import FOLLOW_LINK, _label

CLOCK = "get_current_time"
CLOCK_FIELDS = ("none", "date", "time", "date_time", "weekday", "month", "timezone")
TASK_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "requested_observations", "strict": True, "schema": {
        "type": "object", "additionalProperties": False,
        "required": ["links", "clock", "clock_first", "covers_request"],
        "properties": {
            "covers_request": {"type": "boolean"},
            "links": {"type": "array", "maxItems": 3, "items": {"type": "string"}},
            "clock": {"type": "string", "enum": list(CLOCK_FIELDS)},
            "clock_first": {"type": "boolean"},
        },
    },
}}
TASK_INSTRUCTIONS = (
    "Translate the user's request into the JSON object. Read every clause. "
    "For an action on the active browser page, put the link labels from the user's words in execution order. "
    "A link label contains the name only. Leave out leading verbs, app names, and surrounding phrases. "
    "Repeat a label when requested. An open or follow request can imply the active browser without naming it. "
    "Reading the destination title is part of the link action. Use empty links for requests that only ask "
    "whether a link exists. Independently set clock to the requested part of the local clock. "
    "Use none when the user did not request the current local date or time. "
    "Set clock_first true only when the user wants the clock before navigation. "
    "Set covers_request true only if these actions and reporting their results cover every instruction. "
    "Set it false if any instruction needs a different capability, including looking up external information, "
    "performing a calculation, producing a document, or taking an action outside browser links or the clock. "
    "A request for more than three links is also outside this plan. "
    'Example request: Follow Library, then choose Periodicals, and read the local weekday. '
    'Example JSON: {"links":["Library","Periodicals"],"clock":"weekday","clock_first":false,"covers_request":true}. '
    'Example request: In the browser, follow the Advance link twice. '
    'Example JSON: {"links":["Advance","Advance"],"clock":"none","clock_first":false,"covers_request":true}. '
    'Example request: Write a shopping list to a file, then tell me the time. '
    'Example JSON: {"links":[],"clock":"time","clock_first":false,"covers_request":false}. '
    "Return one JSON object."
)


_WORD_BOUNDARIES = str.maketrans({character: " " for character in ".,!?;:()[]\"'"})


def _mentions_label(request, label):
    def normalized_words(value):
        return " " + _label(value.translate(_WORD_BOUNDARIES)) + " "

    return normalized_words(label) in normalized_words(request)


def format_clock_receipt(data):
    """Derive the display fields from a successful adapter clock reading."""
    fields = {}
    if isinstance(raw_date := data.get("date"), str):
        local_date = date.fromisoformat(raw_date)
        fields.update(weekday=local_date.strftime("%A"),
                      formatted_date=f"{local_date:%A, %B} {local_date.day}, {local_date.year}")
    if isinstance(raw_time := data.get("time"), str):
        try:
            local_time = time.fromisoformat(raw_time)
        except ValueError:
            try:
                local_time = datetime.fromisoformat(raw_time).timetz()
            except ValueError:
                return fields
        fields["formatted_time"] = local_time.strftime("%I:%M %p").lstrip("0")
        clock_text = raw_time.replace(" ", "T").rsplit("T", 1)[-1]
        clock_digits = clock_text.split("+", 1)[0].split("-", 1)[0].rstrip("Z").split(".", 1)[0].replace(":", "")
        if len(clock_digits) >= 6:
            fields["formatted_time_with_seconds"] = local_time.strftime("%I:%M:%S %p").lstrip("0")
    return fields


def _clock_value(data, field):
    try:
        local_date = date.fromisoformat(data["date"])
        if field == "month":
            return local_date.strftime("%B")
        if field == "weekday":
            return local_date.strftime("%A")
        if field == "date":
            return format_clock_receipt({"date": data["date"]})["formatted_date"]
        if field == "timezone":
            return data["timezone"]
        fields = format_clock_receipt(data)
        spoken_time = fields["formatted_time"]
        if field == "date_time":
            return f"{fields['formatted_date']}, at {spoken_time}"
        return spoken_time
    except (KeyError, TypeError, ValueError):
        return None


@dataclass
class GroundedTask:
    checked: bool = False
    links: tuple[str, ...] = ()
    clock: str = "none"
    clock_first: bool = False
    repair_attempted: bool = False
    blocked_tools: set[str] = field(default_factory=set)

    def adopt(self, proposal, request, available):
        labels, clock = proposal.get("links"), proposal.get("clock")
        if (proposal.get("covers_request") is not True
                or not isinstance(labels, list) or len(labels) > 3 or clock not in CLOCK_FIELDS
                or type(proposal.get("clock_first")) is not bool):
            return
        if any(not isinstance(label, str) or not 1 <= len(_label(label)) <= 160
               or not _mentions_label(request, label) for label in labels):
            return
        if (labels and FOLLOW_LINK not in available) or (clock != "none" and CLOCK not in available):
            return
        self.links, self.clock = tuple(label.strip() for label in labels), clock
        self.clock_first = proposal["clock_first"]

    def repair_candidates(self, progress, request):
        failure = progress.link_failure or {}
        if (self.repair_attempted or not progress.links or failure.get("error") != "skill_link_unconfirmed"
                or failure.get("matching_links") != 0):
            return ()
        return tuple(label for label in failure.get("observed_link_labels", ())
                     if isinstance(label, str) and _mentions_label(request, label))

    def repair_links(self, proposal, progress, candidates, request):
        updated = GroundedTask()
        updated.adopt(proposal, request, {FOLLOW_LINK, CLOCK})
        finished = len(self.links) - len(progress.links)
        completed = self.links[:finished]
        if (len(updated.links) <= finished
                or tuple(map(_label, updated.links[:finished])) != tuple(map(_label, completed))):
            return
        first, *revised_tail = updated.links[finished:]
        if _label(first) not in set(map(_label, candidates)):
            return
        # Repair the failed prefix while retaining subsequent obligations. The model
        # can refine a label in place, even if it omits the rest during its retry.
        matched = next((index for index, label in enumerate(progress.links)
                        if _mentions_label(label, first)), 0)
        tail = []
        for old in progress.links[matched + 1:]:
            if revised_tail and _mentions_label(old, revised_tail[0]):
                tail.append(revised_tail.pop(0))
            else:
                tail.append(old)
        self.links = (*completed, first, *tail)

    def progress(self, turn):
        pending = list(self.links)
        title = clock_value = None
        link_failure = None
        clock_attempts = 0
        calls = {}
        for entry in turn:
            if entry.get("role") == "assistant":
                calls.update({call["id"]: call["function"] for call in entry.get("tool_calls", ())})
            if entry.get("role") != "tool":
                continue
            call = calls.get(entry.get("tool_call_id"))
            if call is None or call["name"] != entry.get("name"):
                continue
            envelope = json.loads(entry["content"])
            evidence = envelope.get("data")
            if not isinstance(evidence, dict):
                continue
            if call["name"] == CLOCK and self.clock != "none":
                clock_attempts += 1
                if envelope["status"] == "ok":
                    clock_value = _clock_value(evidence, self.clock) or clock_value
            elif call["name"] == FOLLOW_LINK and pending:
                args = call["arguments"]
                supplied = [args["label"], *args.get("then_follow", ())]
                verified = evidence.get("verified_hops", ())
                matched = 0
                for label, hop in zip(supplied, verified):
                    if not pending or _label(label) != _label(pending[0]) or not hop.get("title") or not hop.get("url"):
                        break
                    pending.pop(0)
                    title = hop["title"]
                    matched += 1
                if (envelope["status"] == "error" and pending and matched < len(supplied)
                        and _label(supplied[matched]) == _label(pending[0])):
                    link_failure = evidence
        return TaskProgress(tuple(pending), title, self.clock, self.clock_first, clock_value, clock_attempts,
                            link_failure, frozenset(self.blocked_tools))


@dataclass(frozen=True)
class TaskProgress:
    links: tuple[str, ...]
    title: str | None
    clock: str
    clock_first: bool
    clock_value: str | None
    clock_attempts: int
    link_failure: dict | None
    blocked_tools: frozenset[str]

    @property
    def next_tool(self):
        clock_pending = (self.clock != "none" and self.clock_value is None and self.clock_attempts < 2
                         and CLOCK not in self.blocked_tools)
        links_pending = self.links and self.link_failure is None and FOLLOW_LINK not in self.blocked_tools
        if links_pending and not (self.clock_first and clock_pending):
            return FOLLOW_LINK
        return CLOCK if clock_pending else None

    def validate_call(self, call):
        if call.name != self.next_tool:
            raise ValueError(f"Call the pending tool {self.next_tool}.")
        if call.name == FOLLOW_LINK:
            labels = [call.arguments["label"], *call.arguments.get("then_follow", ())]
            if tuple(map(_label, labels)) != tuple(map(_label, self.links[:len(labels)])):
                raise ValueError("Use the pending link labels in order, including repetitions.")

    def response(self):
        parts = []
        if self.links:
            failure = self.link_failure or {}
            labels = failure.get("observed_link_labels", ())
            if failure.get("error") == "skill_link_unconfirmed" and labels:
                options = ", ".join(labels)
                parts.append(f"I couldn't confirm a link named {self.links[0]}. I can see {options}. Which one did you mean?")
            else:
                parts.append(f"I couldn't verify the requested link {self.links[0]}.")
        elif self.title:
            parts.append(f"The page title is {self.title}.")
        if self.clock_value:
            prefix = {"time": "The local time is", "timezone": "The device time zone is",
                      "month": "The current month is", "weekday": "Today is"}.get(self.clock, "The device clock says")
            parts.append(f"{prefix} {self.clock_value}.")
        elif self.clock != "none":
            parts.append("I couldn't verify the current reading from the device clock.")
        return " ".join(parts)
