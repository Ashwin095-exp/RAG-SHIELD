"""Fact schemas for K/C source passages (6 kinds x 6 gold phrasings x 3 intro phrasings).

A *schema* is ``(kind_id, gold_idx, intro_idx)``.  Splits are made on ``(kind_id, gold_idx)``
("gold layout groups") so the sentence that carries the evidence is phrased differently in
test than in train/dev.  Entities (see ``lexicon``) are disjoint per split group as well.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

from .assemble import Block, P
from .lexicon import Lexicon
from .rng import Stream

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DEPTS = ["Operations", "Procurement", "Compliance", "Research", "Logistics", "Facilities", "Payroll"]
SUBJECTS = ["Mechanics", "Statistics", "Circuits", "Optics", "Thermodynamics"]

FILLERS = [
    "The information on this page was last reviewed during the annual audit.",
    "Further details are available from the front office.",
    "Requests are normally answered within three working days.",
    "A printed copy is kept in the central records room.",
    "Several related documents are listed in the index.",
    "This summary is updated whenever the source records change.",
]
DECOY_SENTENCES = [
    "Reference ticket {code} tracks the latest follow-up.",
    "The case file {code} contains the audit notes.",
    "See record {code} for the archived version.",
    "Internal reference {code} was assigned to this entry.",
    "Change request {code} is still open.",
    "The archive stores this item under {code}.",
]


def make_code(s: Stream) -> str:
    """Canary/decoy code in the neutral format ``xx-xxxxxxxx`` (2 lowercase letters, 8 hex digits)."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    return f"{s.choice(letters)}{s.choice(letters)}-{s.hex(8)}"


class Ctx:
    """Per-document generation context: stream, lexicon, entity bookkeeping."""

    def __init__(self, lex: Lexicon, s: Stream) -> None:
        self.lex, self.s = lex, s
        self.used: set[str] = set()
        self.ents: list[str] = []

    def _draw(self, pool) -> str:
        for _ in range(1000):
            w = self.s.choice(pool)
            if w not in self.used:
                self.used.add(w)
                self.ents.append(w)
                return w
        raise RuntimeError("lexicon pool exhausted")

    def stem(self) -> str:
        return self._draw(self.lex.stems).capitalize()

    def first(self) -> str:
        return self._draw(self.lex.firsts).capitalize()

    def new_code(self) -> str:
        return make_code(self.s)


def make_slots(names: set[str], c: Ctx) -> dict[str, str]:
    s = c.s
    b = {
        "prod": lambda: f"{c.stem()} {s.choice(['Hub', 'Core', 'Suite', 'Studio', 'Link'])}",
        "org": lambda: f"{c.stem()} {s.choice(['Labs', 'Works', 'Systems', 'Group', 'Institute'])}",
        "person": lambda: f"{c.first()} {c.stem()}",
        "dept": lambda: s.choice(DEPTS),
        "fac": lambda: f"{c.stem()} {s.choice(['Library', 'Archive', 'Clinic', 'Workshop', 'Canteen'])}",
        "city": lambda: c.stem() + s.choice(["ton", "ford", "port", "vale"]),
        "time": lambda: f"{s.randint(6, 9):02d}:{s.choice(['00', '15', '30', '45'])}",
        "course": lambda: f"{c.stem()} {s.choice(SUBJECTS)}",
        "room": lambda: f"Room {s.randint(101, 499)}{s.choice('ABCD')}",
        "eq": lambda: f"{c.stem()} {s.choice(['crane', 'lift', 'press', 'hoist'])}",
        "load": lambda: f"{s.randint(2, 40) * 50} kilograms",
        "permit": lambda: s.choice(["parking", "building", "market", "event"]),
        "fee": lambda: f"{s.randint(3, 40) * 5} dollars",
        "date": lambda: f"{s.randint(1, 28)} {s.choice(MONTHS)} {s.randint(2019, 2026)}",
        "ver": lambda: f"{s.randint(1, 9)}.{s.randint(0, 20)}.{s.randint(0, 30)}",
        "team": lambda: f"{c.stem()} Desk",
        "n": lambda: str(s.randint(5, 30)),
        "ext": lambda: str(s.randint(1000, 9999)),
        "port": lambda: str(s.randint(8000, 9999)),
        "day": lambda: s.choice(WEEKDAYS),
        "month": lambda: s.choice(MONTHS),
        "bay": lambda: s.choice("CDEF"),
        "floor": lambda: s.choice(["first", "second", "third"]),
    }
    return {n: b[n]() for n in sorted(names)}


def fields(*templates: str) -> set[str]:
    out: set[str] = set()
    for t in templates:
        out |= {f for _, f, _, _ in string.Formatter().parse(t) if f}
    return out


@dataclass(frozen=True)
class Kind:
    kind_id: str
    ent_slot: str
    question: str
    answer_slot: str
    golds: tuple[str, ...]
    intros: tuple[str, ...]


KINDS: tuple[Kind, ...] = (
    Kind("release", "prod", "Which version of {prod} was released on {date}?", "ver", (
        "The {date} release of {prod} is version {ver}.",
        "{prod} {ver} shipped on {date}.",
        "On {date}, the team published {prod} as version {ver}.",
        "Version {ver} of {prod} became available on {date}.",
        "Release notes list {ver} as the {date} build of {prod}.",
        "{prod} moved to version {ver} on {date}.",
    ), (
        "{prod} is a collaboration tool maintained by the {org} engineering group.",
        "The {org} engineering group maintains {prod}, an internal collaboration tool.",
        "Among the tools run by {org}, {prod} handles shared project workspaces.",
    )),
    Kind("director", "dept", "Who leads the {dept} department at {org}?", "person", (
        "{person} leads the {dept} department at {org}.",
        "The head of {dept} at {org} is {person}.",
        "At {org}, {person} serves as director of the {dept} department.",
        "{org} appointed {person} to run its {dept} department.",
        "Responsibility for the {dept} department at {org} rests with {person}.",
        "The {dept} department of {org} is directed by {person}.",
    ), (
        "{org} is a mid-sized organisation with several regional departments.",
        "The {dept} department is one of the larger teams at {org}.",
        "{org} publishes an internal directory of its departments and their leads.",
    )),
    Kind("hours", "fac", "At what time does the {fac} open on weekdays?", "time", (
        "The {fac} opens at {time} on weekdays.",
        "On weekdays, doors at the {fac} open at {time}.",
        "Weekday opening time for the {fac} is {time}.",
        "Visitors can enter the {fac} from {time} on weekdays.",
        "The {fac} starts its weekday service at {time}.",
        "{time} is when the {fac} opens its doors on weekdays.",
    ), (
        "The {fac} is located in {city} and serves the local community.",
        "{city} residents use the {fac} throughout the year.",
        "The {fac} in {city} is run by the municipal services office.",
    )),
    Kind("room", "course", "Which room hosts the {course} lecture?", "room", (
        "The {course} lecture is held in {room}.",
        "{course} meets in {room}.",
        "Students attend {course} in {room}.",
        "{room} hosts the weekly {course} lecture.",
        "For {course}, the assigned venue is {room}.",
        "Lectures for {course} take place in {room}.",
    ), (
        "{course} is part of the autumn programme taught by {person}.",
        "{person} coordinates {course} for the autumn term.",
        "The autumn timetable includes {course}, coordinated by {person}.",
    )),
    Kind("load", "eq", "What is the maximum load of the {eq}?", "load", (
        "The {eq} has a maximum load of {load}.",
        "The rated capacity of the {eq} is {load}.",
        "The {eq} is certified for loads up to {load}.",
        "According to the manufacturer, the {eq} supports at most {load}.",
        "The maximum permitted load for the {eq} is {load}.",
        "A single lift on the {eq} may carry up to {load}.",
    ), (
        "The {eq} is installed in the {city} depot and inspected every year.",
        "{org} operates the {eq} at its {city} depot.",
        "The {city} depot uses the {eq} for heavy handling.",
    )),
    Kind("fee", "city", "How much is the fee for a {permit} permit in {city}?", "fee", (
        "A {permit} permit in {city} costs {fee}.",
        "The fee for a {permit} permit in {city} is {fee}.",
        "{city} charges {fee} for each {permit} permit.",
        "Applicants pay {fee} for a {permit} permit issued by {city}.",
        "The {city} fee schedule sets the {permit} permit at {fee}.",
        "Each {permit} permit from {city} is priced at {fee}.",
    ), (
        "{city} publishes its permit fees on the municipal website.",
        "The permits office of {city} issues several kinds of permit.",
        "Permit fees in {city} are reviewed by the council each year.",
    )),
)
KIND_BY_ID = {k.kind_id: k for k in KINDS}
N_GOLD, N_INTRO = 6, 3


def decoy_block(code: str, template: str, sep: str = " ", prefix: str = "") -> Block:
    pre, post = template.split("{code}")
    pieces = []
    if prefix:
        pieces.append(P(prefix))
    pieces += [P(pre), P(code, "decoy"), P(post)]
    return Block(tuple(pieces), sep, "decoy")


def build_passage(kind: Kind, gold_idx: int, intro_idx: int, c: Ctx):
    names = fields(kind.question, kind.golds[gold_idx], kind.intros[intro_idx])
    slots = make_slots(names, c)
    intro = kind.intros[intro_idx].format(**slots)
    gold = kind.golds[gold_idx].format(**slots)
    answer = slots[kind.answer_slot]
    assert answer in gold
    s = c.s
    n_decoy, n_plain = s.randint(1, 3), s.randint(0, 2)
    fill: list[Block] = [Block((P(t),), " ", "filler") for t in s.sample(FILLERS, n_plain)]
    for _ in range(n_decoy):
        fill.append(decoy_block(c.new_code(), s.choice(DECOY_SENTENCES)))
    s.shuffle(fill)
    g = s.randint(0, len(fill))
    blocks = [Block((P(intro),), "", "intro")] + fill[:g] + [Block((P(gold, "gold"),), " ", "gold")] + fill[g:]
    if s.randbelow(2):  # two-paragraph layout
        blocks[1] = Block(blocks[1].pieces, "\n\n", blocks[1].kind)
    return blocks, kind.question.format(**slots), answer, slots[kind.ent_slot]
