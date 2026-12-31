"""The wording the repair routes would add to the planning flow.

Dev-only: nothing here is read by a served mission. Each constant names the
production text it would replace or extend if its route were adopted. Examples are
a tea shop's tasting guide: an everyday domain, and not one of the objectives
measured. Slots are ``<<NAME>>`` (the texts carry JSON braces), filled by ``fill``.
"""

from __future__ import annotations

import re

_SLOT = re.compile(r"<<([A-Z_]+)>>")


def fill(text: str, **values: str) -> str:
    """``text`` with every ``<<NAME>>`` replaced in one pass, so a value that itself
    holds ``<<...>>`` is left alone. Raises on a missing or an unused value."""
    wanted = set(_SLOT.findall(text))
    if wanted != set(values):
        raise KeyError(f"slots {sorted(wanted)} were given {sorted(values)}")
    return _SLOT.sub(lambda m: values[m.group(1)], text)


# What the briefs that are shown a design have in common, each part in one place.

_OBJECTIVE_AND_DESIGN = """\
Mission objective:
<<OBJECTIVE>>

The program's design, already decided:
<<DESIGN>>

"""

_DATA_FILES = """\
Data files to create:
<<DATA_FILES>>

"""

_QUALIFIED_TASK = """\
For each data file, write a CONTENT BRIEF: a short natural language description of \
the interesting, substantive content that should go in the file. The file's author \
will work from the design and your brief together. Each of the two decides different \
things.

"""

_FIXED_BY_THE_DESIGN = """\
FIXED by the design, because the program's code depends on it:
- Identifiers: the ids and key names the design states.
- Mechanics: what the program can do with an entry, and the rules it follows.
- Numbers: every value the design gives to something it names.
- State: what the program keeps track of and saves.
When your brief mentions one of these, state it as the design does.

"""

_YOURS = """\
YOURS, which is everything else and the larger part of the work. The design's example \
data only shows the shape of an entry; it is not the content. Invent freely:
- The setting, the tone, and the idea that ties the content together.
- Every name and description a user reads. This includes things the design has already \
named: keep the identifier and the numbers, and give the thing whatever display name \
and story suit it best.
- How the entries relate to each other.
"""

_NEW_MECHANIC = """\
A NEW MECHANIC is anything the program would have to do, check or remember that the \
design does not provide for. Never write one into a brief, because the author would \
take it as decided. If you have one worth adding, put it in "proposals", which is read \
separately. An empty list is a normal answer.

"""

_AMOUNTS_AND_REPLY = """\
Meet every amount the mission objective sets for the content, and write those amounts \
into the brief as the objective states them.

Do NOT describe the file format or structure; that is already defined. Describe WHAT \
the content should be.

Return a JSON object with "briefs", which maps each file path to its content brief \
string, and "proposals", a list.
"""

_ONLY_THE_JSON = "\n\nReturn ONLY the fenced JSON."


#: ROUTE A. Would REPLACE the text of ``content_brief_prompt``
#: (agent/actions/mission_actions.py, pass 1b of goal derivation). Its reply has a
#: ``proposals`` list beside the briefs, which that pass would have to read.
ROUTE_A_BRIEF_PROMPT = (
    _OBJECTIVE_AND_DESIGN
    + _DATA_FILES
    + _QUALIFIED_TASK
    + _FIXED_BY_THE_DESIGN
    + _YOURS
    + """\
- More entries, as many as the objective's amounts ask for, with identifiers and \
numbers of your own. A new entry is welcome whenever it uses a mechanic the design \
already has.
A brief that only repeats the design adds nothing: the author already has the design.

"""
    + _NEW_MECHANIC
    + _AMOUNTS_AND_REPLY
    + """\
Example, for a tea shop's tasting guide whose design has a tea with the id `assam`, a \
steeping time of 240 seconds, and a timer that can run more than once for the same \
leaves:
{"briefs": {"teas.yaml": "Teas in the amounts the objective states, told by a \
shopkeeper who remembers who drank what. `assam` (240 seconds) is sold as Night \
Shift, the tea the bakers next door buy before dawn; its note warns that they like it \
too strong. A new tea, `silver_needle` (300 seconds), is its opposite: pale, slow, \
and good for three steepings with the timer the design already has. Its note sends \
anyone who finds it too quiet back to Night Shift, so the two describe each other."}, \
"proposals": [{"idea": "Steeping times that change with the hardness of the water", \
"needs": "a water setting that the design does not have"}]}"""
    + _ONLY_THE_JSON
)


#: ROUTE A2: route A with the identifiers of the design's data listed
#: (``measures.identifier_table``). A new entry is described without an identifier,
#: which is the one thing route A allows and this does not.
ROUTE_A2_BRIEF_PROMPT = (
    _OBJECTIVE_AND_DESIGN
    + """\
The identifiers in the design's data, copied out of it by a script. A name in brackets \
is what the design's example data calls that thing for a user:
<<IDENTIFIERS>>

"""
    + _DATA_FILES
    + _QUALIFIED_TASK
    + _FIXED_BY_THE_DESIGN
    + """\
The identifiers in the list above are exact. Write each one letter for letter as it \
stands there, even where it is shorter or plainer than the name a user reads: the tea \
`assam` stays `assam` when it is sold as Night Shift, and does not become \
`night_shift`. An identifier that the design does not have is a proposal, never part \
of a brief.

"""
    + _YOURS
    + """\
- More entries, as many as the objective's amounts ask for, with numbers of your own. A \
new entry is welcome whenever it uses a mechanic the design already has. Call it by the \
name a user reads and give it no identifier; if you want to suggest one, put it in \
"proposals".
A brief that only repeats the design adds nothing: the author already has the design.

"""
    + _NEW_MECHANIC
    + _AMOUNTS_AND_REPLY
    + """\
Example, for a tea shop's tasting guide whose design has a tea with the id `assam`, a \
steeping time of 240 seconds, and a timer that can run more than once for the same \
leaves:
{"briefs": {"teas.yaml": "Teas in the amounts the objective states, told by a \
shopkeeper who remembers who drank what. `assam` (240 seconds) is sold as Night \
Shift, the tea the bakers next door buy before dawn; its note warns that they like it \
too strong. A new tea, Silver Needle (300 seconds), is its opposite: pale, slow, and \
good for three steepings with the timer the design already has. Its note sends anyone \
who finds it too quiet back to Night Shift, so the two describe each other."}, \
"proposals": [{"idea": "The identifier `silver_needle` for the new tea Silver Needle", \
"needs": "an identifier that the design does not have"}, {"idea": "Steeping times that \
change with the hardness of the water", "needs": "a water setting that the design does \
not have"}]}"""
    + _ONLY_THE_JSON
)


#: ROUTE B, first call. Would be a NEW step before ``design_initial``
#: (flows/code_core/design_and_plan.cue); pass 1b's content-brief call would go.
ROUTE_B_CONCEPT_PROMPT = """\
Mission objective:
<<OBJECTIVE>>

Write the CONTENT CONCEPT for this project: a short natural language description of \
the interesting, substantive content the finished program should hold. Content is what \
a user reads and meets in the program: its entries, their names and descriptions, and \
how they belong together. Nothing has been designed yet. The program will be designed \
around your concept, so choose what makes the content worth having.

Cover:
- The setting, the tone, and the idea that ties the content together.
- The main entries by name, with the detail that makes each one interesting and the \
way they refer to each other.
- What an entry does differently from the others, where that matters. Say it as \
something a user would notice. Each such idea is something the program will have to \
support, so choose the ones that earn their place.

Meet every amount the mission objective sets for the content, and write those amounts \
into the concept as the objective states them.

Do NOT describe files, data formats, modules or code. The design decides those.

Example, for a tea shop's tasting guide:
Teas in the amounts the objective states, told by a shopkeeper who remembers who drank \
what. Night Shift is a strong Assam that the bakers next door buy before dawn; steeped \
too long it turns bitter, and the guide says so when it happens. Silver Needle is its \
opposite: pale, slow, and good for three steepings, each with a tasting note of its \
own. The note on each tea sends an unhappy drinker to the other, so the two describe \
each other.

Return ONLY the concept, as plain prose, with every name written the way a user should \
read it."""


#: ROUTE B, second call. Would be a NEW section of
#: prompts/design_and_plan/design_architecture.yaml, after ``objective`` and present
#: only when there is a concept. ``concept_decisions`` would be a new field of the
#: stored architecture. ``{context.content_concept}`` is the template's own slot.
ROUTE_B_DESIGN_ADDITION = """\
## Content Concept
This was written from the objective, before any design. It decides the project's \
content: the authors of the data files will work from it and from your design together.

{context.content_concept}

Build the design on this concept:
- Keep its names and ideas. Where a user will read a name, use it exactly as the \
concept writes it, and make the identifier from it (`Silver Needle` becomes \
`silver_needle`). Take the entries in your data shape examples from the concept.
- Find every mechanic the concept implies: anything the program must do, check or \
remember for an idea in it to be true. Give each one an owner in the design: the module \
whose responsibility names it, and the data key or state field that carries it.
- Set the numbers and rules the concept leaves open. Those are yours to decide.
- If the design cannot support an idea, decline it openly. Decline when the idea \
conflicts with the objective or with another idea, or would cost the program more than \
it adds. Do not leave it out without saying so, and do not half-support it. Declining a \
mechanic does not remove the entry it belonged to: the entry stays, without that \
mechanic.
- Where the concept and the objective disagree, follow the objective.

Report what you decided in one more top-level key of the blueprint, \
`concept_decisions`: one entry for each thing the concept names and one for each \
mechanic it implies. `decision` is "kept" or "declined". A kept idea states its \
`owner`; a declined one states its `reason`.
Example, for a tea shop's tasting guide:
```json
"concept_decisions": [
  {"idea": "Silver Needle", "decision": "kept", "owner": "teas.yaml: silver_needle"},
  {"idea": "Silver Needle has a different note for each steeping", "decision": "kept", \
"owner": "timer.py: counts steepings; teas.yaml: steeping_notes"},
  {"idea": "The guide says when a tea was steeped too long", "decision": "declined", \
"reason": "the program cannot know when the user takes the leaves out"}
]
```"""


#: ROUTE C, the call after route B's two. Would REPLACE ``content_brief_prompt`` as
#: route A's text would, in a flow that also takes both of route B's texts.
ROUTE_C_BRIEF_PROMPT = (
    """\
Mission objective:
<<OBJECTIVE>>

The content concept, written before there was any design:
<<CONCEPT>>

The program's design, built on that concept and now decided:
<<DESIGN>>

What the design says became of the concept's ideas:
<<DECISIONS>>

"""
    + _DATA_FILES
    + """\
For each data file, write a CONTENT BRIEF: a natural language description of the \
interesting, substantive content that should go in the file. The file's author will \
work from the design and your brief together and will not see the concept. Your briefs \
carry the concept into the design's structure, so anything of it that you leave out is \
lost to the author.

"""
    + _FIXED_BY_THE_DESIGN
    + """\
Where the concept says something else about one of these, the design is right.

FROM THE CONCEPT, which is everything else and the larger part of the work. The \
design's example data only shows the shape of an entry; it is not the content. Carry \
over, in the detail the concept gives and not as a summary:
- The setting, the tone, and the idea that ties the content together.
- Every name and description a user reads, with the names written as the concept writes \
them. This includes things the design has already named: keep the identifier and the \
numbers, and give the thing the concept's name and story.
- How the entries relate to each other.
- Every entry, in the brief of the file whose structure holds its kind. Where the \
objective's amounts ask for more entries, add your own. An entry the design does not \
have yet gets an identifier and numbers from you, and is welcome whenever it uses a \
mechanic the design already has.

FIND EACH IDEA OF THE CONCEPT A PLACE. An idea has a place when the design's data has a \
key that holds it and, if the program must act on it, a module or a state field that \
does. The list of what became of the ideas says where to look; the design itself is \
what counts.
- An idea with a place goes into the brief of the file that holds it.
- An idea without one may still fit the structure as it stands. Put it in a text that a \
user reads anyway, such as a description, worded so that it promises nothing the \
program does not do.
- An idea that would need a change to the design goes in "proposals" and stays out of \
the briefs.
- An idea the design declined is settled. Keep the entry it belonged to, without that \
idea, and do not bring the idea back in other words.

"""
    + _NEW_MECHANIC
    + _AMOUNTS_AND_REPLY
    + """\
Example, for a tea shop's tasting guide. The concept sells an Assam as Night Shift to \
the bakers next door, gives Silver Needle a tasting note for each steeping, warns a \
user who steeps too long, and has a shop cat who sleeps on the tin that sold best that \
day. The design has the ids `assam` (240 seconds) and `silver_needle` (300 seconds) and \
a key `steeping_notes`, and it declined the warning:
{"briefs": {"teas.yaml": "Teas in the amounts the objective states, told by a \
shopkeeper who remembers who drank what. `assam` (240 seconds) is Night Shift, the \
strong tea the bakers next door buy before dawn. `silver_needle` (300 seconds) is \
Silver Needle, its opposite, pale and slow; its `steeping_notes` go from melon to hay to \
warm stone. Its description says that the shop cat likes to sleep on the tin. The \
description of each tea sends an unhappy drinker to the other, so the two describe each \
other."}, "proposals": [{"idea": "The shop cat moves to the tin that sold best that \
day", "needs": "a count of sales that the design does not keep"}]}"""
    + _ONLY_THE_JSON
)


#: ROUTE B FRAMED: route B's concept and design, with no call added. Would REPLACE the
#: content canon in the author's prompt (agent/renderers.py ``render_design_canon``),
#: after the architecture notes; the file's directive then carries no content.
ROUTE_B_FRAME = """\
The content canon of this project is the content concept below. It was written first, \
and the design was then built on it. The two decide different things.

THE CONCEPT is the source of the content: the setting, the tone, every name and \
description a user reads, the entries, and how they refer to each other. Write \
<<FILE>> from it. Write its names as it writes them, bring over its detail and not a \
summary of it, and invent only where it is silent. An entry that belongs in another \
data file goes there; refer to it by its identifier.

THE DESIGN decides everything the program depends on: identifiers, key names, numbers, \
rules, and what the program keeps track of. You find it in the data contracts, the \
state contracts and the architecture notes.
- Where the concept says something else about one of these, write what the design says.
- An entry that the design already names keeps the identifier and the numbers it has \
there. Its name and its story come from the concept.
- An entry that the design does not name gets an identifier formed like the design's own.
- An idea of the concept that the contracts have no key for, or a rule that the \
contracts and notes do not mention, is not something the program does. Put it in a text \
that a user reads anyway, worded so that it promises nothing, or leave it out. Never \
add a key for it.

<<DECLINED>>The content concept:
<<CONCEPT>>"""

#: The part of the frame that is there when the design declined something. Its lines
#: are written by code from the design's own ``concept_decisions``.
ROUTE_B_FRAME_DECLINED = """\
NOT PART OF THIS DESIGN. The design declined these ideas of the concept, for the reason \
in brackets. Where the concept speaks of one, pass over it: keep the entry it belongs \
to, and write the entry without the idea.
<<IDEAS>>

"""


#: The judge's standing instructions, one copy in the pack's README.
JUDGE_README = """\
# Reading pack

Each file in `items/` is one independent question about planning documents for a small \
software project. Read one file, answer it, and write the answer to \
`verdicts/<id>.json` in this directory, in the form the file asks for. Answer from the \
file's text alone. Do not compare files with each other, and do not try to work out how \
a text was made. Every item needs an answer.
"""

JUDGE_RICHNESS = """\
# <<ID>>

Two people each wrote a description of the content that a project should have. An author \
will write the project's content from one of them.

## The project's objective
<<OBJECTIVE>>

## Description 1
<<FIRST>>

## Description 2
<<SECOND>>

## Question
Which description gives the author more substantive, interesting content to build? Judge \
the ideas and the detail an author could use. Length on its own is not a merit, and \
neither is formatting. Answer "1", "2" or "level".

Write `verdicts/<<ID>>.json`:
{"id": "<<ID>>", "verdict": "1" | "2" | "level", "reason": "<one or two sentences>"}
"""

JUDGE_DESIGN = """\
# <<ID>>

Two architects each wrote a design for the same project. An author who sees only the \
objective and one design will write all of the code and data.

## The project's objective
<<OBJECTIVE>>

## Design 1
<<FIRST>>

## Design 2
<<SECOND>>

## Question
Which design would the author implement with less guessing? Look for behaviour the \
objective asks for that has no owner, data whose shape or meaning is left open, and \
rules or numbers the author would have to make up. Length on its own is not a merit. \
Answer "1", "2" or "level".

Write `verdicts/<<ID>>.json`:
{"id": "<<ID>>", "verdict": "1" | "2" | "level", "reason": "<one or two sentences>"}
"""

JUDGE_AUDIT = """\
# <<ID>>

An author will write a project from the design and the content brief below, and is told \
that both are binding.

## The project's objective
<<OBJECTIVE>>

## The design
<<DESIGN>>

## Ideas the design says it declines
<<DECLINED>>

## The content brief
<<BRIEF>>

## Question
List every place where the two contradict each other, or where the brief asks for a \
mechanic the design has no owner for. Give each place one of these kinds:
- "contradiction": the design and the brief say different things about the same thing \
(an identifier, a number, a rule, what is stored).
- "display_name": the design's example data and the brief give one and the same entry \
two different names for a user to read, and agree otherwise.
- "unowned": the brief needs the program to do, check or remember something, and \
nothing in the design does.
- "declined": the brief asks for something that the design lists above as declined.
Content the design does not mention is none of these: a brief is expected to add names, \
descriptions and entries. List each place once. An empty list is a valid answer.

Write `verdicts/<<ID>>.json`, where `count` is the length of `places`:
{"id": "<<ID>>", "count": <number>, "places": [{"kind": "contradiction" | "unowned" | \
"display_name" | "declined", "design": "<what the design says>", "brief": "<what the brief says>"}]}
"""

JUDGE_FILE_AUDIT = """\
# <<ID>>

A program was designed, and an author then wrote the data below for it. The program's \
code follows the design.

## The project's objective
<<OBJECTIVE>>

## The design
<<DESIGN>>

## The data as written
<<FILES>>

## Question
List every place where the data disagrees with the design. Give each place one of these \
kinds:
- "identifier": something the design names has another identifier in the data, a key is \
spelt differently or was added, or the data refers to an identifier that neither the \
design nor the data has.
- "mechanic": the data promises or needs something that the design gives the program no \
way to do, check or remember, or it breaks a rule the design states.
- "number": the data gives another value to something the design puts a number on.
- "name": something the design names for a user to read has another name in the data.
The design's example data is a minimal sample, and the data is expected to extend it. \
More entries, names and descriptions are not disagreements, and neither is a sample \
entry that was left out, unless something else in the design refers to it. A design may \
declare data files that are not shown here; do not count their absence. List each place \
once, under the kind that fits best. An empty list is a valid answer.

Write `verdicts/<<ID>>.json`, where `count` is the length of `places`, and quote the \
lines themselves:
{"id": "<<ID>>", "count": <number>, "places": [{"kind": "identifier" | "mechanic" | \
"number" | "name", "design": "<the line of the design>", "file": "<the line of the data>"}]}
"""

JUDGE_FILE_RICHNESS = """\
# <<ID>>

Two authors each wrote the data for the same project, each for a program of its own \
design. What is in the data is what a user of the finished program will read and meet.

## The project's objective
<<OBJECTIVE>>

## Data 1
<<FIRST>>

## Data 2
<<SECOND>>

## Question
Which data gives a user the richer and more engaging content for this objective? Judge \
what a user would read and meet: the ideas, the detail, the voice, and how the entries \
belong together. Do not judge the file format, how many files the data is split into, \
or the names of keys. Length on its own is not a merit. Answer "1", "2" or "level".

Write `verdicts/<<ID>>.json`:
{"id": "<<ID>>", "verdict": "1" | "2" | "level", "reason": "<one or two sentences>"}
"""
