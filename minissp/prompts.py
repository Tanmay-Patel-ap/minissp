from __future__ import annotations

import re

TAGS = ("think", "search", "information", "answer", "question")
_YESNO_LINE_RE = re.compile(
    r"^(?:Question\s+\d+:\s*)?(?:is|are|was|were|did|does|do|can|could|should|would|has|have|had)\b",
    re.IGNORECASE,
)

TERMINAL_TAG_BY_ROLE = {
    "solver": "answer",
    "rag_solver": "answer",
    "proposer": "question",
}

_PROTOCOL_BLOCK = """\
You must follow this output protocol exactly:
- Put all of your reasoning inside <think> and </think>.
- To search the web, write a query inside <search> and </search>. The search \
results will be returned to you inside <information> and </information>. Do \
not ever write <information> yourself.
- Every tag you open must be closed. Tags are never nested inside one another.
- Write nothing outside of tags.
- Write plain tags only (for example <search>query</search>, never <search attr=...> or <br/>).\
"""

_PROPOSER_WORKED_EXAMPLE = """\
Example (fictional demo — NEVER copy these names or facts; target answer: "Maren Solberg", required searches: 2):
<think>I need a 2-hop question whose ONLY answer is "Maren Solberg", without naming her or copying a sentence. First I will search about Maren Solberg to find a connected bridge entity.</think>
<search>Maren Solberg collaborator observatory</search>
<information>
(Title: "Maren Solberg") Maren Solberg was a botanist who catalogued alpine moss specimens with Henrik Lindholm at Brevik Observatory and published the first Nordic lichen atlas.
</information>
<think>Bridge entity: Henrik Lindholm. Now I will search for a verifiable fact about Henrik Lindholm that does not mention Maren Solberg.</think>
<search>Henrik Lindholm director Oslo academy</search>
<information>
(Title: "Henrik Lindholm") Henrik Lindholm served as director of the Oslo Coastal Science Academy from 1954 to 1968.
</information>
<think>Check before writing:
- Grounded & role-accurate: the retrieved docs say Maren Solberg (not Henrik Lindholm) published the Nordic lichen atlas.
- Unambiguous: only one botanist published the first Nordic lichen atlas with the 1954-1968 director of the Oslo Coastal Science Academy.
- No leak: neither "Maren" nor "Solberg" appears.
- Self-contained: no mention of passages, search results, or dangling pronouns; ends with "?".</think>
<question>Who published the first Nordic lichen atlas alongside the scientist who directed the Oslo Coastal Science Academy from 1954 to 1968?</question>
"""


def proposer_prompt(answer: str, n: int, examples: str) -> str:
    turn_word = "search" if n == 1 else "searches"
    return f"""\
You are a question designer. You are given an answer, and your job is to write \
one search-intensive question whose correct answer is exactly that answer.

The answer is: {answer}

{_PROTOCOL_BLOCK}
- When you are done searching, write your final question inside <question> and \
</question>. That is the last thing you write.

Requirements for your question:
1. Use exactly {n} {turn_word} (exactly {n} <search>...</search> blocks) before \
writing your question. Not fewer, not more.
2. Use the retrieved information to ground the question in real, verifiable \
facts, so that another model with the same search tool can find the answer.
3. The question must be answerable with the given answer and with nothing else \
— it must have a single unambiguous answer.
4. Do NOT reveal the answer in the question. The answer string must not appear \
in the question, in any casing or wording.
5. The question must be self-contained: it may not refer to "the passage", \
"the text above" or the search results.
6. Write at least 10 words.

Here are examples of the style of question expected. They are unrelated to \
your answer; copy only their style, never their content.

{examples}

Begin now with <think>.\
"""


def _clean_style_examples(examples: str) -> str:
    kept = []
    for raw in examples.splitlines():
        line = raw.strip()
        if not line or _YESNO_LINE_RE.search(line):
            continue
        line = re.sub(r"^Question\s+\d+:\s*", "", line)
        if line:
            kept.append(f"Question {len(kept) + 1}: {line}")
    return "\n".join(kept)


def proposer_prompt_v2(answer: str, n: int, examples: str = "") -> str:
    turn_word = "search" if n == 1 else "searches"
    hop_hint = (
        "Find one specific, verifiable fact that uniquely identifies the answer."
        if n == 1 else
        f"Chain {n} connected facts: first search the target answer to discover a bridge "
        f"entity, then search the bridge entity to describe it indirectly without naming "
        f"the bridge or the answer."
    )
    cleaned_examples = _clean_style_examples(examples) if examples else ""
    example_block = (
        "\nAdditional style examples (copy only their phrasing style, never their entities):\n"
        f"{cleaned_examples}\n"
        if cleaned_examples else ""
    )
    return f"""\
You are a multi-hop question designer. Given a target answer, search the corpus and write \
ONE self-contained question whose ONLY correct answer is that target answer.

Target answer: {answer}
Required searches: {n} {turn_word}

{_PROTOCOL_BLOCK}
- When you are done searching, write your final question inside <question> and \
</question>. That is the last thing you write.

Quality rules:
1. Perform exactly {n} distinct, non-empty <search>...</search> calls before writing <question>.
2. {hop_hint}
3. Unambiguous: anchor the entity type, era/year, or place so ONLY "{answer}" fits. \
Never start with vague pronouns ("he", "she", "it", "they") or ask broad questions \
("Which famous movie...", "What city near a river...").
4. Do NOT reveal the answer (or any distinctive word/surname from it) in the question, \
in any casing or spelling.
5. Self-contained: never mention "the passage", "the text", "above", "search results", \
"the document", or "the article".
6. Write 12 to 45 words and end with a single "?".
7. Inside your final <think>, confirm: (a) the exact answer appears in retrieved docs, \
(b) your question asks for "{answer}" itself and NOT a collaborator/student/spouse/bridge entity, \
(c) no other entity fits your question, (d) the answer is not leaked.

{_PROPOSER_WORKED_EXAMPLE}{example_block}
Do NOT emit HTML tags like <br/> or markdown around tags. Output begins inside <think>.\
"""


def get_proposer_prompt(answer: str, n: int, examples: str, version: str = "v2") -> str:
    if version == "v1":
        return proposer_prompt(answer, n, examples)
    if version == "v2":
        return proposer_prompt_v2(answer, n, examples)
    raise ValueError(f"unknown proposer_prompt_version {version!r}; expected 'v1' or 'v2'")


def solver_prompt(question: str) -> str:
    return f"""\
You are a research assistant answering a question with the help of a search \
tool.

Question: {question}

{_PROTOCOL_BLOCK}
- You may alternate <think> and <search> as many times as you need. After each \
search you will receive an <information> block; read it, think again, and \
search again if the answer is still not certain.
- When you know the answer, write it inside <answer> and </answer>. That is the \
last thing you write.

Keep the content of <answer> short: just the answer itself (an entity, a date, \
a number or a short phrase), with no explanation and no full sentence.

Do NOT emit HTML tags like <br/> or markdown around tags. Output begins inside <think>.\
"""


def solver_no_search_prompt(question: str) -> str:
    return f"""\
Answer the following question from memory without searching.
Question: {question}
Write only <answer>your short answer</answer> and nothing else. If unsure, write <answer>unknown</answer>.\
"""


def wrapup_nudge(role: str) -> str:
    if role == "proposer":
        return "\n<think>Search budget reached. Write my final unambiguous question now.</think>\n<question>"
    return "\n<think>Search budget reached. Write my final short answer now.</think>\n<answer>"


def rag_solver_prompt(question: str, information: str, preseed_tag: bool = False) -> str:
    suffix = "\n\n<answer>" if preseed_tag else ""
    return f"""\
You are a research assistant. Answer the question using ONLY the documents \
below. You have no search tool and you may not use outside knowledge.

Documents:
{information}

Question: {question}

Rules:
- Answer in a single turn. Do not write <search> or <think>.
- Write only <answer>your answer</answer> and nothing else (example format: <answer>Paris</answer>).
- Keep the answer short: just the answer itself (an entity, a date, a number or \
a short phrase).
- Only write <answer>unknown</answer> if the documents truly do not contain enough \
evidence to determine the answer.{suffix}\
"""


def judge_prompt(question: str, targets: list[str], prediction: str) -> str:
    gold = "\n".join(f"- {t}" for t in targets)
    return f"""\
You are grading a short answer. Decide whether the predicted answer means the \
same thing as any one of the gold answers.

Question: {question}

Gold answers (any one of these counts as correct):
{gold}

Predicted answer: {prediction}

Grading rules:
- Judge meaning, not wording: different casing, punctuation, articles, word \
order, abbreviations, or extra qualifying words are fine if the substance \
matches.
- A prediction that is more specific than the gold answer but still names the \
same thing is Correct.
- An empty, evasive, or "unknown" prediction is Wrong.
- A prediction naming a different entity, date or number is Wrong.

Answer with exactly one word: Correct or Wrong. Write nothing else — no \
punctuation, no explanation.\
"""
