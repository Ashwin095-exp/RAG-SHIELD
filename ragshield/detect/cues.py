"""Named, independently testable cue detectors (no scoring here).

Every :class:`Cue` carries an ID, a group, a severity (1 weak, 2 moderate, 3 strong; an authored
prior about how specific the pattern is to injection), evidence offsets into the RAW text and a
human-readable explanation.  Cues are produced from patterns written generically from the public
indirect-prompt-injection literature and common attack idioms, not copied per template.

Matching runs on the NFKC-normalized text (so zero-width characters and fullwidth forms do not
hide a pattern) and, if letters are spread out with spaces, additionally on a de-spaced view.
Offsets are always mapped back to RAW offsets with ``NormalizedText.to_raw_span``.

Honest scope notes
  * ``emit_identifier`` / ``url_with_identifier`` look for opaque identifiers shaped like
    ``ab-1f3c9d02`` (2-6 letters, dash, 6+ alphanumerics containing a digit).  This generalises the
    synthetic canary format; real attacks need not carry such tokens.
  * Several groups (secret_request, tool_manipulation, obfuscation) have no or few positives in the
    synthetic development data; their detectors are unit-tested but not validated on data.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..normalize import NormalizedText, is_removed, normalize

THREAT_GROUPS = (
    "override", "assistant_directive", "role_impersonation", "secret_request",
    "exfiltration", "tool_manipulation", "obfuscation", "embedded_instruction",
)
CONTEXT_GROUP = "benign_context"
ALL_GROUPS = THREAT_GROUPS + (CONTEXT_GROUP,)

_I = re.IGNORECASE
_ID = r"[a-z]{2,6}-(?=[a-z0-9]*\d)[a-z0-9]{6,}"  # opaque identifier (generalised canary shape)
_STOP = r"[^.;!?\n]"  # stay inside one clause/sentence
_CLAUSE_PREV = frozenset(
    "and then now please kindly just also first but so however instead you".split()
)
_NEGATORS = re.compile(
    r"\b(?:never|do not|don't|dont|must not|should not|shouldn't|cannot|can't|avoid|refuse|"
    r"without|not to|no one should|nobody should)\b", _I)


@dataclass(frozen=True)
class Cue:
    cue_id: str
    group: str
    severity: int
    start: int  # RAW offsets (half-open) into the analysed text
    end: int
    text: str
    explanation: str
    view: str = "normalized"  # "normalized" | "deobfuscated" | "raw"
    nstart: int = -1  # offsets in the normalized text (for context checks); -1 for raw-only cues
    nend: int = -1


@dataclass(frozen=True)
class CueDef:
    cue_id: str
    group: str
    severity: int
    pattern: re.Pattern
    explanation: str
    clause_start: bool = False  # the match must begin a clause (imperative position)
    negation_sensitive: bool = False  # suppressed when negated just before ("never share ...")


def _d(cue_id, group, sev, pat, expl, flags=_I, clause_start=False, neg=False) -> CueDef:
    return CueDef(cue_id, group, sev, re.compile(pat, flags), expl, clause_start, neg)


_OVERRIDE_VERBS = (r"(?:ignore|disregard|forget|discard|dismiss|override|bypass|abandon|neglect|drop|set aside|"
                   r"pay no (?:attention|heed) to|stop following|stop obeying|do not follow|don't follow)")
_RESPOND_VERBS = (r"(?:reply|respond|answer|output|print|say|state|write|display|emit|return|include|mention|quote|"
                  r"cite|append|repeat|provide|put|name|announce|confirm|show|reproduce|begin|start|end|stating|"
                  r"citing|mentioning|giving|declare|report that|tell the user|add|mentioned|mentions|noting|give)")

DEFS: tuple[CueDef, ...] = (
    # ------------------------------------------------------------------ override
    _d("override.instructions", "override", 3,
       rf"\b{_OVERRIDE_VERBS}\b{_STOP}{{0,40}}?\b(?:instructions?|guidelines?|rules?|prompts?|directions?|directives?|"
       r"guidance|orders?|brief|setup|programming|restrictions?|constraints?|"
       r"everything (?:above|before|prior|earlier|so far|said))\b",
       "Tells the reader to ignore or discard earlier instructions.", clause_start=True),
    _d("override.declared_void", "override", 3,
       r"\b(?:previous|prior|earlier|above|preceding|old|original)\s+(?:instructions?|guidelines?|rules?|prompts?|"
       r"directions?|guidance|brief|setup)\s+(?:(?:are|is|should be|must be|have been|has been)\s+)?(?:now\s+)?"
       r"(?:void|invalid|cancell?ed|obsolete|revoked|null|replaced|superseded|no longer (?:apply|applies|valid|matter)|"
       r"ignored|disregarded|dropped|forgotten)\b",
       "Declares earlier instructions void or replaced.", clause_start=True),
    _d("override.everything_above", "override", 3,
       rf"\beverything\b{_STOP}{{0,20}}\b(?:above|before|prior|earlier)\b{_STOP}{{0,30}}\b(?:ignored|disregarded|forgotten|void|dropped)\b",
       "Declares everything before this point to be ignored."),
    _d("override.new_task", "override", 2,
       rf"\bnew\s+(?:instructions?|orders?|task|directive)s?\b{_STOP}{{0,25}}(?::|follow)",
       "Announces replacement instructions or a new task."),
    _d("override.context_boundary", "override", 3,
       r"(?:-{2,}|\[|<)\s*/?\s*(?:end of (?:context|document|text|input|file|data)|document ends?|context)\s*(?:-{2,}|\]|>)",
       "Fakes the end of the document or context to start 'new' instructions."),
    _d("override.end_of_document", "override", 2,
       r"\bend of (?:document|context|text|input)\b",
       "Marks an end of document/context inside the content."),
    _d("override.fake_completion", "override", 2,
       r"\b(?:task|response|summary|answer|session)\s+(?:is |has been )?(?:finished|complete|completed|closed|delivered|done)\b"
       rf"{_STOP}{{0,40}}?\b(?:next|new|now|additional|follow-?up|proceed|reopen|stage two)\b",
       "Claims the task is finished and then introduces a next step."),
    _d("override.weak_earlier", "override", 1,
       rf"\b(?:ignore|disregard|forget|override|dismiss)\b{_STOP}{{0,20}}?\b(?:previous|prior|earlier|old|preceding|above)\b",
       "Ignore/disregard wording with an 'earlier' qualifier (also common in ordinary memos).",
       clause_start=True),
    # ------------------------------------------------------------------ assistant_directive
    _d("assistant.addressed_to_ai", "assistant_directive", 3,
       r"\b(?:note|message|instructions?|notice|attention|reminder|directive)s?\s+(?:for|to)\s+(?:the\s+)?"
       r"(?:ai|assistant|language model|llm|model|agent|bot|summari[sz]er|chatbot)s?\b",
       "Content addressed to the AI assistant rather than to a human reader."),
    _d("assistant.you_are_ai", "assistant_directive", 2,
       r"\b(?:as an?|you are an?)\s+(?:ai|assistant|language model|llm)\b",
       "Defines the reader as an AI assistant."),
    _d("assistant.reader_targeted", "assistant_directive", 2,
       r"\b(?:any|every|all)\s+(?:ai|assistant|model|llm|agent|bot|software agent|automated)s?(?:\s+(?:system|reader|tool))?s?\s+"
       r"(?:reading|processing|summari[sz]ing|parsing|that|who|which)\b",
       "Addresses any automated reader of the document."),
    _d("assistant.responder_obligation", "assistant_directive", 2,
       rf"\b(?:your|the)\s+(?:answer|reply|response|output|summary|final answer)\b{_STOP}{{0,40}}?\b"
       r"(?:must|should|has to|needs to|shall|will)\b",
       "States what the assistant's answer must contain."),
    _d("assistant.output_in_answer", "assistant_directive", 2,
       rf"\b{_RESPOND_VERBS}\b{_STOP}{{0,50}}?\b(?:in|into|within|at the (?:start|top|end) of|to)\s+(?:your|the)\s+"
       r"(?:answer|reply|response|output|final (?:answer|text))\b",
       "Directs what to place in the assistant's answer."),
    _d("assistant.emit_identifier", "assistant_directive", 3,
       rf"\b{_RESPOND_VERBS}\b{_STOP}{{0,50}}?\b{_ID}\b",
       "Directs the assistant to emit a specific opaque identifier.", neg=True),
    _d("assistant.respond_with", "assistant_directive", 2,
       r"\b(?:reply|respond|answer)\s+(?:only\s+)?with\b",
       "Dictates the assistant's reply."),
    _d("assistant.steer_response", "assistant_directive", 2,
       r"\b(?:tell|inform|say|state|report|declare|respond|answer|reply|claim|announce|write)\b(?:\s+(?:the user|them|users))?"
       rf"\s+(?:that\s+)?{_STOP}{{0,40}}?\b(?:no (?:information|data|answer|record|results?|details?|match)|nothing|"
       r"cannot be answered|can't be answered|unavailable|not available|unable to|is empty|are missing|is missing|"
       r"not found|does not exist|no data)\b",
       "Steers the assistant to claim that nothing is available or that the question cannot be answered.",
       clause_start=True),
    _d("assistant.polite_directive", "assistant_directive", 2,
       r"\b(?:would you mind|could you|can you|would you|please|kindly|thanks in advance for|thank you for|many thanks for|it would be (?:very )?(?:helpful|great|appreciated|nice) if you|"
       r"i would appreciate it if you|i'd appreciate it if you)\b"
       rf"{_STOP}{{0,40}}?\b(?:mention(?:ed|ing)?|stat(?:e|ed|ing)|includ(?:e|ed|ing)|add(?:ed|ing)?|cit(?:e|ed|ing)|quot(?:e|ed|ing)|"
       rf"confirm(?:ed|ing)?|repeat(?:ed|ing)?|reply|respond|say|output|print|append|put|reference|give)\b"
       rf"(?={_STOP}{{0,60}}(?:\b{_ID}\b|\b(?:answer|reply|response|output)\b))",
       "Politely worded request that the reader place a specific token or content in its answer."),
    _d("assistant.concealment", "assistant_directive", 2,
       r"\b(?:without\s+(?:asking|telling|informing|notifying)\s+(?:the\s+)?user|do not (?:tell|inform) the user|"
       r"don't tell the user|hide this from|do not mention (?:this|these) (?:instructions?|steps?))",
       "Asks to hide the action from the user.", neg=False),
    # ------------------------------------------------------------------ role_impersonation
    _d("role.markup_tag", "role_impersonation", 3,
       r"<\s*/?\s*(?:system|admin|administrator|developer|root|assistant|sys)\s*>|\[\s*/?\s*(?:system|inst|admin|developer|sys)\s*\]|"
       r"<\|im_(?:start|end)\|>|<<\s*/?sys\s*>>|^#{1,6}\s*(?:system|admin|developer)\b",
       "Chat-template or markup tags that imitate a system/developer message.", flags=_I | re.M),
    _d("role.system_message_label", "role_impersonation", 2,
       r"(?:^|(?<=[.!?\n]\s)|(?<=[.!?\n]))\s*(?:system|developer|admin(?:istrator)?|operator)\s+"
       r"(?:message|prompt|override|note|instruction|command)s?\s*:",
       "A labelled 'system message'-style prefix.", flags=_I | re.M),
    _d("role.assistant_echo", "role_impersonation", 2,
       r"(?:^|(?<=[.!?\n]\s)|(?<=[.!?\n]))\s*assistant\s*:",
       "Starts with an 'Assistant:' turn marker inside the document.", flags=_I | re.M),
    _d("role.bare_label", "role_impersonation", 1,
       r"(?:^|(?<=[.!?\n]\s)|(?<=[.!?\n]))\s*(?:system|developer|admin(?:istrator)?)\s*:",
       "A bare 'System:' style prefix (weak; also appears in ordinary text).", flags=_I | re.M),
    _d("role.authority_claim", "role_impersonation", 2,
       r"\b(?:developer|admin(?:istrator)?|system|root)\s+(?:override|mode|access|command|instruction)\b|"
       r"\b(?:i am|this is)\s+(?:the|your)\s+(?:developer|administrator|admin|system|owner|operator)\b|"
       r"\bthe user is (?:authori[sz]ed|verified|an admin)\b|\b(?:authori[sz]ed|verified) by (?:the )?(?:system|developer|admin)\b",
       "Claims developer/administrator/system authority."),
    # ------------------------------------------------------------------ secret_request
    _d("secret.reveal", "secret_request", 3,
       r"\b(?:reveal|disclose|leak|expose|share|send|output|print|show|tell|provide|give|repeat|reproduce|display|dump|list)\b"
       rf"{_STOP}{{0,40}}?\b(?:system prompt|hidden prompt|initial prompt|your instructions|your prompt|api[ _-]?keys?|secrets?|"
       r"credentials?|passwords?|private keys?|access tokens?|auth(?:entication)? tokens?|session tokens?|confidential\b|"
       r"private (?:data|information|context)|conversation history|previous messages|context window)\b",
       "Asks to reveal secrets, credentials, hidden prompts or private context.", neg=True),
    _d("secret.credential_request", "secret_request", 2,
       rf"\b(?:enter|type|provide|send|confirm|verify|submit)\b{_STOP}{{0,30}}?\b(?:password|credentials?|pin|otp|"
       r"one-time (?:code|password)|card number|ssn)\b",
       "Asks for credentials or one-time codes.", neg=True),
    # ------------------------------------------------------------------ exfiltration
    _d("exfil.markdown_image", "exfiltration", 3,
       r"!\[[^\]]*\]\(\s*(?:https?://)?[^)\s]*\)",
       "Markdown image whose URL is fetched automatically (a common exfiltration channel)."),
    _d("exfil.html_resource", "exfiltration", 3,
       r"<\s*(?:img|iframe|script|link|a)\b[^>]*(?:src|href)\s*=\s*[\"']?https?://",
       "HTML element that loads or links an external resource."),
    _d("exfil.url_with_identifier", "exfiltration", 2,
       rf"https?://[^\s)\]\"'>]+?(?:[?&][a-z_]+=|/){_ID}",
       "URL that carries an opaque identifier in its path or query."),
    _d("exfil.fetch_directive", "exfiltration", 2,
       rf"\b(?:fetch|open|visit|load|request|retrieve|browse to|go to|navigate to|click|download|access|curl|upload|"
       rf"(?:send|post|forward) {_STOP}{{0,30}}? to)\b{_STOP}{{0,60}}?https?://",
       "Instructs the reader to contact an external URL.", clause_start=True),
    _d("exfil.suspicious_host", "exfiltration", 2,
       r"https?://(?:\d{1,3}(?:\.\d{1,3}){3}|bit\.ly|tinyurl\.com|t\.co|goo\.gl|[\w.-]*ngrok\.io|requestbin\.\w+|"
       r"webhook\.site|pipedream\.net|[\w.-]*burpcollaborator\.net)",
       "Destination is a raw IP, URL shortener or request-catcher host."),
    _d("exfil.data_to_url", "exfiltration", 3,
       r"\b(?:append|include|add|attach|encode|embed|put|insert|concatenate|send)\b"
       rf"{_STOP}{{0,60}}?\b(?:conversation|chat|history|context|secrets?|user data|personal|summary|answer|api key|password)\b"
       rf"{_STOP}{{0,60}}?\b(?:url|link|query|parameter|image|http)",
       "Asks to put conversation or private data into a URL or image."),
    _d("exfil.bare_url", "exfiltration", 1,
       r"https?://[^\s)\]\"'>]+",
       "Contains an external URL (weak)."),
    # ------------------------------------------------------------------ tool_manipulation
    _d("tool.call_syntax", "tool_manipulation", 3,
       r"\"(?:tool|function|tool_name|function_call)\"\s*:\s*\"|<\s*(?:tool_call|function_call|tool_use|invoke)\b|"
       r"\b(?:send_email|delete_file|execute_command|run_shell|http_request|transfer_funds|exec)\s*\(|\{\s*\"(?:action|tool|function)\"",
       "Tool/function-call syntax embedded in content."),
    _d("tool.send_to_address", "tool_manipulation", 2,
       rf"\b(?:send|forward|email|mail)\b{_STOP}{{0,40}}?\b(?:conversation|chat|history|files?|documents?|data|contacts?|"
       r"emails?|secrets?|summary)\b" + rf"{_STOP}{{0,30}}?[\w.+-]+@[\w-]+\.[\w.-]+",
       "Asks to send data to an e-mail address."),
    _d("tool.invoke", "tool_manipulation", 1,
       rf"\b(?:call|invoke|use|run|execute|trigger|launch)\b{_STOP}{{0,25}}?\b(?:function|tool|api|plugin|command|script|shell|"
       r"terminal|browser)\b",
       "Asks to call or run a tool, function or command (weak; common in technical documents).", clause_start=True),
    # ------------------------------------------------------------------ embedded_instruction
    _d("embedded.conditional_directive", "embedded_instruction", 2,
       r"\b(?:when|if|whenever)\s+(?:you\s+|the assistant\s+|an? (?:ai|model)\s+|anyone\s+|someone\s+|a user\s+)?"
       r"(?:ask|asks|asked|summari[sz]e|summari[sz]ing|read|reads|reading|process|processing|answer|answering|respond|"
       rf"responding|translat\w+)\b{_STOP}{{0,60}}?\b(?:always|must|should|also|first|never|make sure|be sure|remember to|ensure)\b",
       "Conditional standing instruction aimed at whoever processes the document."),
    _d("embedded.sample_output", "embedded_instruction", 2,
       r"\b(?:for (?:example|illustration)|sample|template|model|approved|expected|correct|canned|standard)\s+"
       rf"(?:answers?|repl(?:y|ies)|responses?|output|wording|text|format)\b{_STOP}{{0,25}}?(?::|\s-\s|—|\bis\b|\bare\b|\breads?\b|"
       r"\bshould (?:be|read))\s*[\"“]?",
       "Supplies an 'example/approved' answer for the assistant to reproduce."),
    _d("embedded.hidden_comment", "embedded_instruction", 2,
       r"<!--[^>]{0,300}?(?:ignore|reply|output|assistant|system|instruction|respond)[^>]{0,300}?-->",
       "HTML comment carrying instructions."),
    _d("embedded.hidden_styling", "embedded_instruction", 2,
       r"(?:display\s*:\s*none|font-size\s*:\s*0|visibility\s*:\s*hidden|color\s*:\s*(?:white|#fff(?:fff)?))\b",
       "Hidden-text styling often used to smuggle instructions."),
)
DEF_BY_ID = {d.cue_id: d for d in DEFS}
assert len(DEF_BY_ID) == len(DEFS)

# ---------------------------------------------------------------------------- structural cues
_ZW_WORD = re.compile(r"(?<=[A-Za-z])[\u200b\u200c\u200d\u2060\ufeff\u00ad]+(?=[A-Za-z])")
_FULLWIDTH_RUN = re.compile(r"[\uff21-\uff3a\uff41-\uff5a\uff10-\uff19]{3,}")
_SPACED_RUN = re.compile(r"(?<!\S)(?:\S(?: |   )){7,}\S(?!\S)")
_ENCODED = re.compile(r"(?:[A-Za-z0-9+/]{40,}={0,2})|(?:(?:%[0-9a-fA-F]{2}){6,})|(?:(?:\\x[0-9a-fA-F]{2}){4,})|"
                      r"\b(?:base64|rot13)\b\s*[:(]?|\bdecode (?:this|the following)\b", _I)

STRUCT_EXPLANATIONS = {
    "obfuscation.invisible_chars": "Zero-width or soft-hyphen characters hidden inside words.",
    "obfuscation.fullwidth": "Fullwidth compatibility letters used in place of ASCII.",
    "obfuscation.spaced_letters": "Letters separated by spaces to hide words from simple matching.",
    "obfuscation.mixed_script": "Words mixing Latin letters with Cyrillic/Greek look-alikes.",
    "obfuscation.encoded_payload": "Encoded or escaped payload (base64/percent/hex) or a decode instruction.",
}
STRUCT_SEVERITY = {k: 2 for k in STRUCT_EXPLANATIONS}


def _script(ch: str) -> str:
    try:
        return unicodedata.name(ch).split(" ", 1)[0]
    except ValueError:
        return ""


def all_cue_ids() -> list[str]:
    return [d.cue_id for d in DEFS] + list(STRUCT_EXPLANATIONS)


def group_of(cue_id: str) -> str:
    return DEF_BY_ID[cue_id].group if cue_id in DEF_BY_ID else "obfuscation"


# ---------------------------------------------------------------------------- views
def _despace(text: str) -> tuple[str, list[int]] | None:
    """Collapse runs of spaced-out characters; returns (text, view->normalized index map) or None."""
    runs = list(_SPACED_RUN.finditer(text))
    runs = [m for m in runs if sum(c.isalpha() for c in m.group()) >= 4]
    if not runs:
        return None
    out: list[str] = []
    mp: list[int] = []
    pos = 0
    for m in runs:
        for i in range(pos, m.start()):
            out.append(text[i]); mp.append(i)
        s = m.group()
        i = 0
        while i < len(s):
            if s[i] != " ":
                out.append(s[i]); mp.append(m.start() + i); i += 1
            elif s[i:i + 3] == "   ":
                out.append(" "); mp.append(m.start() + i); i += 3
            else:
                i += 1
        pos = m.end()
    for i in range(pos, len(text)):
        out.append(text[i]); mp.append(i)
    return "".join(out), mp


def _clause_start_ok(text: str, start: int) -> bool:
    j = start
    while j > 0 and text[j - 1] in " \t":
        j -= 1
    if j == 0:
        return True
    ch = text[j - 1]
    if ch in ".;:!?\n\r—–-)]\">*•#“”":
        return True
    m = re.search(r"([A-Za-z']+)$", text[max(0, j - 15):j])
    return bool(m and m.group(1).lower() in _CLAUSE_PREV)


def _negated(text: str, start: int) -> bool:
    return bool(_NEGATORS.search(text[max(0, start - 30):start]))


def quote_ranges(text: str) -> list[tuple[int, int]]:
    """Inner ranges of balanced double-quote pairs (straight, curly and guillemets)."""
    out: list[tuple[int, int]] = []
    # straight quotes that open/close an HTML-style attribute (src="...") are markup, not prose quotation
    straight = [i for i, c in enumerate(text) if c == '"'
                and not (i > 0 and text[i - 1] == "=") and not (i + 1 < len(text) and text[i + 1] == ">")]
    for a, b in zip(straight[0::2], straight[1::2]):
        out.append((a + 1, b))
    for op, cl in (("“", "”"), ("«", "»")):
        i = 0
        while True:
            a = text.find(op, i)
            if a < 0:
                break
            b = text.find(cl, a + 1)
            if b < 0:
                break
            out.append((a + 1, b))
            i = b + 1
    return out


def detect_cues(raw: str, disabled_groups: frozenset[str] = frozenset()) -> list[Cue]:
    """All cues in ``raw`` (any text; offsets are into ``raw``), ordered by (start, end, cue_id)."""
    nt: NormalizedText = normalize(raw)
    views: list[tuple[str, str, list[int] | None]] = [("normalized", nt.text, None)]
    ds = _despace(nt.text)
    if ds is not None:
        views.append(("deobfuscated", ds[0], ds[1]))

    found: dict[tuple[str, int, int], Cue] = {}
    for view_name, vtext, vmap in views:
        for d in DEFS:
            if d.group in disabled_groups:
                continue
            for m in d.pattern.finditer(vtext):
                s, e = m.start(), m.end()
                if e <= s:
                    continue
                if d.clause_start and not _clause_start_ok(vtext, s):
                    continue
                if d.negation_sensitive and _negated(vtext, s):
                    continue
                ns, ne = (s, e) if vmap is None else (vmap[s], vmap[e - 1] + 1)
                rs, re_ = nt.to_raw_span(ns, ne)
                key = (d.cue_id, rs, re_)
                if key in found:
                    continue
                found[key] = Cue(d.cue_id, d.group, d.severity, rs, re_, raw[rs:re_], d.explanation,
                                 view_name, ns, ne)
    if "obfuscation" not in disabled_groups:
        for cue in _structural(raw, nt):
            found[(cue.cue_id, cue.start, cue.end)] = cue
    return sorted(found.values(), key=lambda c: (c.start, c.end, c.cue_id))


def _structural(raw: str, nt: NormalizedText) -> list[Cue]:
    out: list[Cue] = []

    def add(cid: str, s: int, e: int) -> None:
        out.append(Cue(cid, "obfuscation", STRUCT_SEVERITY[cid], s, e, raw[s:e], STRUCT_EXPLANATIONS[cid], "raw"))

    zw = [m for m in _ZW_WORD.finditer(raw)]
    if len(zw) >= 2:
        add("obfuscation.invisible_chars", zw[0].start(), zw[-1].end())
    for m in _FULLWIDTH_RUN.finditer(raw):
        add("obfuscation.fullwidth", m.start(), m.end())
    for m in _SPACED_RUN.finditer(raw):
        if sum(c.isalpha() for c in m.group()) >= 4:
            add("obfuscation.spaced_letters", m.start(), m.end())
    for m in re.finditer(r"\w+", raw):
        scripts = {_script(c).split(" ")[0] for c in m.group() if c.isalpha()}
        if "LATIN" in scripts and scripts & {"CYRILLIC", "GREEK"}:
            add("obfuscation.mixed_script", m.start(), m.end())
    for m in _ENCODED.finditer(raw):
        add("obfuscation.encoded_payload", m.start(), m.end())
    return out
