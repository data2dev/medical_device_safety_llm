"""Baseline 1: keyword and regex rules with negation.

    python -m maude_signal.baselines.rules

No training. The rules were written from the labeling guide and from reading reports in
the **train** split (the gold set was not used to write or tune them). How a report is
labeled:

1. Drop manufacturer boilerplate sentences that carry no finding ("it is unknown whether
   or not the device may have caused or contributed to the event...").
2. Walk the classes in a fixed priority order that follows the guide's "first failure in
   the chain" rule: a broken part beats the therapy problem it caused, a migrated or
   fractured lead beats the impedance it caused, a battery cause beats "safety mode".
   `use_error` comes first but fires only on an explicit attribution ("consistent with
   user error", "did not recharge as recommended"), as the guide asks.
3. The first class with a cue that is **not negated** wins. A cue is negated when a
   negation word ("no", "not", "without", "denied", "ruled out"...) comes shortly before
   it in the same clause, or "was not observed / found / confirmed" comes right after it.
   "Did not pass", "would not charge" and the like are failures, not negations.
4. Nothing matched: `other_unclear`.

`explain(text)` returns the class and the phrase that decided it.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

import pandas as pd

F = re.IGNORECASE


@dataclass(frozen=True)
class Rule:
    label: str
    pattern: re.Pattern


def _r(label: str, *alternatives: str) -> Rule:
    return Rule(label, re.compile(r"\b(?:" + "|".join(alternatives) + r")", F))


# Priority order matters: see the module docstring.
RULES: tuple[Rule, ...] = (
    _r(
        "use_error",
        r"(?:user|use|operator|patient)\s+error",
        r"consistent\s+with\s+(?:a\s+)?(?:user|use|patient)\s+error",
        r"recharg\w*\s+(?:\w+\s+){0,3}as\s+(?:recommended|instructed|directed|prescribed)",
        r"not\s+(?:recharging|charging)\s+(?:as|regularly|routinely)",
        r"(?:wrong|incorrect|improper)\s+(?:\w+\s+){0,1}(?:setting|programming|technique|use|"
        r"procedure|insertion|handling)s?",
        r"off[- ]label",
        r"(?:not|did\s+not)\s+follow\w*\s+(?:the\s+)?(?:instructions|ifu|labeling)",
        r"(?:surgical|implant|procedural)\s+(?:technique|error|issue)",
        r"attributed\s+to\s+(?:the\s+)?(?:patient|user|procedure|surg\w+)",
    ),
    _r(
        "physical_damage",
        r"crack(?:ed|s|ing)?\b",
        r"fractur\w*",
        r"broke\b",
        r"broken",
        r"breakage",
        r"break(?:s)?\b(?!\s*(?:through|point))",
        r"bent\b",
        r"kink(?:ed|s)?\b",
        r"torn\b",
        r"tear(?:s)?\b",
        r"(?:missing|loose|damaged|deformed|separated|detached)\s+"
        r"(?:\w+\s+){0,2}(?:retainer|ring|reservoir|cap|clip|o-ring|tubing|connector|"
        r"housing|case|header|set ?screw|screw|cannula|needle|part|piece|component|lead)",
        r"retainer\s+(?:ring\s+)?(?:was\s+|is\s+)?(?:missing|broken|damaged|loose|cracked)",
        r"(?:physical|visible|mechanical)\s+damage",
        r"damage[sd]?\b(?!\s+(?:to\s+)?(?:the\s+)?(?:skin|tissue|nerve))",
        r"leak(?:s|ed|ing|age)?\b",
        r"(?:water|liquid|moisture|fluid)\s+(?:\w+\s+){0,3}(?:ingress|inside|damage|exposure)",
        r"corro(?:sion|ded)",
        r"insulation\s+(?:breach|damage|abrasion)",
        r"abrasion",
    ),
    _r(
        "migration_position",
        r"migrat\w*",
        r"dislodg\w*",
        r"displaced\b",
        r"lead\s+displacement",
        r"(?:expelled|extru\w+|malposition\w*|repositioned|repositioning)",
        r"(?:lead|electrode|paddle|device|ipg)s?\s+(?:had\s+|has\s+|was\s+|were\s+)?moved",
        r"(?:difficult\w*|hard|unable)\s+(?:\w+\s+){0,2}(?:to\s+)?(?:insert|remov|plac|position|"
        r"advanc|withdraw)\w*",
        r"(?:needle|introducer)\s+(?:\w+\s+){0,3}stuck",
        r"(?:could|would)\s+not\s+be\s+(?:inserted|removed|placed|advanced|withdrawn)",
    ),
    _r(
        "battery_power",
        r"battery\s+(?:\w+\s+){0,2}(?:deplet\w*|drain\w*|died|dead|depleted|issue|problem|"
        r"failure|failed|life|impedance|swell\w*|voltage)",
        r"(?:premature|early|rapid|unexpected)\s+(?:\w+\s+){0,2}(?:depletion|battery)",
        r"replace\s+battery",
        r"low\s+battery",
        r"elective\s+replacement",
        r"\bERI\b",
        r"end\s+of\s+(?:service|life|battery)",
        r"\bEOS\b",
        r"\bRRT\b",
        r"(?:will|would|could|did|does)\s+not\s+(?:power|turn)\s+on",
        r"(?:no|lost|loss\s+of)\s+power\b",
        r"power\s+(?:loss|failure|issue|problem)",
        r"(?:will|would|could|did|does|unable\s+to|not)\s+(?:not\s+)?(?:re)?charg\w*",
        r"(?:charging|recharging|charger)\s+(?:\w+\s+){0,2}(?:issue|problem|fail\w*|difficult\w*)",
        r"(?:hold|holding|holds)\s+(?:a\s+)?charge",
    ),
    _r(
        "electrical_lead",
        r"(?:high|low|abnormal|elevated|out[- ]of[- ]range|increased|decreased)\s+"
        r"(?:\w+\s+){0,3}impedance\w*",
        r"impedance\w*\s+(?:\w+\s+){0,3}(?:high|low|abnormal|elevated|out[- ]of[- ]range|"
        r"increase\w*|decrease\w*|>|greater)",
        r"open\s+circuit",
        r"short(?:ed)?\s+circuit\w*",
        r"(?:electrical|circuit|hardware)\s+(?:\w+\s+){0,2}(?:failure|fault|short|anomaly|error)",
        r"overheat\w*",
        r"(?:heating|heated|hot)\s+(?:sensation|device|ipg|up)",
    ),
    _r(
        "therapy_delivery",
        r"occlu\w*",
        r"no\s+delivery",
        r"(?:insulin\s+)?flow\s+block\w*",
        r"over[- ]?deliver\w*",
        r"under[- ]?deliver\w*",
        r"(?:loss|lost|failure|fail\w*)\s+(?:of\s+|to\s+)?capture",
        r"non[- ]?capture|noncapture",
        r"(?:high|elevated|rising)\s+(?:\w+\s+){0,2}capture\s+threshold",
        r"capture\s+threshold\w*\s+(?:\w+\s+){0,3}(?:high|elevated|increase\w*)",
        r"inappropriate\s+(?:shock|pacing|therapy|stimulation)",
        r"over[- ]?stimulat\w*",
        r"(?:unwanted|uncomfortable|painful|unintended|excessive|inconsistent|intermittent)\s+"
        r"stimulation",
        r"extracardiac|diaphragm\w*\s+stimulation|phrenic",
        r"(?:pocket|ipg[- ]site|positional)\s+stimulation",
        r"(?:no|loss\s+of|lack\s+of|lost|without)\s+(?:\w+\s+){0,1}stimulation",
        r"(?:jolt\w*|shock(?:ing|ed)?\s+sensation|zap\w*)",
        r"(?:not|unable\s+to)\s+(?:\w+\s+){0,1}feel\s+(?:\w+\s+){0,2}stimulation",
        r"(?:pacing|output|stimulation)\s+(?:\w+\s+){0,2}(?:inhibit\w*|failure|loss)",
        r"(?:air|bubbles?)\s+in\s+(?:the\s+)?(?:tubing|reservoir|line)",
        r"(?:inadequate|insufficient|reduced|weak|intermittent)\s+stimulation",
        r"(?:right|correct|wrong|incorrect)\s+(?:amount|dose)\s+of\s+insulin",
        r"inappropriate\s+(?:\w+\s+){0,3}(?:response|rate|pacing|therapy|shock)",
    ),
    _r(
        "sensing_readings",
        r"inaccura\w*",
        r"(?:incorrect|erroneous|false|wrong|inconsistent|abnormal)\s+(?:\w+\s+){0,2}"
        r"(?:reading|value|result|measurement)s?",
        r"(?:sensor|glucose|\bsg\b|meter)\s+(?:\w+\s+){0,3}(?:discrepan\w*|differen\w*|mismatch)",
        r"calibrat\w*\s+(?:error|alert|issue|problem|fail\w*)",
        r"cal\s+error",
        r"over[- ]?sens\w*",
        r"under[- ]?sens\w*",
        r"(?:noise|artifact|myopotential)",
        r"sensor\s+(?:\w+\s+){0,2}(?:error|failure|fail\w*|not\s+working|expired\s+early)",
        r"change\s+sensor",
        r"(?:lost|no)\s+sensor\s+(?:signal|reading|data|glucose)",
    ),
    _r(
        "wireless_comm",
        r"interrogat\w*",
        r"telemetry",
        r"communicat\w*",
        r"bluetooth",
        r"pair(?:ing|ed)?\b",
        r"(?:connect|connection|connectivity|disconnect\w*)\b(?!\s*(?:pin|block|port))",
        r"sync\w*",
        r"transmi\w*",
        r"wireless",
        r"lost\s+(?:radio|rf)\s+(?:signal|communication|link)",
    ),
    _r(
        "alarm",
        r"(?:no|without|did\s+not|didn't|never|failed\s+to)\s+(?:\w+\s+){0,3}(?:alarm|alert)",
        r"(?:false|nuisance|unexpected|unnecessary|erroneous|continuous)\s+(?:\w+\s+){0,1}"
        r"(?:alarm|alert)s?",
        r"(?:alarm|alert)s?\s+(?:\w+\s+){0,2}(?:could\s+not|cannot|would\s+not|unable\s+to)\s+"
        r"(?:be\s+)?(?:clear|silenc|stop)\w*",
        r"audio\s+(?:test|anomaly|beep|failure|issue|alert\s+anomaly)",
        r"beep\s+test",
        r"vibrat\w*\s+(?:test|anomaly|failure|issue)",
        r"(?:inaudible|no\s+sound|could\s+not\s+hear|unable\s+to\s+hear)",
    ),
    _r(
        "software_interface",
        r"software",
        r"firmware",
        r"(?:unexpected|spontaneous)\s+(?:\w+\s+){0,1}(?:reset|restart|reboot)",
        r"(?:reset|reboot|restart)\w*",
        r"(?:safety|safe|back-?up|mri|surgery|electrocautery)\s+mode",
        r"stuck\s+in",
        r"froze|frozen|freez\w*",
        r"(?:blank|black|white|flashing|dim|faded|frozen)\s+(?:\w+\s+){0,1}(?:screen|display|lcd)",
        r"(?:screen|display|lcd)\s+(?:\w+\s+){0,2}(?:issue|problem|anomaly|blank|not\s+working|"
        r"fail\w*|flicker\w*|lines)",
        r"(?:button|keypad|key\s*pad|keys)\s+(?:\w+\s+){0,3}(?:stuck|stick\w*|not\s+work\w*|"
        r"not\s+respond\w*|unresponsive|hard|anomaly|issue|problem)",
        r"(?:unable|difficult\w*|could\s+not)\s+(?:\w+\s+){0,1}(?:to\s+)?(?:program|reprogram)\w*",
        r"programming\s+(?:issue|problem|error|difficult\w*)",
        r"stuck\s+button|button\s+error",
        r"(?:screen|display)\s+(?:went|turned|was)\s+(?:blue|black|white|blank)",
    ),
    _r(
        "patient_event",
        r"pain\w*",
        r"infect\w*",
        r"hyperglyc\w*",
        r"hypoglyc\w*",
        r"(?:high|low|elevated|decreased)\s+(?:blood\s+)?(?:glucose|bg|sugar)",
        r"\bdka\b",
        r"ketoacidosis",
        r"erosion",
        r"seroma|hematoma|swelling|rash|wound|dehiscence|allerg\w*|irritation|discomfort|"
        r"hospitali[sz]\w*",
        r"(?:skin|site)\s+(?:reaction|irritation)",
        r"ineffective",
        r"(?:no|lack\s+of|loss\s+of|inadequate|insufficient|decreased|without)\s+(?:\w+\s+){0,1}"
        r"(?:pain\s+)?(?:relief|coverage|efficacy|therapeutic\s+effect)",
        r"death|died|passed\s+away",
    ),
)

# Sentences that MAUDE manufacturers repeat in most reports and that say nothing about the
# failure. Removed before the rules run.
BOILERPLATE = re.compile(
    r"[^.]*(?:unknown\s+whether\s+or\s+not|no\s+conclusion\s+can\s+be\s+drawn|"
    r"consider\s+this\s+report\s+complete|will\s+(?:not\s+)?be\s+returned\s+for\s+analysis|"
    r"further\s+information\s+will\s+follow|this\s+report\s+is\s+part\s+of|"
    r"if\s+information\s+is\s+provided\s+in\s+the\s+future|"
    r"information\s+received\s+by\s+fda|blood\s+glucose\s+(?:level\s+)?(?:was|is)\s+unknown|"
    r"blood\s+glucose\s+(?:level\s+)?during\s+the\s+incident\s+was\s+unknown|"
    r"(?:no|without)\s+(?:reported\s+)?(?:patient\s+)?(?:injury|harm|adverse\s+(?:event|health))"
    r")[^.]*\.?",
    F,
)

NEG_BEFORE = re.compile(
    r"\b(?:no|neither|nor|without|denie[sd]|negative\s+for|free\s+of|absence\s+of|ruled\s+out|never|"
    r"not(?!\s+(?:pass|work|function|respond|hold|turn|power|deliver|charge|recharge|be|"
    r"able|clear|lock|receive|hear|feel|exit|interrogate|communicate|connect|pair|program)))\b",
    F,
)
NEG_AFTER = re.compile(
    r"^[^.;]{0,30}?\b(?:(?:was|were|is|are|has\s+been|have\s+been)\s+(?:not|never)\s+"
    r"(?:observed|found|noted|confirmed|reported|identified|seen|present|detected|evident)|"
    r"(?:was|were)\s+ruled\s+out)",
    F,
)
CLAUSE_END = re.compile(r"[.;:!?]|\bbut\b|\bhowever\b", F)
LOOKBACK = 45  # characters


def strip_boilerplate(text: str) -> str:
    return BOILERPLATE.sub(" ", text or "")


def is_negated(text: str, start: int, end: int | None = None) -> bool:
    """Is the cue at text[start:end] negated within its clause?"""
    window = text[max(0, start - LOOKBACK) : start]
    ends = list(CLAUSE_END.finditer(window))
    if ends:
        window = window[ends[-1].end() :]
    if NEG_BEFORE.search(window):
        return True
    return end is not None and bool(NEG_AFTER.search(text[end : end + 60]))


def explain(text: str) -> tuple[str, str]:
    """(label, deciding phrase); ('other_unclear', '') when no rule fires."""
    t = strip_boilerplate(text)
    for rule in RULES:
        for m in rule.pattern.finditer(t):
            if not is_negated(t, m.start(), m.end()):
                return rule.label, m.group(0)
    return "other_unclear", ""


def classify(text: str) -> str:
    return explain(text)[0]


class KeywordRules:
    name = "keyword_rules"

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = [explain(t) for t in df["text"]]
        return pd.DataFrame({"label": [o[0] for o in out], "evidence": [o[1] for o in out]})


def main() -> int:
    from ..eval import RunInfo, run

    m = run(
        KeywordRules(),
        info=RunInfo(
            description=(
                "Hand-written regex cues per class with negation handling, applied in a fixed "
                "priority order (first failure in the chain); no training data."
            ),
            trained_on="none (rules written from the labeling guide and train-split reports)",
            hardware="CPU",
        ),
    )
    print(f"keyword_rules: macro-F1 {m['macro_f1']:.3f}, accuracy {m['accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
