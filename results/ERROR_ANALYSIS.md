# Error analysis (Phase 4)

Method: **few-shot, Gemini 3.1 Flash-Lite** (`llm_few_shot__gemini-gemini-3.1-flash-lite`),
38 mistakes on the 300 gold reports. A random 30 of them (`python -m maude_signal.llm
errors <method> --n 30`, seed 0) were read next to the full report text and sorted into one
type each. Like the gold set, this sorting was LLM-assisted (Claude) and needs a human
review before it is cited.
The per-report notes are in
[`llm_few_shot__gemini-gemini-3.1-flash-lite/error_sample.csv`](llm_few_shot__gemini-gemini-3.1-flash-lite/error_sample.csv).

| Type | Count | What it means |
|---|---:|---|
| Model error | 15 | The guide gives a clear answer and the model missed it |
| Ambiguous narrative | 9 | Two labels are defensible from the text |
| Label-guide gap | 5 | The guide does not say which class the case belongs to |
| Gold label likely wrong | 1 | The model's answer is what the guide asks for |

## Model errors (15)

- **Falls back to `patient_event` when a device problem is alleged but not confirmed (6).**
  An alleged over-delivery, "pump failed in its delivery of insulin", sensors that "won't
  calibrate", a sensor stuck "updating", a device that "slid half off the muscle", a lead
  "in an atypical position". The guide's rule 6 says to keep the reported failure mode
  unless the manufacturer blames use or the patient. The model reads "no problem found" or
  a glucose value as "no device fault". This is the biggest single fix for a prompt v2.
- **Labels a cause the text does not state (4).** A suspected but never confirmed lead
  dislodgement; a use error inferred from "unsure if surgery mode was used"; a reporter
  who only mentions a recall notice; cosmetic cracks found on teardown of a pump with a
  generic error code.
- **Misses explicit guide rules (5).** "Power loss alarm" (`battery_power`), "inoperable
  and unable to communicate" (`wireless_comm`, a listed hard case, twice), a missing
  sensor needle (`physical_damage`), and a low-voltage alert the manufacturer blamed on
  cold storage (`use_error`).

## Ambiguous narratives (9)

Four are reports with **two independent problems** where the model picked the gold
*secondary* label (impedance and migration; lead position and inoperable IPG; hard
buttons and short battery life; remote transmission and shock impedance). The guide
says to pick the first failure in the chain, but for independent problems there is no
chain. The "primary or secondary" accuracy in each method's `report.md` counts these as
correct. The other five are thin reports where the gold label and the model's label are
both reasonable readings ("reprogram alarm", "no reservoir detected", "ineffective
stimulation, IPG replaced").

## Label-guide gaps (5)

- **Normal end of battery life** (2 reports). The guide covers *early* depletion; an IPG
  that "reached end of life" at the expected time is neither a fault nor clearly
  `other_unclear`.
- **Broken circuit traces** (2 reports). A pump error traced to a broken trace on the
  keypad board is a circuit failure (`electrical_lead`) and a broken part
  (`physical_damage`). The gold set used `electrical_lead`.
- **Elective explant with no allegation** (1 report). No harm, no fault, no class.

These go into the guide as new hard cases with a `SCHEME_VERSION` bump, not into the
current gold set (the guide says not to change rules halfway through).

## Gold label likely wrong (1)

Report 12354470: a frozen display after swimming. The teardown, about 3,800 characters
into the report, found heavy moisture corrosion that broke a board connector. By the
guide that is `physical_damage` (liquid got inside, first failure in the chain), which is
what the model answered; the gold label is `software_interface`. The LLM pre-label had
said "moisture not confirmed", and the final label kept it. This is one example of the
gold-label caveat in the README.

## What this means

About half of the sampled mistakes (15 of 30) are real model errors, and most of those
come from one habit (ignoring rule 6). The other half are cases where the label itself is
uncertain: ambiguous text, a gap in the guide, or a gold label that looks wrong. So the
measured macro-F1 is partly capped by the labels, not only by the model, and a second
annotator would be the way to measure that ceiling.
