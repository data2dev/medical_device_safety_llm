# Labeling guide (scheme v1)

Label each report with the **failure mode** its narrative describes. The classes are a
simplified version of the IMDRF device-problem codes (Annex A), cut down to what appears
in reports for our three device groups: MiniMed 600-series insulin pumps (with their
CGM sensors), Boston Scientific pacemakers and their leads, and Abbott spinal cord
stimulators (IPG, leads, extensions, chargers, remotes).

The class ids are defined in `src/maude_signal/labeling/scheme.py`, which is the source
of truth. Examples below come from the **training** split, never from the gold set.

## How to label

1. Read the event description, then the manufacturer narrative. The manufacturer text
   often adds the investigation result, so it can change the answer.
2. Pick **one primary label: the first device failure in the chain**, not its
   consequence. A cracked pump that let water in and then stopped delivering insulin is
   `physical_damage`. A lead fracture found because impedance was high is
   `physical_damage`. High impedance with no cause found is `electrical_lead`.
3. Label what the narrative says, not what you know about the device or its recall.
   Do not guess a cause the text does not give.
4. When a device alarm **correctly** reports a fault, label the fault (a low-battery
   alarm on a depleted pump is `battery_power`). Use `alarm` only when the alarm itself
   misbehaves.
5. Patient harm alone (high blood glucose, pain, infection, loss of pain relief) is
   `patient_event`, unless the text names a device problem behind it.
6. Add a **secondary** label only for a second, independent problem (a cracked case
   and, separately, a failed Bluetooth pairing). Leave it blank otherwise.
7. Tick **unsure** when two classes fit about equally well or the text is garbled, and
   say why in the note. Unsure items are the first ones to review.
8. A report's investigation may find "no problem found" for the returned device. Keep
   the reported failure mode unless the manufacturer explicitly attributes the event to
   use or to the patient, then use `use_error` or `patient_event`.

## Classes

| Class | Use it when | Not when |
|---|---|---|
| `battery_power` | Early battery depletion, end of service or replacement indicator sooner than expected, will not power on, power loss, will not charge or holds charge poorly, high battery impedance | The device shut off because of a software crash (`software_interface`) |
| `physical_damage` | Broken, cracked, fractured, bent, torn, kinked, missing, loose or detached part (retainer ring, reservoir, cannula, lead body, header); liquid got inside; leaks | A lead moved but is intact (`migration_position`) |
| `therapy_delivery` | The device delivered the wrong therapy: no or too little insulin, over-delivery, occlusion or flow block, loss of capture, inappropriate shocks, unwanted muscle or extracardiac stimulation | The patient only says therapy "does not work" with no device output problem (`patient_event`) |
| `sensing_readings` | Wrong or missing glucose or sensor readings, calibration errors, over-sensing, under-sensing, noise or artifact on the signal | A screen that shows nothing at all (`software_interface`) |
| `electrical_lead` | Abnormal lead, electrode or extension impedance with no break found, short circuit, circuit or hardware failure, unintended shock or heating | Battery impedance (`battery_power`); a fracture is confirmed (`physical_damage`) |
| `wireless_comm` | Cannot pair, connect, interrogate or communicate; lost or wrong data transfer between pump, meter, sensor, phone, programmer, remote or IPG | A cable or physical connector is broken (`physical_damage`) |
| `software_interface` | Software error or crash, unexpected reset, stuck in a mode (cannot exit MRI mode, safety or back-up mode with no cause given), blank or frozen screen, wrong message, buttons that stick or do not respond, hard to program | A mode entered because of a stated battery problem (`battery_power`) |
| `alarm` | No alarm when there should be one, false alarm, alarm cannot be cleared, alarm too quiet, failed audio or vibration test | An alarm that correctly reports a real fault (label the fault) |
| `migration_position` | Lead, electrode or device migrated, dislodged, expelled or malpositioned; difficult placement, insertion or removal (lead into header, sensor needle stuck) | The part broke during insertion or removal (`physical_damage`) |
| `use_error` | The text attributes the event to use: not recharging as instructed, wrong settings, missed steps, procedure or implant technique, off-label use, expired product | A device fault is also described (label the fault) |
| `patient_event` | Harm or symptoms with no device problem described or one ruled out: high or low glucose, DKA, pain at the implant site, infection, skin reaction, loss of therapeutic effect | Any device problem is named as the cause |
| `other_unclear` | No cause given ("explanted for unknown reason", "IPG inoperable", "critical pump error" with nothing more), or a real device problem that fits no class above (contamination, labeling) | One of the classes above fits, even loosely |

## One example per class (training split)

Excerpts are shortened; report keys let you look up the full text.

| Class | Report | Excerpt | Why |
|---|---|---|---|
| `battery_power` | 12659714 | "This pacemaker was explanted due to premature battery depletion." | Battery failed early. |
| `physical_damage` | 9761866 | "The retainer ring was missing. The reservoir was not able to lock into place." | A missing part is the first failure. |
| `therapy_delivery` | 10762508 | "The insulin pump had insulin flow block alarm during fill tubing." | Delivery blocked; the alarm was correct. |
| `sensing_readings` | 7308272 | "The sensor glucose value could not be measured." | No sensor readings. |
| `electrical_lead` | 13137606 | "This right ventricular lead exhibited high out-of-range pacing impedances." | Impedance, no fracture found. |
| `wireless_comm` | 14152748 | "This implantable pacemaker was unable to be interrogated." | Programmer could not communicate. |
| `software_interface` | 9509366 | "The buttons were sticking and harder to press." | Controls do not respond well. |
| `alarm` | 9196220 | "The insulin pump did not pass the audio beep test." | The alarm sound itself failed. |
| `migration_position` | 19737703 | "The patient's leads had migrated. The leads were explanted and replaced." | Lead moved. |
| `use_error` | 16506472 | "The IPG became inoperable due to not recharging as recommended." | Caused by how it was used. |
| `patient_event` | 17294184 | "The patient experienced pain at the IPG site ... replaced with a smaller device." | Harm, no device fault. |
| `other_unclear` | 17721272 | "The patient's IPG had been explanted on an unknown date for an unknown reason." | No cause given. |

## Hard cases and how to decide

- **"Safety mode" or "back-up mode" (pacemakers).** If the text links it to the battery
  (high impedance, voltage too low), `battery_power`. With no cause given,
  `software_interface`.
- **High impedance (leads).** Fracture confirmed: `physical_damage`. Migration
  confirmed: `migration_position`. Neither: `electrical_lead`.
- **High blood glucose plus a device detail.** "Troubleshooting for bent cannula":
  `physical_damage`. "Occlusion alarm": `therapy_delivery`. Glucose only:
  `patient_event`.
- **"IPG inoperable."** Will not charge: `battery_power`. Will not communicate:
  `wireless_comm`. Nothing more: `other_unclear`.
- **Ineffective therapy (stimulators).** Stimulation not felt or output failure stated:
  `therapy_delivery`. Patient simply reports no pain relief: `patient_event`.
- **Generic error codes** ("pump error", "critical error", "self-test failed") with no
  detail: `other_unclear`. With detail, label the detail.

## Process

- **The gold set is LLM-assisted, human-reviewed.** An LLM (Claude Opus 5.5) read all 300
  reports with this guide and wrote a suggested primary label, an optional secondary, a
  confidence (`sure` / `unsure`) and a one-line reason to
  `labels/prelabels/claude_v1.csv`. The app shows the suggestion beside each report in the
  `gold` task and can pre-select it, but the annotator reads every report and chooses and
  saves every final label. Suggestions are never written to `labels/annotations/`, and each
  saved row records the suggestion it was shown (`suggested`), so we can report how often
  the final label changed it. Review the reports flagged `unsure` first (sidebar filter).
- Suggestions are hidden in the optional `relabel` and `second` tasks, so a repeat pass or a
  second annotator would label without them.
- First pass: all 300 reports (`gold` task in the app). Keep sessions short; quality
  drops after about an hour.
- **Do not look at reporter problem codes or weak labels** while labeling; the app hides
  them, so the gold labels stay independent of the weak labels.
- Labels were reviewed by one annotator with LLM assistance; no repeat-labeling pass was
  done. The app still supports one: the `relabel` task, at least 7 days after the first pass,
  then `make agreement`.
- If the guide turns out to be unclear, write the case in a note, finish the pass, then
  change the guide and bump `SCHEME_VERSION`. Do not change the rules halfway through a
  pass.
