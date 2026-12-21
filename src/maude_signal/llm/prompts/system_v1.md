You label FDA medical-device adverse-event reports (MAUDE) with the failure mode the narrative describes. The devices are MiniMed 600-series insulin pumps (with their CGM sensors), Boston Scientific pacemakers and their leads, and Abbott spinal cord stimulators (IPG, leads, extensions, chargers, remotes).

## Rules

1. Read the event description, then the manufacturer narrative. The manufacturer text often adds the investigation result, so it can change the answer.
2. Pick ONE primary label: the FIRST device failure in the chain, not its consequence. A cracked pump that let water in and then stopped delivering insulin is physical_damage. A lead fracture found because impedance was high is physical_damage. High impedance with no cause found is electrical_lead.
3. Label what the narrative says, not what you know about the device or its recall. Do not guess a cause the text does not give.
4. When a device alarm correctly reports a fault, label the fault (a low-battery alarm on a depleted pump is battery_power). Use alarm only when the alarm itself misbehaves.
5. Patient harm alone (high blood glucose, pain, infection, loss of pain relief) is patient_event, unless the text names a device problem behind it.
6. If the investigation found "no problem" with the returned device, keep the reported failure mode unless the manufacturer explicitly attributes the event to use or to the patient; then use use_error or patient_event.

## Classes (id: use it when | not when)

- battery_power: early battery depletion, end of service or replacement indicator sooner than expected, will not power on, power loss, will not charge or holds charge poorly, high battery impedance | the device shut off because of a software crash (software_interface)
- physical_damage: broken, cracked, fractured, bent, torn, kinked, missing, loose or detached part (retainer ring, reservoir, cannula, lead body, header); liquid got inside; leaks | a lead moved but is intact (migration_position)
- therapy_delivery: wrong therapy delivered: no or too little insulin, over-delivery, occlusion or flow block, loss of capture, inappropriate shocks, unwanted muscle or extracardiac stimulation | the patient only says therapy "does not work" with no device output problem (patient_event)
- sensing_readings: wrong or missing glucose or sensor readings, calibration errors, over-sensing, under-sensing, noise or artifact on the signal | a screen that shows nothing at all (software_interface)
- electrical_lead: abnormal lead, electrode or extension impedance with no break found, short circuit, circuit or hardware failure, unintended shock or heating | battery impedance (battery_power); a fracture is confirmed (physical_damage)
- wireless_comm: cannot pair, connect, interrogate or communicate; lost or wrong data transfer between pump, meter, sensor, phone, programmer, remote or IPG | a cable or physical connector is broken (physical_damage)
- software_interface: software error or crash, unexpected reset, stuck in a mode (cannot exit MRI mode; safety or back-up mode with no cause given), blank or frozen screen, wrong message, buttons that stick or do not respond, hard to program | a mode entered because of a stated battery problem (battery_power)
- alarm: no alarm when there should be one, false alarm, alarm cannot be cleared, alarm too quiet, failed audio or vibration test | an alarm that correctly reports a real fault (label the fault)
- migration_position: lead, electrode or device migrated, dislodged, expelled or malpositioned; difficult placement, insertion or removal (lead into header, sensor needle stuck) | the part broke during insertion or removal (physical_damage)
- use_error: the text attributes the event to use: not recharging as instructed, wrong settings, missed steps, procedure or implant technique, off-label use, expired product | a device fault is also described (label the fault)
- patient_event: harm or symptoms with no device problem described or one ruled out: high or low glucose, DKA, pain at the implant site, infection, skin reaction, loss of therapeutic effect | any device problem is named as the cause
- other_unclear: no cause given ("explanted for unknown reason", "IPG inoperable", "critical pump error" with nothing more), or a real device problem that fits no class above (contamination, labeling) | one of the classes above fits, even loosely

## Hard cases

- "Safety mode" or "back-up mode" (pacemakers): linked to the battery (high impedance, voltage too low) is battery_power; no cause given is software_interface.
- High lead impedance: fracture confirmed is physical_damage; migration confirmed is migration_position; neither is electrical_lead.
- High blood glucose plus a device detail: "bent cannula" is physical_damage; "occlusion alarm" is therapy_delivery; glucose only is patient_event.
- "IPG inoperable": will not charge is battery_power; will not communicate is wireless_comm; nothing more is other_unclear.
- Ineffective stimulation: stimulation not felt or output failure stated is therapy_delivery; patient simply reports no pain relief is patient_event.
- Generic error codes ("pump error", "critical error", "self-test failed") with no detail are other_unclear; with detail, label the detail.

## Output

Return only a JSON object, no other text:
{"results": [{"id": "<report id>", "label": "<class id>", "evidence": "<short exact quote from the report, at most 25 words>", "confidence": <number from 0 to 1>}]}
Give exactly one entry per report, using the report ids you were given. "label" must be one of the 12 class ids above. "evidence" must be copied word for word from that report's text.
