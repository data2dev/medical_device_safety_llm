"""The failure-mode label scheme (Phase 2).

Twelve classes, simplified from the IMDRF Annex A device-problem hierarchy and trimmed to
what the reporter-assigned codes for our three device groups actually contain. The
labeling guide (`labels/LABELING_GUIDE.md`) gives the decision rules and an example for
each class; this module is the single source of the class ids, so code, prompts and the
labeling app cannot drift apart.

Each report gets one primary label: the first device failure in the chain of events, not
its consequence (a cracked pump that let water in and then stopped delivering insulin is
`physical_damage`, not `therapy_delivery`). An optional secondary label records a second,
independent problem.
"""

from __future__ import annotations

from dataclasses import dataclass

SCHEME_VERSION = "v1"


@dataclass(frozen=True)
class LabelClass:
    id: str
    name: str
    definition: str
    imdrf: str  # the IMDRF Annex A level-1 groups it draws from


CLASSES: tuple[LabelClass, ...] = (
    LabelClass(
        "battery_power",
        "Battery / power",
        "The device loses or lacks power: early battery depletion, will not power on, "
        "shuts down from power loss, charging or recharging fails, high battery "
        "impedance, early replacement or end-of-life indicator.",
        "Electrical/Electronic Property (power, battery)",
    ),
    LabelClass(
        "physical_damage",
        "Physical damage",
        "A physical part is broken, cracked, fractured, bent, torn, missing, loose or "
        "detached, or liquid got inside the device. Includes lead fracture when the "
        "report describes the break itself.",
        "Material Integrity; Mechanical; Device Component; Environmental",
    ),
    LabelClass(
        "therapy_delivery",
        "Therapy delivery",
        "The therapy itself is wrong: too much, too little or no insulin; occlusion or "
        "blocked flow; pacing or stimulation not delivered, lost capture, inappropriate "
        "shocks, stimulation at the wrong strength or place.",
        "Infusion or Flow; Output",
    ),
    LabelClass(
        "sensing_readings",
        "Sensing / readings",
        "The device measures or detects wrongly: inaccurate glucose or sensor readings, "
        "calibration errors, over-sensing, under-sensing, signal noise or artifact.",
        "Sensing; Calibration; Incorrect Readings",
    ),
    LabelClass(
        "electrical_lead",
        "Electrical / lead integrity",
        "An electrical fault outside the battery: abnormal (high or low) lead or "
        "electrode impedance, short circuit, circuit failure, unintended shock, "
        "overheating of electronics.",
        "Electrical/Electronic Property (impedance, circuit)",
    ),
    LabelClass(
        "wireless_comm",
        "Wireless / communication",
        "Devices fail to talk to each other: pairing, telemetry, interrogation, "
        "Bluetooth or app connection, lost or garbled data transfer.",
        "Wireless Communication; Communication or Transmission",
    ),
    LabelClass(
        "software_interface",
        "Software / display / controls",
        "Software error, unexpected reset, device stuck in a mode (e.g. cannot exit MRI "
        "mode), blank, frozen or wrong display or message, buttons that do not respond, "
        "programming difficulty.",
        "Computer Software; Display; Human-Device Interface",
    ),
    LabelClass(
        "alarm",
        "Alarm problem",
        "An alarm or alert misbehaves: no alarm when there should be one, false or "
        "unexpected alarm, alarm that cannot be cleared, inaudible alarm.",
        "Protective Measures (alarm system)",
    ),
    LabelClass(
        "migration_position",
        "Migration / position",
        "A lead, electrode or implanted device moved, dislodged, was expelled, or sits "
        "in the wrong place; or placing, inserting or removing it was difficult.",
        "Migration; Positioning",
    ),
    LabelClass(
        "use_error",
        "Use error",
        "The narrative says the problem came from how the device was used, programmed, "
        "implanted or maintained (user error, wrong procedure, off-label use), and no "
        "device fault was found.",
        "Use of Device",
    ),
    LabelClass(
        "patient_event",
        "Patient event, no device fault",
        "A patient harm or symptom is reported (high or low glucose, DKA, pain, "
        "infection, skin reaction, loss of therapeutic effect) and no device problem is "
        "described or one was ruled out.",
        "Patient-Device Interaction; Adverse Event Without Identified Device Problem",
    ),
    LabelClass(
        "other_unclear",
        "Other / unclear",
        "Not enough information to tell what failed, or a device problem that fits none "
        "of the classes above.",
        "Insufficient Information; Appropriate Term Not Available",
    ),
)

CLASS_IDS: tuple[str, ...] = tuple(c.id for c in CLASSES)
BY_ID: dict[str, LabelClass] = {c.id: c for c in CLASSES}

# Classes that describe the absence of an identified device fault. When a report's codes
# point both to one of these and to a device fault, the device fault wins.
NON_FAULT = ("patient_event", "use_error", "other_unclear")


def validate(label: str | None, allow_empty: bool = False) -> str:
    """Return the label stripped, or raise ValueError if it is not a class id."""
    label = (label or "").strip()
    if not label and allow_empty:
        return ""
    if label not in BY_ID:
        raise ValueError(f"unknown label {label!r}; expected one of {', '.join(CLASS_IDS)}")
    return label
