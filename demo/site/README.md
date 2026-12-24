---
title: Medical Device Safety LLM
emoji: 🩺
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Search and trends over FDA device adverse-event reports
models:
  - BAAI/bge-small-en-v1.5
  - cross-encoder/ms-marco-MiniLM-L6-v2
---

# Medical device safety LLM: demo

Similar-event search, cited answers and failure-mode trends over FDA medical-device
adverse-event reports. Search runs in your browser over a random monthly sample of 14,335
reports; the trends, scores and answers are precomputed.

Code, methods and limitations: <https://github.com/data2dev/medical_device_safety_llm>

**Data:** public [openFDA](https://open.fda.gov) reports (CC0).

**Disclaimer:** research and portfolio project, not for clinical, regulatory or safety
decisions. Reports are unvalidated and do not show that a device caused an event.
