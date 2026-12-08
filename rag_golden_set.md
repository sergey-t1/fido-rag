
# RAG Golden Set

The machine-readable retrieval evaluation dataset is maintained in [`golden_set.json`](golden_set.json). This Markdown file remains the human-readable reference.

## Test 001 — FidoNet Overview

**Question:**
What is the FidoNet BBS network, how did bulletin board systems communicate with each other over telephone lines and modems, and how were messages and files exchanged between nodes?

**Expected facts:**
- FidoNet connects FidoNet-compatible BBS systems.
- Communication uses telephone lines and modems.
- Messages and files are exchanged as FidoMail packets.
- Messages are grouped by destination address.
- Zone, Net, and Node identify BBS systems.

**Expected source:**
FIDO-THE-BOOK_ocr.pdf

**Evaluation:**
Pending detailed retrieval inspection.

---

## Test 002 — FidoNet Addressing

**Question:**
Explain how FidoNet addresses are structured. What are Zone, Net, and Node numbers, and what role does each one play in identifying a BBS within the network?

**Expected facts:**
- Address format: Zone:Net/Node.
- Zone identifies a geographic zone.
- Net identifies a network.
- Node identifies a specific BBS within a network.

**Expected source:**
FIDO-THE-BOOK_ocr.pdf, page 63

**Evaluation:**
Preliminary pass.

---

## Test 003 — Host Node

**Question:**
What is a FidoNet host node, what responsibilities does it have, and how does it help deliver messages between BBS systems that belong to different networks?

**Expected facts:**
- A host node is identified by the HOST keyword in the node list.
- It participates in routing mail between networks.
- It may have administrative responsibilities.
- Exact responsibilities require verification against the source.

**Expected source:**
FIDO-THE-BOOK_ocr.pdf, page 69

**Evaluation:**
Preliminary pass. Verify node-number assignment claim.
