# RAG Experiment Log

## Project Overview

- **Confirmed:** The current indexed source is `FIDO-THE-BOOK_ocr.pdf`.
- **Confirmed:** The current FAISS index contains 191 vectors, and `storage/chunks.json` contains 191 chunks from that source.
- **Confirmed:** A recent index build loaded 109 text-bearing PDF pages and produced 191 chunks.
- **Assumption requiring verification:** The 109 loaded pages represent the intended complete FIDO corpus; OCR coverage and extraction quality have not been audited page by page.

### Current Project Status

<!-- AUTO_STATUS_START -->
Retrieval experiment logging is active. Current index metadata: 191 chunks; source files: FIDO-THE-BOOK_ocr.pdf. Latest run: 2026-12-08T16:30:37+02:00; latest query retrieved chunks and generation completed.
<!-- AUTO_STATUS_END -->

## Current Architecture

1. `ingest.py` extracts existing page text from PDFs in `data/`.
2. `chunker.py` splits extracted text into overlapping chunks while preserving source and original page metadata.
3. `build_index.py` requests embeddings from Ollama, normalizes the vectors, creates a FAISS `IndexFlatIP` index, and writes the index and chunk records under `storage/`.
4. `retrieval.py` embeds each query through Ollama and retrieves the nearest chunks from FAISS.
5. `rag.py` sends retrieved context to Ollama for answer generation and appends retrieval and generation diagnostics to this journal.

## Current Configuration

| Setting | Current value | Status |
| --- | --- | --- |
| Source document | `FIDO-THE-BOOK_ocr.pdf` | Confirmed in current chunk metadata |
| Chunk count | 191 | Confirmed in current chunk metadata and recent build output |
| Embedding model | `nomic-embed-text` | Confirmed in code |
| Embedding service | Ollama (`/api/embed`) | Confirmed in code |
| Vector database/index | FAISS `IndexFlatIP` | Confirmed in code |
| Similarity | Inner product over normalized vectors (cosine similarity) | Confirmed in build and retrieval code |
| Retrieval `TOP_K` | 3 | Confirmed in code |
| Generation model | `qwen2.5:3b` | Confirmed in code |
| Generation service | Ollama (`/api/chat`) | Confirmed in code |

## Golden Set Reference

The golden questions and their expected facts are maintained in [`rag_golden_set.md`](rag_golden_set.md). This log intentionally references that file instead of duplicating its contents. The golden set has not been modified by the experiment logger.

## Retrieval Experiments

Each interactive query is appended below with its timestamp, exact question, retrieved rank and score, source, original PDF page, and full chunk text. Retrieval failures are recorded as well. No prior entries are overwritten.

<!-- EXPERIMENT_ENTRIES_START -->

### Query — 2026-11-24T15:12:05+02:00

#### Query Details

**Exact user question:**

```
Explain how FidoNet addresses are structured. What are Zone, Net, and Node numbers, and what role does each one play in identifying a BBS within the network?
```

**Generation completed successfully:** Not completed (retrieval failed)

**Execution errors:**

- `ConnectionError: HTTPConnectionPool(host='localhost', port=11434): Max retries exceeded with url: /api/embed (Caused by NewConnectionError("HTTPConnection(host='localhost', port=11434): Failed to establish a new connection: [Errno 1] Operation not permitted"))`

#### Retrieved Chunks

No chunks were retrieved.

#### Generation Result

No generated answer was available.


### Query — 2026-11-24T15:12:29+02:00

#### Query Details

**Exact user question:**

```
Explain how FidoNet addresses are structured. What are Zone, Net, and Node numbers, and what role does each one play in identifying a BBS within the network?
```

**Generation completed successfully:** Yes

**Execution errors:** None

#### Retrieved Chunks

##### Rank 1

- **Similarity score:** `0.791226`
- **Source filename:** `FIDO-THE-BOOK_ocr.pdf`
- **Original PDF page:** 63
- **Chunk ID:** `FIDO-THE-BOOK_ocr.pdf_p63_c0`

**Full retrieved chunk text:**

```
Joining The Public Network 
’ The largest currently operating FidoNet-based network had over 2400 nodes.all over the 
world as of January, 1988. This public independent network was set up with the 
cooperation of, but in no way affiliated with, Fido Software. . 
. (See 
next section for details on node numbers.) Unless you're a private organization with 
special needs, the public network is probably your best bet for sending and receiving 
FidoMail. 
Nodes, Nets, Regions, and Zones 
When you join the public network, you'll be assigned three special numbers. These 
numbers are meant to identify your BBS uniquely, and represent your Fido’s address. 
Other BBS’s will use this address to get FidoMail to your system. For example, a typical 
address is 1:125/111. (The colon and slash serve as special delimiters.) When you get 
these numbers, you'll need to type them into the proper place in the file Fido.INI; then 
you'll need to run SET-FIDO again so that your system realizes you've made these 
changes. 
Don’t assign yourself numbers: Unless you’re the person 
designated within your network to assign zone, net, and node 
numbers, don’t assign numbers to yourself. If you assign yourself 
numbers arbitrarily within a network and then start to exchange 
FidoMail, you’re likely to cause incredible confusion and cause 
much mail to be misdirected or even lost. Networks are 
cooperative entities, and the rules by which networks work are 
decidedly not random, arbitrary, or capricious. 
The first number in the address (1 in the example) is the zone number; it represents 
some vast geographic area, usually a country — in this case the United States. 
The second number (125) represents your net, the affiliation of Fidos in your specific 
geographic area — the San Francisco Bay area in the example given. All members of a 
given net are usually in the same telephone area code, and tend to send mail destined for 
outside the net’s area to the same host node who then forwards the mail appropriately to
```

##### Rank 2

- **Similarity score:** `0.771296`
- **Source filename:** `FIDO-THE-BOOK_ocr.pdf`
- **Original PDF page:** 63
- **Chunk ID:** `FIDO-THE-BOOK_ocr.pdf_p63_c1`

**Full retrieved chunk text:**

```
some vast geographic area, usually a country — in this case the United States. 
The second number (125) represents your net, the affiliation of Fidos in your specific 
geographic area — the San Francisco Bay area in the example given. All members of a 
given net are usually in the same telephone area code, and tend to send mail destined for 
outside the net’s area to the same host node who then forwards the mail appropriately to 
nodes within its own net. If you live in a part of a country that has few Fidos, you'll 
receive a region number instead of a net number; it has the same purpose as a net 
number, except that members of a region tend to have different area codes and live 
farther apart from each other. 
The third number (111) is your node number. You’re the only Fido in your net or 
region who has this number. Somebody in another net might have that same node 
number, just as somebody in a different telephone area code might have same seven-digit 
telephone number. 
Fido Version 12 53 Copyright 1987 Tom Jennings
```

##### Rank 3

- **Similarity score:** `0.766476`
- **Source filename:** `FIDO-THE-BOOK_ocr.pdf`
- **Original PDF page:** 69
- **Chunk ID:** `FIDO-THE-BOOK_ocr.pdf_p69_c0`

**Full retrieved chunk text:**

```
Node List 
The node list is the master list of all nodes in the network. This master list resides in a 
text file called NODELIST.BBS. You must have a node list in your Fido subdirectory for 
FidoNet to be able to work. (If you got the node list through IFNA, it’s called 
NODELIST.nnn, where nnn is a three-digit number that defines the day of the year this 
node list was prepared. Be sure to run the proper IFNA-supplied programs before you 
use it.) 
Each entry in the node list represents a single board. The entry has the following form in 
the following order, with elements separated by tabs or spaces: 
Key Number Cost Baud Name Phone Location Comment 
The following list defines what each element in a node list entry means: 
Key Tells what this line defines: If blank, defines a simple node in a net; ZONE 
defines ZONE host; HOST defines NET host; REGION defines a logical, as 
opposed to physical, net (FidoMail goes direct, as opposed to through a 
host); NODELIST identifies this as the node list itself, and everything after 
it in the line is ignored. 
Number Node, net, or zone number (depending on the Key word). This number 
cannot be zero. If the keyword is NODELIST, then this number can be 
anything. 
Cost How much you want to charge a caller, in cents per message, to send a 
message to this board from your board. When this cost is zero, it defines a 
call you don’t charge for (usually a local call). If this number is greater 
than zero, the caller must have enough credit in the caller record to pay 
for the call; otherwise FidoNet won't send the message. As system 
operator, you change somebody's credit using the SYSOP.EXE utility 
described in Chapter 2. 
Baud The speed Fido will set your modem to when it’s time to call this board. The 
number is always a multiple of 300. Fido won't set your modem to a 
number greater than it can handle, no matter what this number is.
```

#### Generation Result

**Source citations detected in the answer:**

No source/page citation pattern detected; see the verbatim answer below.

**Generated answer (verbatim):

```
FidoNet addresses are structured as three numbers: the zone number, the net number, and the node number. Here's how they work together to identify a Bulletin Board System (BBS) within the network:

- **Zone Number (1 in the example)**: This represents a vast geographic area, usually a country like the United States. In the example given, the zone number is 1. It identifies the broad region where your BBS is located. 

- **Net Number (125 in the example)**: This is your affiliation within your zone, referring to the specific geographic area, such as the San Francisco Bay area. It's based on the telephone area code and helps route FidoMail within that specific area. All members of the same net tend to use the same host node to forward messages.

- **Node Number (111 in the example)**: This is unique to your BBS and unique within your net. Other BBS’s will use this address to get FidoMail to your system. 

To summarize, FidoNet address 1:125/111 would be used to send FidoMail to your BBS. The zone number locates you within a country, the net number within an area code, and the node number uniquely identifies your BBS. When you join the public network, you receive these three numbers and store them in a file (like Fido.INI). This address structure allows for efficient routing of FidoMail throughout the network.
```


### Query — 2026-12-08T16:30:37+02:00

#### Query Details

**Exact user question:**

```
What is the FidoNet address format, and what do the Zone, Net, and Node numbers identify?
```

**Generation completed successfully:** Yes

**Execution errors:** None

#### Retrieved Chunks

##### Rank 1

- **Similarity score:** `0.767649`
- **Source filename:** `FIDO-THE-BOOK_ocr.pdf`
- **Original PDF page:** 87
- **Chunk ID:** `FIDO-THE-BOOK_ocr.pdf_p87_c0`

**Full retrieved chunk text:**

```
This will be message #46 
From: Studley Whackburn on Fido 1:125/101 
To: 
The number at the end of the From: field is the address of the Fido you're calling from. 
A full address has three sections to it, and it’s written in the form zone:net/Fido. (The 
colon and the slash are important.) When you send FidoMail to somebody, you need to 
include a FidoNet numeric address. To continue the example: 
This will be message #46 
From: Studley Whackburn on Fido 1:125/101 
To: Tim Pozar 
Current Net is NET 125 SF Bay Net, San Francisco CA, $0.26 
Z)one N)et F)ido (or numeric FidoNet address) (?=Help): 1:101/318 
This piece of FidoMail is going to the Fido board whose complete address is Zone 1, Net 
101, Fido 318. 
The first number in the address is the zone number; it represents some vast geographic 
area, uSually a country. Zone is a feature that's just starting to be used; you can usually 
ignore it. 
The second number (101) represents the net, the affiliation of Fidos in a particular 
geographic area — in the example, the state of Massachusetts (and one or two stragglers 
from Rhode Island). Note that this number is always followed by a slash. 
The third number (318) is the Fido number — the number of a specific Fido board. Only 
one Fido in a net has this number. Somebody in another net might have that same node 
number, just as somebody in a different telephone area code might have same seven-digit 
telephone number. 
So you can write this complete FidoNet address as either 1:101/318 or simply 101/318. 
Finding an address 
The problem is how to find the address of the Fido that somebody uses. Unfortunately, 
there’s no international FidoNet caller's directory. Ideally, you know the complete 
numeric address of the Fido that your friend uses. Short of that, FidoNet can help you
```

##### Rank 2

- **Similarity score:** `0.766543`
- **Source filename:** `FIDO-THE-BOOK_ocr.pdf`
- **Original PDF page:** 87
- **Chunk ID:** `FIDO-THE-BOOK_ocr.pdf_p87_c1`

**Full retrieved chunk text:**

```
telephone number. 
So you can write this complete FidoNet address as either 1:101/318 or simply 101/318. 
Finding an address 
The problem is how to find the address of the Fido that somebody uses. Unfortunately, 
there’s no international FidoNet caller's directory. Ideally, you know the complete 
numeric address of the Fido that your friend uses. Short of that, FidoNet can help you 
find the Fido’s address if you know the Fido’s net number, its name, or its city. Assume 
for this exercise that your friend has an account on the PC WEEK board in Boston, 
Massachusetts. 
The N Command 
The N command shows you a list of all the nets: 
NET 1 Int’l Tech Coord, So Roxana IL, $0.22 
NET 10 Calif Nevada, Lompoc CA, $0.26 
NET 102 SoCalNet, Los Angeles CA, $0.26 
NET 16 New England, CT ME MA NH RI VT, $0.20 
NET 101 MassNet, Gardner MA, $0.20 
NET 713 QLD NET, BRISBANE QLD AUSTRALIA, $2.38 
NET 59 OCEANIA INDEPENDENT, SOUTH PACIFIC, $2.38 
Fido Version 12 77 Copyright 1987 Tom Jennings
```

##### Rank 3

- **Similarity score:** `0.759779`
- **Source filename:** `FIDO-THE-BOOK_ocr.pdf`
- **Original PDF page:** 111
- **Chunk ID:** `FIDO-THE-BOOK_ocr.pdf_p111_c0`

**Full retrieved chunk text:**

```
Node variable (FidoNet address) 8, 10 
node, what it means 53 
nodelist 
compiling 62 
format and contents 60 
sample file 62 
what it does 60 
nodelist files 91 
NODELIST.BBS 60, 62, 91 
NODELIST.IDX 62, 91 
NODELIST.NMP 62, 91 
NODELIST.NTC 91 
NODELIST.SYS 62, 91 
nodes 51, 79 
nodes, network host 53 
NODES.BBS 91 
NODES.HLP 27, 91 
non-terminating loop see loop 
NOPWD.ANS 90 
NOPWD.BBS 31, 32, 90 
NOPWD.QES 31, 32, 90 
Normal-Limit (caller time limit) 8 
Normal-Limit variable (caller time limit) 9 
O)utside command 68 
O)utside command errorlevel 9 
O)verride-Path command 76, 85 
O-Errorlevel (Outside command) 9 
O-Errorlevel variable (Outside command) 8 
OPTional events 24 
P)age-Operator command 27, 39, 67, 90 
P)age-Operator command- enabling it 22 
P)assword command inside C)hange 67 
P)revious command 72 
PAGE.BBS 27, 90 
Path-Display variable 8, 12 
pathnames, message and file areas 13 
previous Fido versions see Version 11 
private systems 29, 31, 32, 33 
Private variable (Private vs. Public) 8, 12, 32 
privilege level 4 and higher 43, 80 
privilege levels 14, 16, 18, 33, 36, 38, 45, 66 
privilege levels, initial settings 19 
privilege levels on message and file areas 13 
public bulletin board networks 53
```

#### Generation Result

**Source citations detected in the answer:**

No source/page citation pattern detected; see the verbatim answer below.

**Generated answer (verbatim):

```
The FidoNet address format is Zone:Net/FNode. The Zone number identifies a vast geographic area, usually a country. The Net number represents the affiliation of Fidos in a particular geographic area, like a state. The Node number specifies a specific Fido board within that net. 

Source: FIDO-THE-BOOK_ocr.pdf
Page: 87
```
<!-- EXPERIMENT_ENTRIES_END -->

## Generation Evaluation

Generation completion and the generated answer are recorded per query. Citation text detected in the answer is recorded alongside the complete answer. No automated quality evaluation or pass/fail scoring is performed; evaluation remains pending manual review against the Golden Set.

## Issues and Findings

- **Confirmed:** The application retrieves up to three chunks per query and has no minimum-similarity threshold.
- **Confirmed:** Source citations are requested in the generation prompt, but citation correctness is not programmatically validated.
- **Requires verification:** OCR text quality, page-level extraction completeness, and retrieval relevance across all Golden Set questions.
- **Requires verification:** Generation answer accuracy and whether citations point to the correct source pages.

## Engineering Decisions

- Keep the existing interactive question-and-answer workflow.
- Record diagnostics after each query without changing retrieval, ranking, `TOP_K`, embedding or similarity calculations, or generation prompts.
- Store the journal inside the `rag/` project folder and preserve historical experiment entries by appending them.
- Do not calculate evaluation scores or claim experiment success without manual evaluation evidence.

## Next Steps

<!-- AUTO_NEXT_STEPS_START -->
1. Review the latest retrieved chunks against the relevant expected facts in `rag_golden_set.md`.
2. Manually assess the generated answer and source/page citations; record conclusions only after review.
3. Run the remaining Golden Set questions and continue appending results without overwriting prior entries.
<!-- AUTO_NEXT_STEPS_END -->


## Generation Reliability — 2026-12-09

### Evaluation Run

- **Environment:** Local Ollama generation evaluation; retrieval K=3.
- **Test cases:** 4.
- **Abstention:** Test 004 correctly abstained from answering a personal BBS question not covered by the corpus.
- **Grounding:** Test 003 now correctly identifies `HOST` as a NET host, not a ZONE host. This resolves the previously observed role-confusion failure.
- **Addressing:** Test 002 correctly describes Zone, Net, and Node roles. The answer uses "Node" while the source also uses "Fido" for the third address component; preserve this source terminology in future responses.
- **Citation compliance:** Tests 001–003 emitted no parseable citations. Prompt-only citation instructions are therefore insufficient.
- **Remaining factual concern:** Test 001 includes details about protocol behavior and efficiency that require claim-by-claim review against retrieved chunks. Fluent output is not evidence of grounding.

### Engineering Decision

Move citation metadata ownership into application code. The model may cite numbered retrieved chunks, but it must not author source filenames or page numbers. If it omits chunk references, the application will append a clearly labelled **Retrieved sources** list using unique source/page pairs from the actual retrieval results. This provides traceability only; it does not claim that every listed page supports every sentence. Invalid model references remain visible and cause validation failure. Abstentions receive no citations.

### Next Steps

1. Run the updated citation unit tests and full test suite.
2. Re-run the four local generation Golden Set cases and inspect citation output.
3. Manually review Test 001 for unsupported claims and tighten answer scope if needed.
4. Once generation reliability is stable, move to README, architecture documentation, and portfolio presentation rather than expanding the benchmark indefinitely.


## Generation Reliability Follow-up — 2026-12-09

### Local Evaluation Findings

- **Confirmed:** All local unit tests pass after the retrieved-source fallback was added.
- **Confirmed:** Test 004 abstains correctly when the corpus does not contain the requested personal BBS details.
- **Confirmed:** Test 003 regressed: despite page 69 explicitly defining `HOST` as a NET host and `ZONE` as a ZONE host, the generated answer called a FidoNet host node a ZONE host.
- **Confirmed:** Test 001 mentions modems, while the displayed retrieved excerpts establish telephone-line communication but do not explicitly mention modems. This claim is not adequately grounded by the shown context.
- **Confirmed:** Fallback source/page validation passes for answerable outputs, but only establishes retrieval traceability, not claim-level support.
- **Decision:** Add an explicit terminology-preservation instruction for the HOST/ZONE mapping and represent citation validation for abstentions as `not_required`, rather than a failed check.
- **Scope:** Do not alter retrieval configuration, embeddings, chunking, or TOP_K based on these generation-only findings.

### Next Validation

1. Run the full unit test suite.
2. Re-run `python evaluate_generation.py` and inspect whether Test 003 preserves the HOST/NET-host mapping.
3. Confirm Test 004 reports citation validation as not required.
4. If the model still confuses the mapping, prefer a deterministic, context-derived guard or narrower answer strategy over adding more prompt prose.
5. After this targeted check, move to project packaging and portfolio presentation.

- **Additional prompt guard:** Do not accept facts presupposed by the question as evidence; when a requested mechanism (such as modem use) is not explicitly established by retrieved text, state that the source does not specify it.
