# Prisma Studio

Studio is a local single-user application. Use Python 3.10 or newer in a virtual environment. From the repository root, run the following commands.

```sh
python -m pip install -r requirements-studio.txt
python -m investigation.studio
```

Go to http://127.0.0.1:8765. Use one server process. The local library is shared by anyone who can access the server. Keep it on loopback. No sign-in or network deployment protections are included.

## Before starting a search

Start Ollama and install the default model with `ollama pull llama3.1`, or set these **process environment** variables before launching Studio. An endpoint must support OpenAI-compatible chat completions and JSON object responses. Studio does not load a .env file itself.

| Setting | Purpose |
|---|---|
| RESEARCH_URL, RESEARCH_MODEL, RESEARCH_KEY | Default endpoint http://localhost:11434/v1/chat/completions and model llama3.1. Keys are optional for local services. |
| REVIEW_URL, REVIEW_MODEL, REVIEW_KEY | Set together to use a separate model for support checks, specialist reviews and planning. Otherwise the same model handles each role. |
| VISION_URL, VISION_MODEL, VISION_KEY | Optional image-capable chat endpoint. Enabling figure review sends up to three illustrated PDF pages for interpretation. |
| BRAVE_API_KEY | Required for optional Brave discovery. The HTML reader visits at most two pages from the exact public hosts listed in investigation/intake.py. It can follow a relevant same-host link. No JavaScript or authenticated browsing. |
| OPENALEX_API_KEY | Optional academic index key. Europe PMC and OpenAlex receive search terms. |

A question, passages and reviewer feedback can reach configured providers. Follow-up search terms can reveal document content. Use only material you may share. The PDF reader requires selectable text, supports up to 150 pages and accepts a file of at most 12 MB. Visual interpretations appear separately in Sources. They cannot serve as quotations.

## Research workflow

1. Choose a question, inspect Settings and set a budget. A round reads up to ten documents and can use four model requests per document plus up to seven for review, retries and planning. Use a small pilot before large investigations. One investigation runs at a time. Stop is cooperative and can wait for an active search or model call.
2. Optionally attach a PDF or the original systematic review engine's data.json. An imported review contributes candidates in round one. Previous judgments are not carried over. Attached PDFs use one paper slot. Search still runs.
3. Open Findings to inspect stored quotations and context. Verify against the original source. The model may accept incorrect inferences. Graph links between papers indicate shared vocabulary, not causation. Topic links use question terms. Related documents use binary TF-IDF cosine similarity. The graph displays up to 90 edges. The export contains all edges.
4. Review log separates failed checks from advisory opinions. Methods, replication and novelty prompts consider up to twelve recent accepted findings. Run a suggested search to test a critique. The novelty view cannot establish originality.
5. Continue runs one follow-up round. Check for new papers repeats the original search. It can read previously unseen records and withdraw claims linked to newly flagged publications returned by the search. Search results are bounded and some retractions may remain undetected. The archive retains historical reviewer comments and past searches.
6. Export ZIP includes the report, archive JSON and CSV files for claims, sources and graph edges. Keep local copies before updating a run if you need historical snapshots. Local SQLite data resides in .cache/investigations.sqlite relative to the launch directory.
7. Analysis lab recomputes a reported pooled estimate from user-entered independent study effects and standard errors on the same scale. It runs leave-one-out checks with 3–200 rows. The input format uses one line per study without a header. Avoid commas in study names. This does not execute papers' code or infer whether pooling is scientifically appropriate.

### Living updates

Copy the run ID from the results page. In a terminal with the same working directory and environment, run `python -m investigation.watch RUN_ID --hours 24`. Omit --hours for one refresh. The process must remain running for recurring checks. It prints source and claim changes as JSON. Stop it before editing the same investigation elsewhere. Updates use academic search and can incur model charges.

### Validation and comparison

Run `python -m unittest discover -s tests` offline. With Studio and its model running, use `python -m investigation.smoke "remote working productivity" --rounds 2 --width 1`. This opt-in test makes live calls, creates a saved run and compares the downloaded ZIP to the API response. It returns a failure on provider errors, missing findings or broken evidence links.

Run `python -m investigation.benchmark archive.json` on an extracted archive to test offsets and graph links. For paired evaluation, pass a JSON array of human-scored results. Supply one row for every system and question, with the same reference studies per question. The example is synthetic.

```json
[
 {"system":"A","question":"q1","claims":[true,false],"expected":["doi1","doi2"],"retrieved":["doi1"],"seconds":12,"cost":0.05},
 {"system":"B","question":"q1","claims":[true,true],"expected":["doi1","doi2"],"retrieved":["doi1","doi2"],"seconds":20,"cost":0.08}
]
```

Each boolean is a human judgment of support for one claim. Macro averages include support rate, reference-study recall, elapsed seconds and cost. Use identical source access, time limits, units and blinded reviewers. No comparison with a commercial product is implied by the included tests.

The optional browser regression test needs a running Studio with at least one completed run. Install Playwright with `python -m pip install playwright` and `python -m playwright install chromium`. Run `python tests/browser_smoke.py`. To use an existing Chromium installation, set CHROMIUM_PATH to its executable. This test checks navigation, downloads and calculations at mobile and desktop widths without submitting another model request.
