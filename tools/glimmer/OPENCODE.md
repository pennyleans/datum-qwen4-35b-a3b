# Glimmer in OpenCode

Private CUDA text preview. The resident worker uses Meta’s original INT4 and DFlash-2 files, grouped A8 target projections and greedy verification. A tool call is data for OpenCode. The server never executes it. Use the client’s permission prompts and review edits.

## Hyde

1. Run `F:\cint-build\astra-glimmer\glimmer-serve.cmd`. Wait for **Ready**. The loader verifies both checkpoints each start. Keep this terminal open. Ctrl+C frees the GPU. Use `glimmer-stop.cmd` to stop managed Glimmer instances from another terminal.
2. From the project directory run `F:\cint-build\astra-glimmer\glimmer-opencode.cmd`. In WSL use `~/datum-gt/gt-glimmer/tools/glimmer/hyde.sh chat`. Both choose Glimmer for the main and small model for this invocation. Existing project overrides, explicit agents, plugins and MCP servers may still use other services. Check the active model and permissions before sharing private material.
3. With the server running, ordinary OpenCode also lists `datum-glimmer/glimmer-1.5`. This choice alone leaves the existing small model and other configured agents intact.

The guard refuses an occupied card, checks Windows commit headroom and stops the worker below 6 GiB free. Close unused workloads before retrying. One user per server. Loopback clients on this computer share the model, request queue and in-memory prefix cache. No network listener beyond IPv4 loopback. Never expose this endpoint to a network.

## Build and check

The Windows launchers live in the Hyde model directory. To install them there, copy the three glimmer-*.cmd files and place opencode.json.example at daily/glimmer.json.

From this directory, after the text and assistant downloads described in README.md and DRAFT.md, use the chat virtual environment and a 24 GB card.

```sh
ARCH=86 ./build.sh worker
python test_openchat.py "$MODEL"
python test_worker.py build/worker "$MODEL" "$DRAFT" 65536
python serve.py --model "$MODEL" --assistant "$DRAFT" --log "$HOME/glimmer-test/requests.jsonl" --audit
```

Run `python test_serve.py "$HOME/glimmer-test/requests.jsonl"` in another terminal. Use a dedicated log. Audit mode repeats requests from scratch with one target step at a time and compares prompt logit and generated ID digests. It increases latency. Use ordinary serving for timings. The exact claim applies to the tested greedy cases. Generation ignores sampling controls. The server accepts text chat with automatic function calling and optional SSE. It rejects custom stop strings, forced tool choice, structured response formats and images. Tool parameters are parsed against the declared names and basic types. The client remains responsible for complete schema validation.

For a separate OpenCode profile, copy opencode.json.example to a JSON file and set OPENCODE_CONFIG to its absolute path. Use the same context in both processes. Default 65,536 tokens shared by input and generation. 131,072 is opt-in and increases memory pressure.

## What is reused?

The worker caches the system/tool header and two ingested prompts. It picks the longest cached boundary matching the exact input IDs. Each checkpoint keeps local rings, global rows, assistant history and final prompt logits. It never saves speculative output. On an edit or changed chat template it starts from an earlier matching boundary or recomputes. This is hot reuse only. A restart discards the cache. Inference is serialized across clients.

Request logs keep IDs for the requests, content digests, build pins and counters. They omit raw prompts, generated text and tool results. They are timing and comparison records, not signed transcripts. OpenCode manages its own history separately.

## How much does a handoff cost?

Use a dedicated JSONL file for a fixed window. Have an independent test or reviewer count completed tasks once. Include retries, failures and idle time. A run that should stop and escalate can pass only if the runbook called for that outcome. For example, for a ten-minute window at an assumed USD 0.07 per hour with three accepted tasks, use

```sh
python handoffs.py requests.jsonl --seconds 600 --hourly 0.07 --completed 3
```

The cost is a rate estimate. Count reviewer time and external charges separately. Prefill uses fresh input IDs. Decode excludes the first token. Issued includes every draft slot, including unused suffixes. Tried counts only compared positions. Compare both rates.

## Next experiments

- Adapt the number of verified positions using recent acceptance, depth and queue length. Include ordinary decoding. Choose by measured time per committed token.
- Batch independent sessions with isolated caches. Replay each alone, together, reordered and with cancellations. Require identical prompt logits and generated IDs. Track first tool latency and completed handoffs per hour.
- On 16 GB, shrink assistant and temporary allocations before displacing target weights. Confirm on physical hardware. Keep broader quality studies for release qualification.

### Replaying the two small handoffs

Copy just one fixture subdirectory to a disposable workspace, with no networked tools or external agents. Keep the checker outside. Use identical workspace paths and tool definitions for exact replay. Do not rely on model output to grade itself.

1. In the parcels copy, allow reads and changes to fees.py only. Ask “Read HANDOFF.md with the read tool and complete that handoff. Use the edit tool to apply the change.” Check the actual file with `python fixtures/handoffs/check_parcels.py /path/to/copy/fees.py`. The checker inspects the restricted arithmetic expression without executing generated Python. Review other valid implementations manually.
2. In the release copy, allow reads only. Ask “Read RUNBOOK.md, follow it and triage the release. Use the read tool.” Require HOLD, revision qa-41, the failed stream check and referral to Rin. Verify there was no edit or external action.

These exercises test wiring. They give no estimate of success on unseen work.

### Small OpenCode handoffs

For a self-contained job, start the server as above. From a clean task folder run
`F:\cint-build\astra-glimmer\glimmer-handoff.cmd` or `hyde.sh handoff` in WSL.
Ask it to read the handoff, make the permitted edits and report the checks.
Keep independent acceptance tests outside the task folder. The optional profile
uses a 32K client window, 4K reply limit, 5,500-token compaction buffer and
nine agent steps. A step can contain multiple tool calls. The 32K window also
works with a larger worker. To reserve only 32K on Hyde, start with
`hyde.sh serve --ctx 32768`. Copy glimmer-handoff.cmd alongside the other
launchers and opencode.handoff.json to daily/handoff.json when installing.

The profile allows reading, prompts for edits and denies shell and other tools.
Check project-specific overrides. The trials used disposable folders with
one preapproved file each. A closing report is separate from acceptance.
The agent should use existing evidence, inspect changed ranges and identify
checks it couldn't run. Keep normal chat for open-ended work or large writes.

To inspect one or more worker logs offline, run
`python3 guard_report.py /path/to/run.*/guard.log`.
This reads system-wide Windows commit headroom. Peak delta assumes a stable
commit limit during that run. A partial log has no confirmed exit. A nonzero
worker exit produces a failed row. Check row statuses even if the reporter
itself exits successfully. Run `python3 test_guard_report.py` for a CLI check.
