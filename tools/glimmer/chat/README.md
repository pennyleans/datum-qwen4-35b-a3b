# Glimmer text bridge

Run from `tools/glimmer` with Python 3.12 on Linux. Use the Meta Muse Glimmer 1.5 30B INT4 files at `a40eef960bfbb0afd41ced4ba1fc168f46d968bf`. The bridge checks the tokenizer, tokenizer config, chat template and generation config against [the manifest](../pins.json). It needs no network after setup.

```sh
python3 -m venv /tmp/glimmer-chat-env
. /tmp/glimmer-chat-env/bin/activate
python3 -m pip install -r chat/requirements.txt
python3 chat/test_chat.py "$MODEL"
python3 chat/chat.py --model "$MODEL" --prompt Hello --ids-only | sha256sum
```

Set `MODEL` to the local model directory. The example emits 142 decimal IDs in one LF-terminated line with SHA-256 `a1b42d701970e10ef59fc083b59cd79766c3a4d9355ee2fd61b8c4571c39267e`. The tests use a stub executable and require only the four text assets.

The prompt IDs matched Transformers 5.27.1 on the example, the dated low-effort fixture and a Unicode prompt containing literal control and media markers.

Set `RUNTIME` to the local inference executable. To generate text, run

```sh
python3 chat/chat.py --model "$MODEL" --runtime "$RUNTIME" \
  --prompt 'Write a Python function that adds two integers.' --tokens 64
```

The bridge renders one user turn with the bundled template and adds the assistant prefix. For reproducibility the date is omitted by default. To reproduce the same prompt in Transformers, pass `current_date=None` and `add_generation_prompt=True`. Use `--current-date 2026-12-20` for a dated prompt. The template defaults to `xhigh`. Override it with `--reasoning-effort low`, `medium`, `high` or `xhigh`.

Pass extra runtime flags after `--`. The bridge invokes `$RUNTIME --model "$MODEL" --tokens 64` followed by those flags, writes the same prompt line as `--ids-only` on stdin and reads generated decimal IDs from stdout. Runtime logs stay on stderr. Sampling and stopping run in the executable. The bridge preserves raw message markers, including 200007 (end of message), and both terminal IDs 200001 and 200008. It rejects IDs following a terminal. Output is UTF-8 with no added newline. A short token budget can end before a final answer.
