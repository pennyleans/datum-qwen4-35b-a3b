# How many 18-second ticks fit in 76 seconds?

Four. A fifth tick would come at 90 seconds. We asked for the general Python expression and then evaluated each first answer at one minute plus 16 seconds.

| Answer | Returned expression | Result |
| --- | --- | ---: |
| Datum GT1 Reference | `(n * 60 + 16) // 18` | 4 |
| Surgical 16GB-Fit | `(n * 100 + 16) // 18` | 6 |
| Surgical Max | `(n * 20 + 16) // 18` | 2 |

Run `python3 -I check.py` from the extracted folder with Python 3.10 or newer. Try `python3 -I check.py 0` to see why testing only zero minutes would have missed both mistakes. The script checks the evidence digest, reconstructs the prompt and each answer from a vocabulary excerpt, checks the natural stop, and parses three arithmetic expressions without executing model code. It requires no network or GPU.

We selected this example after scoring 12 short expressions on the same A100 80 GB PCIe. Each system received the same input token IDs, reasoning off, greedy decoding, a 64-token limit, and no speculative draft. All three stopped on their own. Datum passed 12/12, Fit 6/12 and Max 11/12 with the requested syntax. Fit passed 8/12 on mathematics alone. On 16 fresh Python tasks with 512 output tokens, Fit passed 12, GT1 passed 11 and Max passed 10. Results on other hardware and prompts can differ.

The [record](evidence.json) includes the exact input, outputs, settings, file digests, and last prompt logit digests. The clock values include generation only. Runtime and quantization differ. We used the GT1 reference probe at `aa84eaf` with INT8 KV and [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/18e1bd7e513971330432b4d0f5b217cf5237dbc1) with Q8_0 KV for [both Surgical files](https://huggingface.co/foobarbif/Qwen4-35B-A3B-16GB-GGUF). This offline arithmetic check does not run the models, authenticate the publisher, explain the internal cause, or establish a general coding advantage.
