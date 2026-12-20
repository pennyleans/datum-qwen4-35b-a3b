# Can a draft speed up Glimmer without changing the answer?

This is an opt-in local test of greedy decoding. Use a 24 GB CUDA card. After the regular text setup, run the following commands in this directory.

```sh
DRAFT="$HOME/glimmer-assistant-int4"
python fetch.py --assistant "$DRAFT"
python draft_layout.py "$DRAFT/model.safetensors" | cmp draft_layout.inc -
ARCH=86 ./build.sh draft
python ask.py --model "$MODEL" --runtime build/draft --assistant "$DRAFT" --verify
python ask.py --model "$MODEL" --runtime build/draft --assistant "$DRAFT" --batch 128
```

The ordinary executable retains its original path. The five-layer assistant reads the target outputs at zero-based layers 1, 13, 25, 37 and 49 for the last 2,048 prompt positions and subsequently for the accepted prefix. The earlier KV image lacks these intermediate activations. Start with a fresh prefill.

The target supplies an anchor. The draft attends to the anchor and 15 masked positions together, including its sliding context. Two-tap convolutions mix the hidden states before and after attention and the feed-forward network. For each of the 16 best candidates per position, the selector combines its logit with a transition score from the selected predecessor. We walk these scores greedily. We preserve the trained packed INT4 codes, use Datum grouped A8 projections for the drafter and round draft K/V values to BF16. Meta specifies W4A16 for the drafter. Proposals and acceptance can differ from another implementation.

Only the target chooses returned tokens. It verifies one block, keeps its matching prefix, emits the target choice at the first disagreement and overwrites rejected positions on the next step. An entirely accepted block earns an additional target choice. The last block is bounded by the remaining context and output budget. Greedy ties go to the lower ID.

## Reproduce the checks

Use the four-row panel from the main README. Keep an independent ordinary control as panel/plain.ids and panel/plain.log. Only the offline checker reads that control.

```sh
sed -n '2p;4p' panel/fixed.ids >panel/both.ids
build/draft "$DRAFT" --paired --model "$MODEL" --ctx 131072 --batch 128 --force --tokens 256 \
    <panel/both.ids >panel/paired.ids 2>panel/paired.log
python verify_draft.py panel/both.ids panel/paired panel/fixed.ids panel/plain
python -m unittest test_verify_draft
```

A timed cold prompt pass includes feature capture. Prefill ends at the first target token. Building the assistant cache counts against assisted decode. Both arms start with the same target state. The test saves the local KV rings and feature window on device. The global prefix is immutable. Two timed assisted decodes surround two timed single-token controls, followed by a separate audit. It recomputes each committed step individually and compares every binary32 logit. Setup, weight loads, state copies and the audit are outside the rates.

The 4K and 128K labels count 3,841 or 130,817 prompt tokens plus 255 decode steps. The forced tail extends beyond the first stop for equal work. Through-stop timing includes the complete final block. Accepted divided by issued counts all 15 proposals per block, including unused positions after rejection. Accepted divided by tried counts only positions reached before stopping or rejecting. Output per round includes corrections and bonus tokens.

## References

We used [Meta's assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928). We checked convolution and selector equations against [vLLM](https://github.com/vllm-project/vllm/blob/dd32042a1eaee37a59056c49033ba84fb7de9552/vllm/model_executor/models/qwen3_dflash2.py) and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/src/models/dflash2.cpp). Download weights directly and review the accompanying license and use policy.
