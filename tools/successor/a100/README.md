# Can we repeat the A100 checks?

Run the offline checker on the private evidence directory using Python 3.10 or newer.

```sh
python3 -IB replay.py PATH_TO_RESULTS --complete > audit.json
python3 -B -m unittest test_replay
python3 -IB ticks/check.py
```

The [timer example](ticks/README.md) uses the saved first answers. It is checkable without GPU inference. The expression was chosen retrospectively. Report the fresh Python panel with it.

## What the replay check covers

The inputs use little-endian 32-bit token IDs. We check their digests against the frozen manifest, recompute each prompt digest, verify output lengths and stops, then compare answer IDs, hit counts, loss sums and the digest of the last prompt logit vector. A changed token reports its zero-based offset. The checker excludes elapsed times from match decisions. It reports incomplete sets unless all primary rows were supplied. A match on a forced continuation says nothing about how useful it was. Use the executable tests for that.

The delivery contains no signing key. A local digest check is evidence of consistency within the recorded run. It cannot authenticate who ran a probe.

## Conditions

* The Oklahoma A100 80 GB PCIe ran one inference job at a time. Other activity included staging files and low-priority compilation. We used GT1's two original files with INT8 cache. The resident arm is `base`, the original joint placement is `tier`, and `cp2` and `cp4` only change the size of the copy grid. Each host executable has its own digest. These controls keep the table on the CPU. A placement trial can save device memory while consuming more pinned host memory.
* `wN` uses one cold sequence. `pN-0` includes a separate 2,048-token warmup before the measured input. The last 256 choices use 255 decode steps. At 128K the input is 130,817 tokens. Load time is outside the phase timers. Peak GPU memory is the highest device-wide sample at 50 ms intervals. Host memory is the process high-water mark and can include mapped pages.
* The historical GeForce timetables and the Pennsylvania confirmation are separate experiments. Compare identical prompt digests only. The physical speed decision requires three measured pairs after a warmup at the same batch on the same device. A speed reading from a different GPU cannot change that decision.
* Python scoring uses one greedy answer per task, preceded by a distinct warmup. We use a frozen question list, code extraction and CPython WASI with separate fuel and memory limits. The historical HumanEval split runs its embedded base tests. No Plus result follows from that split. The 2,048-token rerun of the 16 new tasks is a separate diagnostic. The hard gauntlet uses the publisher's requests with a separate WASI timeout policy and ordinary decoding.

## Physical checks

The Pennsylvania screen ran first. The predeclared fastest prefill choice, cp4, then faced a separate warmup pair and three measured pairs in alternating order. Subsequent cards retain cp4 without a screen and use matching batches of 64, as in the earlier reference tests. Fetch verifies model digests before a run in an empty directory. In the replication payload, weights.log repeats the expected values. Require an independent rehash of the resident files after timing in observed.sha. The full result check enforces it. A failed allocation stays in the record even when a separate machine has enough available memory.

```sh
python3 -B check_pa.py PA_RESULTS STUDY VOCAB
python3 -B replicate_check.py CARD_RESULTS 5060 STUDY VOCAB
python3 -B replicate_check.py CARD_RESULTS 5070 STUDY VOCAB
python3 -B metal64.py A100_RESULTS ARCHIVED_GEFORCE_ROOT
```

The six-way comparison covers five devices. The two A100 arms share one GPU. All three historical GeForce runs used the original joint implementation at batch 256. None was a cp4 test. The active answer ends at choice 31, including stop. The remaining 225 choices are forced. Keep the 128K Mac experiment separate.
