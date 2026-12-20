#!/bin/bash
# CPU-only runner smoke test. Replace every probe and the device query with local fixtures.
set -euo pipefail
cd "$1"
sha256sum -c SHA256SUMS
root=$(mktemp -d "$PWD/test.XXXXXX")
tar xzf cpconfirm.tgz -C "$root"
cd "$root/cpconfirm"
sha256sum --quiet -c manifest
printf 'test model\n' > ../base.dpf
printf 'test table\n' > ../table.dpf
(cd .. && sha256sum base.dpf > cpconfirm/base.sha && sha256sum table.dpf > cpconfirm/table.sha)
cat > ../nvidia-smi <<'MOCK'
#!/bin/bash
case "$1" in
--query-gpu=name,*) echo 'name, driver_version, memory.total [MiB], memory.free [MiB]'
                    echo 'NVIDIA GeForce RTX 4060 Ti, 595.84, 16380 MiB, 15948 MiB';;
--query-gpu=uuid) echo "GPU-12345678-0000-0000-0000-12345678901$GPU_LAST";;
--query-gpu=memory.used,*) for _ in {1..20}; do echo '13774, 2176'; done;;
*) exit 2;;
esac
MOCK
chmod +x ../nvidia-smi
export PATH="$root:/usr/bin:/bin" GPU_LAST=2
for arm in base cp{1,2,3,4,5,6,12}; do
cat > "$arm" <<'MOCK'
#!/bin/bash
set -eu
test "$*" = "ptx/df_fwd.ptx 8 65536 128 248046 248044 0 base.dpf table.dpf" || {
    test "$0 $*" = "./base ptx8/df_fwd.ptx 8 65536 128 248046 248044 0 base.dpf table.dpf"
}
cmp - w65536.ids
if test "$0" != ./base; then
    echo 'GT1 placement original=12960399360 physical=10738532352 pinned=4429856768 metadata=330880' >&2
fi
echo 'device NVIDIA GeForce RTX 4060 Ti, queued 0' >&2
echo 'prefill: 65281 positions, up to 128 in a pass' >&2
echo 'launches per step 812.0; 255 of 255 steps ran as one recorded graph' >&2
case "$0" in ./base) t=80;; ./cp4) t=83;; *) t=85;; esac
sed -E "s/\"prefill_s\":[^,]+/\"prefill_s\":$t/" reference.jsonl
MOCK
done
sha256sum base base.sha table.sha execute run review.py reference.jsonl w65536.ids cp{1,2,3,4,5,6,12} ptx{,8}/* > manifest
bash run screen > ../screen.log
grep '"selected": "cp4"' screen/report.json
if bash run paired cp3 2> ../bad; then exit 1; fi
grep 'use the selected candidate' ../bad
if GPU_LAST=1 bash run paired cp4 > ../different 2>&1; then exit 1; fi
grep 'different GPU' ../different
mv paired ../different-gpu
printf 'changed\n' >> ../table.dpf
if bash run paired cp4 > ../changed 2>&1; then exit 1; fi
grep 'incomplete paired' ../changed
mv paired ../changed-table
printf 'test table\n' > ../table.dpf
bash run paired cp4 > ../paired.log
(cd paired && sha256sum --quiet -c SHA256SUMS)
python3 -IB -c 'import json; r=json.load(open("paired/report.json")); assert r["median_paired_ratio"]["prefill"] == 80/83 and r["exact_matches"] == 8'
if grep -r -F 'GPU-12345678' screen/results paired/results ../{screen.log,paired.log,different}; then exit 1; fi
if bash run screen > ../repeat 2>&1; then exit 1; fi
echo "PASS in $root"
