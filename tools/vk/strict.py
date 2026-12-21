"""Turn explicit GLSL fma calls into OpFmaKHR and require binary32 controls."""
import re
import sys

asm = sys.stdin.read()
entry = re.findall(r'OpEntryPoint GLCompute (%\S+)', asm)
imports = re.findall(r'(%\S+) = OpExtInstImport "GLSL.std.450"', asm)
if len(entry) != 1 or len(imports) != 1:
    sys.exit("expected one compute entry and GLSL.std.450")
asm, count = re.subn(r'OpExtInst %float ' + re.escape(imports[0]) + r' Fma ',
                     "OpFmaKHR %float ", asm)
if not count:
    sys.exit("missing explicit fma")
caps = """OpCapability FMAKHR
OpCapability SignedZeroInfNanPreserve
OpCapability RoundingModeRTE
OpExtension "SPV_KHR_fma"
"""
pos = asm.rindex("OpCapability")
pos = asm.index("\n", pos) + 1
asm = asm[:pos] + caps + asm[pos:]
pos = asm.index("\n", asm.rindex("OpExecutionMode")) + 1
modes = "".join(f"OpExecutionMode {entry[0]} {mode} 32\n"
                for mode in ("SignedZeroInfNanPreserve", "RoundingModeRTE"))
asm = asm[:pos] + modes + asm[pos:]
for name in re.findall(r'(%\S+) = OpF(?:Add|Mul) %float ', asm):
    if f"OpDecorate {name} NoContraction" not in asm:
        sys.exit(f"unguarded float operation {name}")
sys.stdout.write(asm)
