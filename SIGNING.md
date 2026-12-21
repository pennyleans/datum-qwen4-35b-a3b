# Release signing key

Datum GT1 release manifests are signed with OpenSSH (`ssh-keygen -Y sign`), principal `ics-gt1`, namespace `datum-gt1-release-v1`.

| Key | Fingerprint | Status |
| --- | --- | --- |
| Current | `SHA256:iWgyG6eHx9HQNDqgawExBaGpFGBcNDu2NGkZNgDngqs` | Signs GT1 releases from 2026-12-21 |
| Earlier | `SHA256:fSMy7+/vr8NbPcbC/wX89u7joFOYI8yzK51wWIE7Ovk` | Retired. Do not accept signatures made with it. |

Public key:

```
ics-gt1 namespaces="datum-gt1-release-v1" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJ09Bd8AOF2mWvwDa5PnRIkp1qspTfKzQm6MulSBDz+3
```

The model card at https://huggingface.co/i64systems/Datum-GT1-Qwen4-35B-A3B ships an `allowed_signers` file with the same line. This file is the independent copy: compare the two before you trust a download. Instructions are in the card's `VERIFY.md`.
