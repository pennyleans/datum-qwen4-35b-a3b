"""Generate the offset table for the pinned packed Glimmer DFlash-2 assistant."""
from pathlib import Path
import hashlib
import json
import struct
import sys

PIN = '65247c973f2469b9766c89d3792a57f58977aef0231b0509dab86810ba5d962e'


def layout(path):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != PIN:
            raise ValueError('wrong DFlash-2 weights')
        f.seek(0)
        size, = struct.unpack('<Q', f.read(8))
        tensors = json.loads(f.read(size))
    for key, desc in sorted(tensors.items()):
        if key == '__metadata__':
            continue
        a, b = desc['data_offsets']
        shape = desc['shape']
        k = 1
        for dim in shape[1:]:
            k *= dim
        yield f'{{"{key}", 1, {a + size + 8}ULL, {b-a}, {shape[0]}, {k}}},'


if __name__ == '__main__':
    print(*layout(Path(sys.argv[1])), sep='\n')
