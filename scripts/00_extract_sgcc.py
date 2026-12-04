"""Rebuild data.csv from the split SGCC archive (data.z01 + data.z02 + data.zip).

The archive in henryRDlab/ElectricityTheftDetection is a split zip that most
unzip tools reject as "overlapped". This joins the parts and inflates the
single entry directly, with a 200 MB size cap.

Usage: python scripts/00_extract_sgcc.py <joined_parts.bin> data/raw/sgcc_data.csv
(see scripts/00_download_sgcc.sh)
"""
import sys, zlib, struct
src, dst, cap = sys.argv[1], sys.argv[2], 200_000_000
data = open(src,'rb').read()
i = data.find(b'PK\x03\x04')
fn_len, ex_len = struct.unpack('<HH', data[i+26:i+30])
start = i + 30 + fn_len + ex_len
d = zlib.decompressobj(-15); n = 0
with open(dst,'wb') as out:
    pos = start
    while pos < len(data) and not d.eof:
        chunk = d.decompress(data[pos:pos+(1<<20)], cap - n + 1); pos += 1<<20
        n += len(chunk); assert n <= cap, "too big"
        out.write(chunk)
        while d.unconsumed_tail:
            chunk = d.decompress(d.unconsumed_tail, cap - n + 1); n += len(chunk); assert n<=cap; out.write(chunk)
print("bytes", n, "eof", d.eof)
