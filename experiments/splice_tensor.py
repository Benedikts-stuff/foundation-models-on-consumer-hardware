#!/usr/bin/env python3
"""Copy a GGUF and replace selected tensors with the same-named tensors of a donor GGUF (same shape, any type).
Used for the knapsack test: UD-Q5_K_M with output.weight taken from our Q8_0 build (E0: the output head is the most
sensitive tensor family per GiB). Metadata and every other tensor are copied byte for byte. Writes .tmp, then renames.
  splice_tensor.py BASE.gguf DONOR.gguf OUT.gguf name [name ...]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "llama.cpp", "gguf-py"))
import gguf

base_path, donor_path, out_path, *names = sys.argv[1:]
base, donor = gguf.GGUFReader(base_path), gguf.GGUFReader(donor_path)
dt = {t.name: t for t in donor.tensors}
for n in names:
    b = next(t for t in base.tensors if t.name == n)
    assert n in dt and list(dt[n].shape) == list(b.shape), (n, b.shape, dt.get(n) and dt[n].shape)
    print(f"{n}: {b.tensor_type.name} {b.n_bytes/1e6:.1f} MB -> {dt[n].tensor_type.name} {dt[n].n_bytes/1e6:.1f} MB")
tensors = [dt[t.name] if t.name in names else t for t in base.tensors]

arch = bytes(base.fields["general.architecture"].parts[-1]).decode()
w = gguf.GGUFWriter(out_path + ".tmp", arch=arch, endianess=base.endianess)
for f in base.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
for t in tensors:
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in tensors:
    w.write_tensor_data(t.data, tensor_endianess=base.endianess)
w.close()
os.replace(out_path + ".tmp", out_path)
print(f"wrote {out_path}: {os.path.getsize(out_path)/1e9:.3f} GB (base {os.path.getsize(base_path)/1e9:.3f} GB)")
