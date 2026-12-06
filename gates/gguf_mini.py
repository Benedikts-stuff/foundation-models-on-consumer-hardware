# minimal GGUF reader (no numpy): metadata + tensor infos with byte sizes
import struct, sys, importlib.util, json, re, collections
spec = importlib.util.spec_from_file_location("gguf_constants", sys.argv[1]); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
QS = C.GGML_QUANT_SIZES  # type -> (block_size, type_size)
def rd(f, fmt): return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
def rstr(f): n = rd(f, "<Q"); return f.read(n).decode("utf-8", "replace")
def rval(f, t):
    m = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}
    if t in m: return rd(f, m[t])
    if t == 8: return rstr(f)
    if t == 9:
        et = rd(f, "<I"); n = rd(f, "<Q"); return [rval(f, et) for _ in range(n)]
    raise ValueError(t)
def read(path, want_meta=True):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"; ver = rd(f, "<I"); nt = rd(f, "<Q"); nkv = rd(f, "<Q")
        meta = {}
        for _ in range(nkv):
            k = rstr(f); t = rd(f, "<I"); v = rval(f, t)
            meta[k] = v
        tensors = []
        for _ in range(nt):
            name = rstr(f); nd = rd(f, "<I"); dims = [rd(f, "<Q") for _ in range(nd)]; ty = rd(f, "<I"); off = rd(f, "<Q")
            bs, ts = QS[C.GGMLQuantizationType(ty)]
            n = 1
            for d in dims: n *= d
            tensors.append((name, dims, C.GGMLQuantizationType(ty).name, n // bs * ts))
    return meta, tensors
if __name__ == "__main__":
    meta, tensors = read(sys.argv[2])
    out = {"meta": {k: (v if not isinstance(v, list) or len(v) < 20 else f"<list {len(v)}>") for k, v in meta.items()}, "tensors": tensors}
    json.dump(out, open(sys.argv[3], "w"))
    print("tensors", len(tensors), "meta keys", len(meta))
