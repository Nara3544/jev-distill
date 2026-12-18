"""Offline, paired MLX benchmark. Direct calls, no network or HTTP."""
import json
import os
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "scripts"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from jevdistill.h2o_student import H2OStudent
from jevdistill.h2o_eval import pct
from jevdistill.memory import FootprintMeter
from eval_h2o_student import ja_rows


def main():
    st = H2OStudent()
    images = [json.loads(line) for line in (root / "data" / "screens-v3" / "eval.jsonl").read_text().splitlines()][:10]
    out = {}
    for kind, rows in (("text", ja_rows()[:10]), ("single", images), ("repeat", images[:1]*10)):
        st.configure_cache(2, 32 << 20)
        results = {False: [], True: []}
        for i, row in enumerate([rows[-1], *rows]):
            for on in (bool(i%2), not bool(i%2)):
                st.cache_labels = on and kind != "repeat"
                meter = FootprintMeter().start()
                start = time.perf_counter()
                prep = st.prepare(row)
                t = time.perf_counter()
                pred = st.predict(prep, use_vision_cache=on and kind=="repeat")
                end = time.perf_counter()
                mem = meter.stop()
                if i:
                    results[on].append(dict(p=pred, order=prep["perm"], ms=(end-start)*1000,
                                            prepare_ms=(t-start)*1000, gb=mem["phys_footprint_peak_gb"]))
        a,b=results.values()
        delta=max(abs(x-y) for u,v in zip(a,b) for x,y in zip(u["p"],v["p"],strict=True))
        assert all(u["order"]==v["order"] and u["p"]==v["p"] for u,v in zip(a,b))
        out[kind]=dict(max_diff=delta)
        for on, rr in results.items():
            times=[r["ms"] for r in rr]
            out[kind][str(on)]=dict(p50=pct(times,.5),p95=pct(times,.95),gb=max(r["gb"] for r in rr))
        # Separate synchronized diagnostic pass. Never charge syncs to A/B times.
        stamps = [("start",time.perf_counter())]
        st.profile = lambda stage: stamps.append((stage,time.perf_counter()))
        prep = st.prepare(rows[0])
        st._mark("processor")
        st.predict(prep)
        st._mark("readout")
        st.profile = None
        out[kind]["profile_ms"] = {b:(t-s)*1000 for (_,s),(b,t) in zip(stamps,stamps[1:])}
        print(kind,out[kind],flush=True)
    (root / "results" / "cache_ab.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
