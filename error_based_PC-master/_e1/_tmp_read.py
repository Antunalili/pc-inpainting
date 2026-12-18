import json
d = json.load(open("results_struct/A_seed2.json"))
for h in d["hist"]:
    print("r%02d R2_before=%.4f edges=%s -%d +%d R2_after=%.4f prot=%.3f tie=%s" % (
        h["round"], h["test_r2_before_ops"], h["edges"], h["deleted"], h["sprouted"],
        h.get("test_r2_after_ops", float("nan")),
        sum(h["protected_frac"])/2 if "protected_frac" in h else float("nan"),
        h.get("hungry_tie_fix")))
