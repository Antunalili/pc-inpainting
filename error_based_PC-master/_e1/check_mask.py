"""Verify the hard constraints on the fixed sparse mask (brief section 3)."""
import numpy as np

import sparse_grow as S

masks = S.make_mask()
m1, m2, m3, m4 = masks

print("=== edge budget ===")
b = S.edge_budget(masks)
print("per layer:", b["per_layer"], "total:", b["total"],
      "density: %.2f%%" % (100 * b["density"]))

print("\n=== shape / convention ===")
print("shapes:", [m.shape for m in masks], "([out, in])")

print("\n=== W1: every INPUT (784) has >=1 out-edge ===")
outdeg_in = m1.sum(0)
print("min out-edges per input:", int(outdeg_in.min()),
      "| inputs with 0:", int((outdeg_in == 0).sum()),
      "| mean:", round(float(outdeg_in.mean()), 2))

print("\n=== W1: every hidden unit (16) has >=1 in-edge ===")
print("min in-edges per hidden:", int(m1.sum(1).min()),
      "| units with 0:", int((m1.sum(1) == 0).sum()))

print("\n=== W2/W3: every unit has >=1 in AND >=1 out ===")
for name, m in (("W2", m2), ("W3", m3)):
    print(name, "indeg min", int(m.sum(1).min()), "outdeg min",
          int(m.sum(0).min()), "| edges", int(m.sum()))

print("\n=== W4: every OUTPUT (10) has >=1 in-edge ===")
print("min in per output:", int(m4.sum(1).min()),
      "| outputs with 0:", int((m4.sum(1) == 0).sum()))

print("\n=== every hidden unit has >=1 out-edge somewhere (W2|W4) ===")
ok = (m2.sum(0) > 0) | (m3.sum(0) > 0) | (m4.sum(0) > 0)
print("units with no out-edge at all:", int((~ok).sum()))

print("\n=== connectivity: is every input reachable to the head? ===")
# layer 0: 784 -> 16, layer 1: 16 -> 16, layer 2: 16 -> 16, layer 3: 16 -> 10
reach = np.zeros(16, bool)
for j in range(16):                       # hidden layer 1 units reachable?
    reach[j] = m1[j].any()
for _ in range(2):
    nxt = np.zeros(16, bool)
    for j in range(16):
        nxt[j] = (reach & (masks[1 if _ == 0 else 2][j])).any()
    reach = nxt
to_head = np.zeros(10, bool)
for o in range(10):
    to_head[o] = (reach & m4[o]).any()
print("hidden units reaching head:", int(reach.sum()), "/16")
print("outputs receiving signal:", int(to_head.sum()), "/10")

print("\n=== determinism (same seed -> identical mask) ===")
again = S.make_mask()
print("identical:", all(np.array_equal(a, b_) for a, b_ in zip(masks, again)))
