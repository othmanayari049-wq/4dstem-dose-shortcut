import json, numpy as np
J = lambda n: json.load(open(f"results/{n}.json")); E = J("exp1_3"); L = []
P = lambda s: (print(s), L.append(s))
for r in (1, 1.1, 1.2, 1.5, 2): a = [e["unseen_lab"] for e in E if e["ratio"] == r]; s = [e["swapped"] for e in E if e["ratio"] == r]; P(f"E1-3 ratio {r}: unseen {np.mean(a):.3f} [{min(a):.3f}, {max(a):.3f}] swapped {np.mean(s):.3f} [{min(s):.3f}, {max(s):.3f}]")
for e in J("exp2b"): P(f"E2b base {e['base']} ratio {e['ratio']}: {np.mean(e['acc']):.3f}" if e["test"] == "level" else f"E2b exceptions {e['k']}: follow {np.mean(e['follow']):.3f} break {np.mean(e['broken']):.3f}")
for f in ("exp4_lr", "exp4_rf", "exp4_cnn"):
    for e in J(f): P(f"E4 {e['model']} | {e['norm']} | {e['mode']}: {np.mean(e['acc']):.3f}" + (f" swapped {np.mean(e['swapped']):.3f}" if e["swapped"] else ""))
X = [J(k) for k in ("exp5_7", "exp5_7_s1", "exp5_7_s2")]; s = X[0]["simple"]["balanced"]; P(f"E5 logistic balanced: {s}")
for k in ("natural", "matched90", "matched1400"): v = [x["CNN"]["balanced"][k] for x in X]; P(f"E5 network balanced {k}: seeds {[round(q, 3) for q in v]} mean {np.mean(v):.3f}")
for N in ("30000", "10000", "3000", "1000", "300", "90"): v = [x["CNN"]["removal"][d][N] for x in X for d in x["CNN"]["removal"] if N in x["CNN"]["removal"][d]]; w = [X[0]["simple"]["removal"][d][N] for d in X[0]["simple"]["removal"] if N in X[0]["simple"]["removal"][d]]; P(f"E5 removal to {N}: network mean {np.mean(v):.3f} min {min(v):.3f}; logistic mean {np.mean(w):.3f} min {min(w):.3f}")
for d in ("Apoferritin", "Zeolite-Beta", "MOSS-6", "Zr-BTB", "MIL-101", "UiO-66"): P(f"E5 recorded {d}: network seeds {[round(x['CNN']['natural'][d], 2) for x in X]} logistic {X[0]['simple']['natural'][d]:.2f}")
Q = J("exp5_7_licornell"); P(f"E5 sensitivity, Li et al. grouped with Cornell: logistic {Q['simple']['balanced']['natural']:.3f} network {Q['CNN']['balanced']['natural']:.3f}")
P(f"E5 dose-only rule balanced {J('repeat')['dose_only']['balanced']:.3f}")
for k in X[0]["real_pair"]["CNN"]: P(f"E7 {k}: network called high-dose {np.mean([x['real_pair']['CNN'][k] for x in X]):.3f} (seeds {[round(float(np.mean(x['real_pair']['CNN'][k])), 2) for x in X]}); logistic {np.mean(X[0]['real_pair']['simple'][k]):.3f}")
Z = J("exp6")
for m in ("simple", "network"):
    for tr in dict.fromkeys(e["train"] for e in Z):
        for te in dict.fromkeys(e["test"] for e in Z): v = [np.mean([e["acc"] for e in Z if (e["model"], e["train"], e["test"], e["direction"]) == (m, tr, te, d)]) for d in "AB"]; P(f"E6 {m} | train {tr} | test {te}: A {v[0]:.3f} B {v[1]:.3f} mean {np.mean(v):.3f}")
L8 = J("exp8_logistic"); N8 = [J(f"exp8_net{s}") for s in (0, 1, 2)]
for nm, S in (("logistic", [L8]), ("network", N8)):
    q = [r for s in S for r in s["8a"]]; u, w, e = ([r[k] for r in q if k in r] for k in ("usual", "swapped", "equal")); P(f"E8a real 1 vs 10 ms, {nm}: usual {np.mean(u):.3f} (min {min(u):.3f}) swapped {np.mean(w):.3f} (max {max(w):.3f}) equal exposure {np.mean(e):.3f} ({min(e):.2f}-{max(e):.2f}) runs {len(u)}")
    for k in ("real 1 ms", "10 ms, 90% removed", "real 10 ms", "ten 1 ms frames added"): v = [r[k] for s in S for r in s["8b"]]; P(f"E8b {nm} | {k} | called 10 ms: {np.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})")
Q9 = J("exp9")
for m in ("logistic", "network"):
    for k in Q9["electrons"]: v = [r["high"][k] for r in Q9["runs"] if r["model"] == m]; P(f"E9 {m} | {k} frames, {Q9['electrons'][k]:.0f} e | called high-dose: {np.mean(v):.3f}")
for nm, v in J("exp9c").items():
    for k, a in v.items(): P(f"E9 control {nm} | {k}: {np.mean(a):.3f}")
for k in ("resnet18", "convnext", "dinov2"): q = J(f"exp10_{k}"); P(f"E10 frozen {q['model']}: tied {np.mean(q['tied']):.3f} swapped {np.mean(q['swapped']):.3f} equal {np.mean(q['equal']):.3f}")
q = J("exp10_finetune"); f = lambda k: [a for r in q if k in r for a in r[k]]; P(f"E10 ResNet-18 end to end: tied {np.mean(f('tied')):.3f} (min {min(f('tied')):.3f}) swapped {np.mean(f('swapped')):.3f} (max {max(f('swapped')):.3f}) equal {np.mean(f('equal')):.3f}; {len(q)} splits x unseen group")
V = [J(f"exp5_7_epfl_s{s}") for s in (0, 1, 2)]; P(f"E11 EPFL + Berkeley + Julich as one group: logistic {V[0]['simple']['balanced']['natural']:.3f} network seeds {[round(x['CNN']['balanced']['natural'], 3) for x in V]}; removal to 1000 called sensitive: {np.mean([x['CNN']['removal'][d]['1000'] for x in V for d in x['CNN']['removal']]):.3f}")
Q12 = J("exp12_on")   # positions on the specimen only (exp 12d)
for part in "ab":
    for m in ("logistic", "network"):
        for k in Q12["counts"]:
            v = [r["share"][k] for r in Q12[part] if r["model"] == m and k in r["share"]]; P(f"E12{part} {m} | {k} frames, {Q12['counts'][k]:.0f} counts | called {'high-dose class' if part == 'a' else 'beam-sensitive'}: {np.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})")
open("results/SUMMARY.txt", "w").write("\n".join(L) + "\n")
