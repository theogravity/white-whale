#!/usr/bin/env python3
"""Build a decode expert-balance plan (WW_BALANCE_PLAN) from WW_EXPERT_STATS counts.

usage: make_balance_plan.py <expert-stats.json> --cold <cold plan> [--gib-per-device G] [--per-layer N]
                            [--out plans/balance.json]
       make_balance_plan.py <stats.json>... --prompt-owner-share S --cold <cold plan> [--slack N] [--gib-per-device G]
                            [--per-layer N] [--out ...]
       make_balance_plan.py --synthetic N --cold <cold plan> [--out ...]

A replica keeps a hot expert on both GPUs so WW_EXPERT_BALANCE can place it on the lighter GPU per decode pass
(docs/notes/expert-balance-2026-12-12.md). The hot set is split by expert parity: layers 0-19 keep even experts on
device 0 and odd ones on device 1, layers 20-39 the reverse, so a replica of (layer, expert) costs one slot
(--slot-mib, 12.68 MiB) on the device the parity rule does not give it.

Stats mode ranks every hot (layer, expert) by its decode routing count and takes the most-routed ones while their
replica device has budget left (--gib-per-device each) and the layer has fewer than --per-layer replicas. Cold-plan
experts are never chosen (they are not pinned). It prints the decode routing share the replicas cover: the routes a
balanced pass may move. The note's trace model (session O, planning C1 T = 1) prices a movable job share f at
-0.11 / -0.20 / -0.34 / -0.42 ms per traced step for f = 0.05 / 0.10 / 0.20 / 0.30; the kill rule of the plan is a
covered share under 0.10 at the budget production can spare.

Prompt owner share mode (WW_PROMPT_OWNER_SHARE, docs/notes/collect-wait-2026-12-19.md): per layer, the hot experts
of the peer's parity (odd) with the most prompt routes (each stats file's "prompt" counts normalised to its total,
then summed), until the layer owner's expected prompt row share reaches S, then --slack more (other texts route
differently; the engine places replicas per layer from the actual rows). Their replicas sit on the layer owner.
Bounded by --per-layer and --gib-per-device. Prints the expected owner share per layer before and after.

Synthetic mode (for the GPU identity test, no stats needed): the N lowest-numbered hot experts of each layer.
"""
import argparse
import json
import sys

LAYERS, EXPERTS = 40, 384


def replica_device(layer: int, expert: int) -> int:
    """The device a replica of (layer, expert) occupies: the one the parity rule (WW_OWNER_DIV=2) does not give it."""
    owner = 0 if layer < 20 else 1
    return 1 - owner if expert % 2 == 0 else owner


def cold_set(plan: dict) -> set:
    return {(int(l), e) for l, ids in plan.get("cold", {}).items() for e in ids}


def from_stats(stats: dict, cold: set, gib_per_device: float, per_layer: int, slot_mib: float) -> tuple:
    if stats.get("layers") != LAYERS or stats.get("experts") != EXPERTS:
        raise ValueError(f"stats shape {stats.get('layers')} x {stats.get('experts')}, want {LAYERS} x {EXPERTS}")
    decode = stats["decode"]
    budget = [int(gib_per_device * 1024 / slot_mib)] * 2
    ranked = sorted(((decode[l][e], l, e) for l in range(LAYERS) for e in range(EXPERTS)
                     if (l, e) not in cold and decode[l][e] > 0), key=lambda x: (-x[0], x[1], x[2]))
    chosen, per = {}, [0] * LAYERS
    for count, l, e in ranked:
        d = replica_device(l, e)
        if budget[d] == 0 or per[l] >= per_layer:
            continue
        budget[d] -= 1
        per[l] += 1
        chosen.setdefault(l, []).append(e)
    total = sum(sum(row) for row in decode)
    covered = sum(decode[l][e] for l, ids in chosen.items() for e in ids)
    devices = [sum(1 for l, ids in chosen.items() for e in ids if replica_device(l, e) == d) for d in (0, 1)]
    summary = {"replicas": sum(per), "replicas_dev0": devices[0], "replicas_dev1": devices[1],
               "gib_dev0": round(devices[0] * slot_mib / 1024, 2), "gib_dev1": round(devices[1] * slot_mib / 1024, 2),
               "decode_routes": total, "covered_routes": covered,
               "covered_share": round(covered / total, 4) if total else 0.0}
    return chosen, summary


def prompt_weights(stats_list: list) -> list:
    """Each file's prompt counts normalised to its total, summed: [layer][expert]."""
    weights = [[0.0] * EXPERTS for _ in range(LAYERS)]
    for stats in stats_list:
        if stats.get("layers") != LAYERS or stats.get("experts") != EXPERTS:
            raise ValueError(f"stats shape {stats.get('layers')} x {stats.get('experts')}, want {LAYERS} x {EXPERTS}")
        prompt = stats["prompt"]
        total = sum(sum(row) for row in prompt)
        if total <= 0:
            raise ValueError("a stats file has no prompt routes")
        for l in range(LAYERS):
            for e in range(EXPERTS):
                weights[l][e] += prompt[l][e] / total
    return weights


def owner_side(layer: int, expert: int) -> bool:
    """The layer owner computes the even experts (WW_OWNER_DIV=2): its replicas are of the odd ones."""
    return expert % 2 == 0


def from_prompt_share(stats_list: list, cold: set, share: float, slack: int, gib_per_device: float, per_layer: int,
                      slot_mib: float) -> tuple:
    weights = prompt_weights(stats_list)
    budget = [int(gib_per_device * 1024 / slot_mib)] * 2
    chosen, before, after = {}, [], []
    for l in range(LAYERS):
        total = sum(weights[l])
        if total <= 0:
            continue
        own = sum(weights[l][e] for e in range(EXPERTS) if owner_side(l, e))
        before.append(own / total)
        ranked = sorted(((weights[l][e], e) for e in range(EXPERTS)
                         if not owner_side(l, e) and (l, e) not in cold and weights[l][e] > 0),
                        key=lambda x: (-x[0], x[1]))
        extra = slack
        for w, e in ranked:
            if len(chosen.get(l, [])) >= per_layer:
                break
            if own / total >= share:
                if extra == 0:
                    break
                extra -= 1
            d = replica_device(l, e)
            if budget[d] == 0:
                break
            budget[d] -= 1
            chosen.setdefault(l, []).append(e)
            own += w
        after.append(min(own / total, 1.0))
    devices = [sum(1 for l, ids in chosen.items() for e in ids if replica_device(l, e) == d) for d in (0, 1)]

    def spread(v: list) -> list:
        v = sorted(v)
        return [round(v[0], 3), round(v[len(v) // 2], 3), round(v[-1], 3)] if v else []

    summary = {"replicas": sum(len(v) for v in chosen.values()), "replicas_dev0": devices[0],
               "replicas_dev1": devices[1], "gib_dev0": round(devices[0] * slot_mib / 1024, 2),
               "gib_dev1": round(devices[1] * slot_mib / 1024, 2), "prompt_owner_share": share,
               "owner_share_parity_min_med_max": spread(before),
               "owner_share_reachable_min_med_max": spread(after)}
    return chosen, summary


def synthetic(cold: set, n: int) -> tuple:
    chosen = {}
    for l in range(LAYERS):
        ids = [e for e in range(EXPERTS) if (l, e) not in cold][:n]
        if ids:
            chosen[l] = ids
    count = sum(len(v) for v in chosen.values())
    return chosen, {"replicas": count, "synthetic": n}


def plan_json(chosen: dict, source: str, summary: dict) -> dict:
    return {"source": source, "summary": summary,
            "replicate": {str(l): sorted(ids) for l, ids in sorted(chosen.items())}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stats", nargs="*", help="WW_EXPERT_STATS file (several with --prompt-owner-share)")
    ap.add_argument("--prompt-owner-share", type=float, help="replicas for WW_PROMPT_OWNER_SHARE (0.30-0.70)")
    ap.add_argument("--slack", type=int, default=2, help="replicas per layer beyond the share (--prompt-owner-share)")
    ap.add_argument("--cold", required=True, help="the cold plan the engine boots with (WW_COLD_PLAN)")
    ap.add_argument("--gib-per-device", type=float, default=1.0)
    ap.add_argument("--per-layer", type=int, default=16, help="replicas per layer at most")
    ap.add_argument("--slot-mib", type=float, default=12.68, help="one full expert slot")
    ap.add_argument("--synthetic", type=int, help="N lowest-numbered hot experts per layer (identity test)")
    ap.add_argument("--out", default="plans/balance.json")
    a = ap.parse_args(argv)
    cold = cold_set(json.load(open(a.cold)))
    if a.synthetic is not None:
        if a.synthetic <= 0:
            ap.error("--synthetic needs N > 0")
        chosen, summary = synthetic(cold, a.synthetic)
        source = f"synthetic: {a.synthetic} lowest-numbered hot experts per layer (cold plan {a.cold})"
    elif a.prompt_owner_share is not None:
        if not a.stats:
            ap.error("--prompt-owner-share needs at least one stats file")
        if not 0.30 <= a.prompt_owner_share <= 0.70 or a.slack < 0:
            ap.error("--prompt-owner-share must be in 0.30..0.70 and --slack >= 0")
        chosen, summary = from_prompt_share([json.load(open(f)) for f in a.stats], cold, a.prompt_owner_share,
                                            a.slack, a.gib_per_device, a.per_layer, a.slot_mib)
        source = (f"{', '.join(a.stats)}: prompt owner share {a.prompt_owner_share}, most prompt-routed odd hot "
                  f"experts per layer + {a.slack} slack, {a.gib_per_device} GiB per device, at most {a.per_layer} "
                  f"per layer (cold plan {a.cold})")
    elif len(a.stats) == 1:
        chosen, summary = from_stats(json.load(open(a.stats[0])), cold, a.gib_per_device, a.per_layer, a.slot_mib)
        source = (f"{a.stats[0]}: most-routed hot experts, {a.gib_per_device} GiB per device, at most {a.per_layer} "
                  f"per layer (cold plan {a.cold})")
    elif a.stats:
        ap.error("the decode balance mode takes one stats file")
    else:
        ap.error("give a stats file or --synthetic N")
    if not chosen:
        print("no expert qualifies (empty stats or budget)", file=sys.stderr)
        return 1
    json.dump(plan_json(chosen, source, summary), open(a.out, "w"))
    print(f"{summary['replicas']} replicas -> {a.out}: " + ", ".join(f"{k} {v}" for k, v in summary.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
