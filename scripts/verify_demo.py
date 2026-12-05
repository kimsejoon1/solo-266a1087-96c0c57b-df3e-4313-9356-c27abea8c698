#!/usr/bin/env python3
"""交付前实测脚本：倾斜派发、副本收益、暂停/恢复一致性、Flask API 全流程。

用法（在项目根目录）：
    python -I scripts/verify_demo.py
或使用带依赖的解释器：
    /tmp/moevenv/bin/python scripts/verify_demo.py

脚本内所有关键结论都带断言；任一不符即以非零码退出。
"""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import moe_engine as M  # noqa: E402

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))


def hr(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def _buffer_rejected(features, bad_limit) -> bool:
    try:
        M.MoEEngine(features, [3, 3, 3], 4, buffer_limit=bad_limit)
    except M.ConfigError:
        return True
    return False


def main() -> int:
    print(f"Python {sys.version.split()[0]} | NumPy {np.__version__}")
    samples = M.build_samples()
    skewed = samples["skewed"]["features"]
    caps = [4, 4, 4]

    # ------------------------------------------------------------------ A
    hr("A. 内置倾斜样例的门控路由（固定门控 / top-2 / 温度 1.6）")
    probe = M.MoEEngine(skewed, caps, 4)
    print(f"样例：{samples['skewed']['name']}（B={probe.b}, d={probe.dim if hasattr(probe, 'dim') else M.D_MODEL}）")
    print(f"top-1 计数 : {probe.top1_counts}  （专家 0 占 "
          f"{probe.top1_counts[0]}/{probe.b} = {probe.top1_counts[0]/probe.b:.0%}）")
    print(f"top-2 pair 负载: {probe.load}  （总任务 {probe.total_tasks}）")
    print("前 6 个位置的 top-2 专家与权重：")
    for i in range(6):
        print(f"  #{i:>2}: E{probe.top2[i,0]}(w={probe.weights[i,0]:.3f}) + "
              f"E{probe.top2[i,1]}(w={probe.weights[i,1]:.3f})")
    check("倾斜样例 top1 集中在专家 0（≥15/24）", probe.top1_counts[0] >= 15,
          f"top1_counts={probe.top1_counts}")
    check("pair 负载最热为专家 0", int(np.argmax(probe.load)) == 0, f"load={probe.load}")
    check("权重每行归一化和为 1", np.allclose(probe.weights.sum(1), 1.0, atol=1e-12))

    # ------------------------------------------------------------------ B
    hr("B. 副本收益对比（同一倾斜批次 / 三卡 cap=[4,4,4] / 无暂停，真实跑专家网络）")
    table = M.evaluate_copy_budgets(skewed, caps)
    base_rounds = table[0]["rounds"]
    print(f"{'份数':>4} {'完成轮数':>8} {'相对C4':>8} {'轮数降幅':>9} {'各卡处理量':>16} {'空闲槽位':>14} {'平均利用率':>10}")
    for row in table:
        avg_util = sum(row["card_utilization"]) / 3
        print(f"{row['total_copies']:>4} {row['rounds']:>8} {row['speedup_vs_c4']:>7.3f}x "
              f"{row['round_reduction_pct']:>8.1f}% {str(row['card_totals']):>16} "
              f"{str(row['unused_slots']):>14} {avg_util:>9.1%}")
        print(f"       驻留: " + " | ".join(
            f"卡{c}: {row['card_experts'][str(c)]}" for c in range(3)))
    r4, r5, r6 = table
    check("C=4 基线为 5 轮（E0 单副本独占卡0形成瓶颈）", r4["rounds"] == 5, f"R={r4['rounds']}")
    check("C=5 降至 4 轮且三卡零空闲", r5["rounds"] == 4 and sum(r5["unused_slots"]) == 0,
          f"R={r5['rounds']}, idle={r5['unused_slots']}")
    check("增加副本后轮数单调不增",
          [r["rounds"] for r in table] == sorted((r["rounds"] for r in table), reverse=True))
    check("三种配置最终输出均与单机参考一致",
          all(r["final_diff"] < 1e-10 for r in table),
          f"diffs={[r['final_diff'] for r in table]}")

    # 均衡样例对照
    bal_table = M.evaluate_copy_budgets(samples["balanced"]["features"], caps)
    print("\n均衡样例对照轮数：" + ", ".join(f"C={r['total_copies']}:{r['rounds']}R" for r in bal_table))

    # ------------------------------------------------------------------ C
    hr("C. 实测暂停恢复：C=4 配置下第 1 轮暂停最热专家所在卡 0")
    baseline = M.MoEEngine(skewed, caps, 4).run_all()
    eng = M.MoEEngine(skewed, caps, 4)
    hot = int(np.argmax(eng.load))
    paused_card = next(c for c in range(3) if hot in eng.card_experts[c])
    print(f"放置方案：{eng.copies}")
    print(f"最热专家 E{hot} 唯一驻留卡 {paused_card}；无暂停基线完成轮数 = {baseline.round_no}")

    r1 = eng.step(paused_card=paused_card)
    print("\n第 1 轮（暂停卡 0）各卡实际处理：")
    for cr in r1["cards"]:
        extra = f" per_expert={cr['per_expert']}" if cr["tasks"] else ""
        print(f"  卡{cr['card']}: processed={cr['processed']}/{cr['cap']} paused={cr['paused']}{extra}")
    check("暂停卡第 1 轮处理量为 0 且无任务执行记录",
          r1["cards"][paused_card]["processed"] == 0 and r1["cards"][paused_card]["tasks"] == [])
    check("其余两张卡第 1 轮照常处理（各 4 对）",
          r1["cards"][1]["processed"] == 4 and r1["cards"][2]["processed"] == 4)
    check("暂停卡队列任务保留（20 个 E0 贡献）", eng.queue_lengths()[paused_card] == eng.load[hot],
          f"remaining={eng.queue_lengths()[paused_card]}")

    print("\n随后正常推进 2 轮（恢复，不暂停）：")
    eng.step()
    eng.step()
    for rr in eng.rounds:
        print(f"  R{rr['round']}: 各卡处理量 = {[c['processed'] for c in rr['cards']]} "
              f"新合成位置 = {rr['newly_completed_tokens']}")

    eng.run_all()
    print("\n暂停-恢复全过程各卡每轮处理量矩阵：")
    for rr in eng.rounds:
        flags = " [PAUSE 卡0]" if rr["paused_card"] is not None else ""
        print(f"  R{rr['round']:>2}: {[c['processed'] for c in rr['cards']]}{flags}")
    print(f"总轮数 = {eng.round_no}（无暂停基线 {baseline.round_no}，暂停一轮后 +1）")
    print(f"各卡累计处理 = {eng.card_totals}（基线 {baseline.card_totals}）")
    print(f"与单机参考最大绝对误差 = {eng.final_diff:.3e}")
    ig = eng.to_dict()["integrity"]
    print(f"贡献完整性 = {ig}")

    check("暂停恢复后整批完成", eng.done)
    check("总轮数恰为基线 +1（暂停损失一轮不可被其他卡补算）",
          eng.round_no == baseline.round_no + 1, f"{eng.round_no} vs {baseline.round_no}")
    check("各卡分工总量与无暂停基线完全一致", eng.card_totals == baseline.card_totals,
          f"{eng.card_totals} vs {baseline.card_totals}")
    check("每项贡献恰好执行一次（48 个唯一任务 id）", ig["all_once"] and ig["unique_executed"] == 48)
    check("暂停恢复后输出与单机前向一致（误差 < 1e-10）", eng.final_diff < 1e-10,
          f"max|Δy|={eng.final_diff:.3e}")

    # 逐 token 比对引擎 Y 与独立参考
    ref_y, _, _, _ = M.reference_forward(eng.x, eng.gate_w, eng.gate_b, eng.expert_params)
    per_tok = np.max(np.abs(eng.y - ref_y), axis=1)
    check("24 个位置逐向量比对全部 < 1e-12", float(per_tok.max()) < 1e-12,
          f"per-token max diff range [{per_tok.min():.2e}, {per_tok.max():.2e}]")

    # 三个暂停按钮分别在迷你样例上验证
    for pc in range(3):
        e = M.MoEEngine(samples["mini"]["features"], [3, 3, 3], 4)
        rr = e.step(paused_card=pc)
        e.run_all()
        ok = rr["cards"][pc]["processed"] == 0 and e.final_diff < 1e-10 and e.to_dict()["integrity"]["all_once"]
        check(f"迷你样例：暂停卡 {pc} 一轮后恢复并一致", ok, f"R={e.round_no}, diff={e.final_diff:.1e}")

    # ------------------------------------------------------------------ D
    hr("D. Flask API 全流程（test_client：建会话→暂停步进→恢复→跑完→核对→重置）")
    import app as flask_app  # noqa: E402

    client = flask_app.app.test_client()
    resp = client.get("/api/meta")
    check("GET /api/meta 200 且含 3 个样例", resp.status_code == 200 and len(resp.get_json()["samples"]) == 3)
    check("GET / 页面 200", client.get("/").status_code == 200)
    check("静态 JS/CSS 可访问",
          client.get("/static/js/app.js").status_code == 200
          and client.get("/static/css/style.css").status_code == 200)

    resp = client.post("/api/sessions", json={
        "features": skewed, "pair_caps": caps, "total_copies": 4})
    check("POST /api/sessions 200", resp.status_code == 200, resp.data.decode()[:200])
    sid = resp.get_json()["state"]["session_id"]

    resp = client.post(f"/api/sessions/{sid}/step", json={"pause_card": 0})
    st = resp.get_json()["state"]
    check("API 暂停步进：R1 卡0=0", resp.status_code == 200
          and st["rounds"][-1]["cards"][0]["processed"] == 0)

    for body in ({"pause_card": None}, {}):
        resp = client.post(f"/api/sessions/{sid}/step", json=body)
        check(f"API 正常步进 body={body} -> 200", resp.status_code == 200)

    resp = client.post(f"/api/sessions/{sid}/run")
    st = resp.get_json()["state"]
    check("API run 至完成", resp.status_code == 200 and st["done"] and st["round_no"] == 6,
          f"rounds={st['round_no']}")

    resp = client.post(f"/api/sessions/{sid}/verify")
    v = resp.get_json()
    check("API /verify 与单机前向一致", resp.status_code == 200 and v["matches"],
          f"max_abs_diff={v['max_abs_diff']:.3e}")

    resp = client.post(f"/api/sessions/{sid}/reset")
    st = resp.get_json()["state"]
    check("API reset 回到第 0 轮且进度清零",
          resp.status_code == 200 and st["round_no"] == 0 and st["integrity"]["executed"] == 0)

    resp = client.post("/api/sessions", json={"features": [[0.1] * 7]})
    check("非法维度返回 400 中文错误", resp.status_code == 400 and "维度" in resp.get_json()["error"])
    resp = client.post("/api/sessions/missing/step", json={})
    check("未知会话返回 404", resp.status_code == 404)

    # ------------------------------------------------------------------ F
    hr("F. 下游背压与按序交付（缓冲上限=2：占位/满额/等待/领取/队首不阻塞）")
    mini = samples["mini"]["features"]
    eng_f = M.MoEEngine(mini, [3, 3, 3], 4, buffer_limit=2)
    check("缓冲上限校验：0/超界/小数均拒绝",
          all(_buffer_rejected(mini, bad) for bad in (0, 9, 2.5)) and
          M.MoEEngine(mini, [3, 3, 3], 4, buffer_limit=1).buffer_limit == 1)

    r1 = eng_f.step()
    print(f"R1 新占位位置={r1['newly_admitted_tokens']} 缓冲={r1['buffer']['used']}/{r1['buffer']['limit']} "
          f"背压跳过槽位={r1['blocked_by_buffer']} 新合成={r1['newly_completed_tokens']}")
    check("首批占位严格为输入前缀 [0,1]", r1["newly_admitted_tokens"] == [0, 1])
    check("首个贡献执行起即占席（缓冲用满 2 席）",
          eng_f.buffer_used() == 2 and eng_f.admitted[:2] == [True, True])

    # 推进到三卡被满额缓冲卡住
    stall_round = None
    for _ in range(20):
        rr = eng_f.step()
        # 每轮每卡不超 cap；占位恒为前缀；占用不超限
        if any(cr["processed"] > cr["cap"] for cr in rr["cards"]):
            break
        if eng_f.admitted != [True] * eng_f.next_admit + [False] * (eng_f.b - eng_f.next_admit):
            break
        if eng_f.buffer_used() > 2:
            break
        if rr["processed"] == 0:
            stall_round = rr
            break
    check("满额后出现整轮空转（三卡等下游领取）", stall_round is not None,
          f"stall at R{stall_round['round'] if stall_round else '-'}")
    check("空转轮标记 stalled_cards 且不执行任何任务",
          stall_round is not None and stall_round["processed"] == 0
          and bool(stall_round["stalled_cards"]))
    executed_snapshot = list(eng_f.executed_ids)
    eng_f.step()
    check("空转不重算已完成贡献（任务 id 序列不变）",
          eng_f.executed_ids[: len(executed_snapshot)] == executed_snapshot)

    # 队首未合成时的 waiting（新会话、未推进即领取）
    eng_wait = M.MoEEngine(mini, [3, 3, 3], 4, buffer_limit=8)
    w = eng_wait.deliver_one()
    check("队首未合成 -> waiting 且状态不变",
          w["status"] == "waiting" and w["position"] == 0 and eng_wait.next_deliver == 0)

    # 完整交付闭环：交替领取/推进，逐向量比对单机参考
    ref_y = eng_f.reference_output()
    delivered_positions: list[int] = []
    for _ in range(200):
        res = eng_f.deliver_one()
        if res["status"] == "exhausted":
            break
        if res["status"] == "waiting":
            while not eng_f.token_done[eng_f.next_deliver] and not eng_f.done:
                if eng_f.step()["processed"] == 0:
                    break
            continue
        delivered_positions.append(res["position"])
        dvec = float(np.max(np.abs(res["vector"] - ref_y[res["position"]])))
        if dvec >= 1e-12:
            check(f"领取位置 #{res['position']} 向量与单机前向一致", False, f"diff={dvec}")
    while not eng_f.done:
        if eng_f.step()["processed"] == 0:
            break
    while True:
        res = eng_f.deliver_one()
        if res["status"] == "exhausted":
            break
        if res["status"] == "waiting":
            while not eng_f.token_done[eng_f.next_deliver] and not eng_f.done:
                if eng_f.step()["processed"] == 0:
                    break
            continue
        delivered_positions.append(res["position"])
    check("8 个位置严格按输入顺序各交付一次",
          delivered_positions == list(range(8)), str(delivered_positions))
    check("交付完成后缓冲全部释放", eng_f.buffer_used() == 0)
    check("交付完整性 all_delivered_once=True",
          eng_f.to_dict()["integrity"]["all_delivered_once"])
    check("背压全程结束后输出仍与单机前向一致（<1e-12）",
          eng_f.done and eng_f.final_diff < 1e-12, f"diff={eng_f.final_diff}")

    # 队首不被挤占：缓冲=1 时，未领走 #0 前任何靠后位置都不能占位
    eng_hol = M.MoEEngine(skewed, [4, 4, 4], 4, buffer_limit=1)
    for _ in range(10):
        rep = eng_hol.step()
        if rep["processed"] == 0:
            break
    hol_ok = eng_hol.admitted[0] and not any(eng_hol.admitted[1:]) and eng_hol.next_admit == 1
    check("缓冲=1：靠后位置无法越过队首占位", hol_ok)
    r = eng_hol.deliver_one()
    if r["status"] == "delivered":
        if not eng_hol.done:
            eng_hol.step()
        check("领走队首后下一个准入位置恰为 #1",
              eng_hol.admitted[1] and eng_hol.next_admit == 2)

    # 暂停卡恢复 + 下游继续领取：靠后位置不卡住队首
    eng_pr = M.MoEEngine(skewed, [3, 3, 3], 4, buffer_limit=4)
    eng_pr.step(paused_card=0)
    order: list[int] = []
    for _ in range(300):
        if not eng_pr.done:
            eng_pr.step()
        res = eng_pr.deliver_one()
        if res["status"] == "delivered":
            order.append(res["position"])
        elif res["status"] == "exhausted":
            break
    while not eng_pr.done:
        if eng_pr.step()["processed"] == 0:
            break
    while True:
        res = eng_pr.deliver_one()
        if res["status"] == "exhausted":
            break
        if res["status"] == "waiting":
            while not eng_pr.token_done[eng_pr.next_deliver] and not eng_pr.done:
                if eng_pr.step()["processed"] == 0:
                    break
            continue
        order.append(res["position"])
    check("暂停恢复+持续领取：24 位置按序交付、无队首阻塞",
          order == list(range(24)) and eng_pr.final_diff < 1e-12,
          f"rounds={eng_pr.round_no}, diff={eng_pr.final_diff}")

    # HTTP 交付端点
    rr = client.post("/api/sessions", json={
        "sample_id": "mini", "pair_caps": [3, 3, 3], "total_copies": 4, "buffer_limit": 2})
    sid_f = rr.get_json()["state"]["session_id"]
    w = client.post(f"/api/sessions/{sid_f}/deliver").get_json()
    check("HTTP 未推进即领取 -> waiting #0", w["status"] == "waiting" and w["position"] == 0)
    bad = client.post("/api/sessions", json={"sample_id": "mini", "buffer_limit": 99})
    check("HTTP 非法缓冲上限 -> 400 中文错误",
          bad.status_code == 400 and "缓冲" in bad.get_json()["error"])

    # ------------------------------------------------------------------ E
    hr("E. 结果汇总")
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    failed = len(CHECKS) - passed
    print(f"检查项：{passed} 通过 / {failed} 失败（共 {len(CHECKS)} 项）")
    if failed:
        for name, ok, detail in CHECKS:
            if not ok:
                print(f"  FAILED: {name} {detail}")
        return 1
    print("\n✅ 全部实测检查通过：倾斜派发可见、副本收益可量化、暂停恢复只补未完成贡献、"
          "下游背压下按序占位/领取且队首不阻塞、每位置恰好交付一次且与单机前向一致、"
          "Flask API 与页面资源正常。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(2)
