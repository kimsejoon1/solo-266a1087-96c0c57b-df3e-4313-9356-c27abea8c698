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
          "最终输出与不限额单机前向一致、Flask API 与页面资源正常。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(2)
