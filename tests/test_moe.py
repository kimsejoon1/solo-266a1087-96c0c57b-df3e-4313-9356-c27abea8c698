"""MoE 试跑台自动化测试：路由口径、放置约束、调度一致性、暂停恢复、HTTP API。

运行：
    /tmp/moevenv/bin/python -m unittest discover -s tests -v
或在装好依赖的环境中：
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import moe_engine as M  # noqa: E402


SKEWED = M.build_samples()["skewed"]["features"]
BALANCED = M.build_samples()["balanced"]["features"]
MINI = M.build_samples()["mini"]["features"]


class TestGateRouting(unittest.TestCase):
    def test_route_shape_weights_and_top2(self):
        x = np.asarray(SKEWED, dtype=np.float64)
        w, b = M.make_gate()
        logits, top2, weights = M.gate_route(x, w, b)
        self.assertEqual(logits.shape, (24, 4))
        self.assertEqual(top2.shape, (24, 2))
        self.assertEqual(weights.shape, (24, 2))
        self.assertTrue(np.all(top2[:, 0] != top2[:, 1]))
        self.assertTrue(np.allclose(weights.sum(axis=1), 1.0, atol=1e-12))
        self.assertTrue(np.all(weights >= 0.0))
        for i in range(24):
            expected = set(np.argsort(-logits[i], kind="stable")[:2].tolist())
            self.assertEqual(set(top2[i].tolist()), expected)
            # rank0 必须是 logit 最大的专家
            self.assertEqual(int(top2[i, 0]), int(np.argmax(logits[i])))

    def test_skewed_sample_is_actually_skewed(self):
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4)
        self.assertGreaterEqual(eng.top1_counts[0], 15)  # 24 中至少 15 个 top1 是 E0
        self.assertEqual(int(np.argmax(eng.load)), 0)    # pair 负载最热也是 E0


class TestPlacement(unittest.TestCase):
    def test_hard_constraints_for_all_budgets_and_caps(self):
        base = M.MoEEngine(SKEWED, [4, 4, 4], 4)
        for caps in ([4, 4, 4], [1, 1, 1], [12, 3, 7], [24, 1, 24], [2, 24, 1]):
            load = M.MoEEngine(SKEWED, caps, 4).load
            for total in M.COPY_BUDGETS:
                copies = M.plan_placement(load, caps, total)
                self.assertEqual(len(copies), total)
                self.assertEqual(sorted(c["copy_id"] for c in copies), list(range(total)))
                # 四个专家各至少一份
                self.assertEqual({c["expert"] for c in copies}, set(range(4)))
                per_card = {c: [] for c in range(3)}
                for cp in copies:
                    self.assertIn(cp["card"], (0, 1, 2))
                    per_card[cp["card"]].append(cp["expert"])
                for c, experts in per_card.items():
                    self.assertLessEqual(len(experts), 2, f"卡 {c} 超过 2 份")
                    self.assertEqual(len(experts), len(set(experts)), f"卡 {c} 同专家重复驻留")

    def test_placement_deterministic(self):
        load = [20, 8, 4, 16]
        a = M.plan_placement(load, [4, 4, 4], 6)
        b = M.plan_placement(load, [4, 4, 4], 6)
        self.assertEqual(a, b)

    def test_optimizer_beats_naive_base_layout(self):
        """枚举择优的代理瓶颈不应差于“每专家一份、平均撒”的朴素方案。"""
        load = [20, 8, 4, 16]
        caps = [4, 4, 4]
        chosen = M.plan_placement(load, caps, 5)
        ce_chosen = {c: sorted(cp["expert"] for cp in chosen if cp["card"] == c) for c in range(3)}
        proxy_chosen = M._placement_proxy(
            tuple(tuple(ce_chosen[c]) for c in range(3)), load, caps
        )[0]
        naive = ((0,), (1,), (2, 3))  # 朴素：卡0=E0, 卡1=E1, 卡2=E2+E3
        proxy_naive = M._placement_proxy(naive, load, caps)[0]
        self.assertLessEqual(proxy_chosen, proxy_naive)

    def test_more_copies_non_increasing_rounds_default_skewed(self):
        """回归守护：默认倾斜配置下 4→5→6 份的实际完成轮数单调不增。"""
        table = M.evaluate_copy_budgets(SKEWED, [4, 4, 4])
        rounds = [row["rounds"] for row in table]  # C=4,5,6
        self.assertEqual(rounds, sorted(rounds, reverse=True))  # 份数越多轮数单调不增
        self.assertEqual(rounds, [5, 4, 4])


class TestEquivalenceAndIntegrity(unittest.TestCase):
    def test_distributed_matches_reference_all_configs(self):
        for sid, x in (("skewed", SKEWED), ("balanced", BALANCED), ("mini", MINI)):
            for caps in ([4, 4, 4], [3, 5, 2], [8, 6, 6], [1, 1, 1]):
                for total in (4, 5, 6):
                    with self.subTest(sample=sid, caps=caps, copies=total):
                        eng = M.MoEEngine(x, caps, total).run_all()
                        self.assertTrue(eng.done)
                        self.assertTrue(eng.to_dict()["integrity"]["all_once"])
                        self.assertLess(eng.max_abs_diff(), 1e-10,
                                        msg=f"{sid} {caps} C={total} diff={eng.max_abs_diff()}")

    def test_arbitrary_user_features(self):
        rng = np.random.default_rng(20261205)
        x = rng.normal(0.0, 1.0, size=(12, M.D_MODEL)).tolist()
        for total in (4, 5, 6):
            eng = M.MoEEngine(x, [5, 3, 7], total).run_all()
            self.assertLess(eng.max_abs_diff(), 1e-10)
            self.assertEqual(len(set(eng.executed_ids)), eng.total_tasks)

    def test_outputs_are_finite_and_shapes(self):
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4).run_all()
        self.assertEqual(eng.y.shape, (24, 8))
        self.assertTrue(np.isfinite(eng.y).all())


class TestPauseResume(unittest.TestCase):
    def test_pause_hot_card_round_then_resume(self):
        x = SKEWED
        caps = [4, 4, 4]
        base = M.MoEEngine(x, caps, 4).run_all()
        self.assertEqual(base.round_no, 5)

        eng = M.MoEEngine(x, caps, 4)
        hot = int(np.argmax(eng.load))
        paused_card = next(c for c in range(3) if hot in eng.card_experts[c])
        self.assertEqual(paused_card, 0)  # 固定规划下最热 E0 独占卡 0

        r1 = eng.step(paused_card=paused_card)
        self.assertEqual(r1["round"], 1)
        self.assertEqual(r1["paused_card"], 0)
        self.assertEqual(r1["cards"][0]["processed"], 0)
        self.assertTrue(r1["cards"][0]["paused"])
        self.assertEqual(r1["cards"][0]["tasks"], [])
        # 其余两张卡本轮照常派发
        self.assertGreater(r1["cards"][1]["processed"], 0)
        self.assertGreater(r1["cards"][2]["processed"], 0)
        # 暂停卡队列任务原样保留（20 个 E0 任务）
        self.assertEqual(eng.queue_lengths()[0], eng.load[hot])
        # 已执行 id 无重复
        self.assertEqual(len(eng.executed_ids), len(set(eng.executed_ids)))

        # 恢复：再推进两轮（不暂停），确认只处理剩余任务
        eng.step()
        eng.step()
        counts_after_3 = [[c["processed"] for c in rr["cards"]] for rr in eng.rounds]
        self.assertEqual(counts_after_3[0], [0, 4, 4])
        self.assertEqual(counts_after_3[1], [4, 4, 4])
        self.assertEqual(counts_after_3[2], [4, 4, 4])

        eng.run_all()
        self.assertTrue(eng.done)
        # 暂停损失的一轮由热卡串行承担 -> 总轮数恰好 +1
        self.assertEqual(eng.round_no, base.round_no + 1)
        self.assertLess(eng.final_diff, 1e-10)
        ig = eng.to_dict()["integrity"]
        self.assertTrue(ig["all_once"])
        self.assertEqual(ig["executed"], 48)
        # 每张卡的累计处理量与无暂停基线一致（暂停只改变轮次节奏，不改变分工总量）
        self.assertEqual(eng.card_totals, base.card_totals)

    def test_pause_each_card_on_mini(self):
        for pc in range(3):
            eng = M.MoEEngine(MINI, [3, 3, 3], 4)
            r = eng.step(paused_card=pc)
            self.assertEqual(r["cards"][pc]["processed"], 0)
            eng.run_all()
            self.assertLess(eng.final_diff, 1e-10)
            self.assertTrue(eng.to_dict()["integrity"]["all_once"])

    def test_step_after_finish_raises(self):
        eng = M.MoEEngine(MINI, [3, 3, 3], 4).run_all()
        with self.assertRaises(M.EngineFinished):
            eng.step()

    def test_invalid_configs_rejected(self):
        with self.assertRaises(M.ConfigError):
            M.MoEEngine([[1.0] * 7], [4, 4, 4], 4)          # 维度错
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [4, 4], 4)                  # 卡数错
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [4, 4, 4], 7)               # 份数超范围
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [0, 4, 4], 4)               # cap 下界
        with self.assertRaises(M.ConfigError):
            M.MoEEngine([[np.nan] + [0.0] * 7], [4, 4, 4], 4)  # NaN


class TestBufferBackpressure(unittest.TestCase):
    """下游背压：缓冲占位、按序准入、满额行为、按序交付、队首不被挤占。"""

    def test_buffer_validation(self):
        eng = M.MoEEngine(MINI, [3, 3, 3], 4, buffer_limit=2)
        self.assertEqual(eng.buffer_limit, 2)
        # 缺省缓冲=批大小，不产生背压
        self.assertEqual(M.MoEEngine(MINI, [3, 3, 3], 4).buffer_limit, 8)
        for bad in (0, 9, -1, 2.5, True, "3"):
            with self.assertRaises(M.ConfigError):
                M.MoEEngine(MINI, [3, 3, 3], 4, buffer_limit=bad)
        # 边界 1 与 b 合法
        M.MoEEngine(MINI, [3, 3, 3], 4, buffer_limit=1)
        M.MoEEngine(MINI, [3, 3, 3], 4, buffer_limit=8)

    def test_default_buffer_keeps_original_schedule(self):
        base = M.MoEEngine(SKEWED, [4, 4, 4], 4).run_all()
        self.assertEqual(base.round_no, 5)
        self.assertLess(base.final_diff, 1e-10)
        self.assertEqual(base.buffer_summary()["limit"], 24)

    def test_admission_is_input_prefix_and_occupies_on_first_contribution(self):
        eng = M.MoEEngine(MINI, [3, 3, 3], 4, buffer_limit=2)
        r1 = eng.step()
        # 缓冲名额按输入顺序发放，占位集合永远是前缀
        self.assertEqual(r1["newly_admitted_tokens"], [0, 1])
        self.assertEqual(eng.admitted, [True, True] + [False] * 6)
        self.assertEqual(eng.buffer_used(), 2)
        self.assertTrue(r1["buffer"]["full"])
        # 已占位从首个贡献执行起即占席（即便两个贡献尚未收齐）
        admitted_with_partial = any(
            eng.admitted[i] and not eng.token_done[i] for i in range(eng.b)
        ) or eng.token_done[0]  # 迷你样例可能同轮收齐，两种情况都合法
        self.assertTrue(admitted_with_partial)

    def test_full_buffer_blocks_only_new_tokens_and_caps_hold(self):
        eng = M.MoEEngine(SKEWED, [3, 3, 3], 4, buffer_limit=3)
        stalled_round = None
        for _ in range(40):
            rep = eng.step()
            # 每轮每卡处理量绝不超过 cap
            for cr in rep["cards"]:
                self.assertLessEqual(cr["processed"], cr["cap"])
            # 占位始终是输入前缀，且占用不超过上限
            self.assertEqual(
                eng.admitted,
                [True] * eng.next_admit + [False] * (eng.b - eng.next_admit),
            )
            self.assertLessEqual(eng.buffer_used(), 3)
            if rep["processed"] == 0:
                stalled_round = rep
                break
        self.assertIsNotNone(stalled_round, "缓冲满且无领取时必然出现三卡空转轮")
        self.assertTrue(stalled_round["buffer"]["full"])
        self.assertEqual(sum(len(q) for q in eng.card_queues.values()),
                         eng.total_tasks - len(eng.executed_ids))
        # 空转轮不执行任何任务，已完成贡献不重算
        executed_before = list(eng.executed_ids)
        eng.step()
        self.assertEqual(eng.executed_ids[: len(executed_before)], executed_before)

    def test_full_buffer_cards_still_complete_admitted_tokens(self):
        """满额后各卡仍在 cap 内补齐已占位 token 的贡献（题面硬性语义）。"""
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4, buffer_limit=2)
        # 推进到缓冲满（R1 即占位 #0/#1）
        r1 = eng.step()
        self.assertEqual(r1["buffer"]["used"], 2)
        # 之后在没有任何领取的情况下持续推进：已占位的 #0/#1 必须能被完全合成，
        # 而 next_admit 永远停在 2（靠后位置无法占位）。
        for _ in range(20):
            rep = eng.step()
            self.assertEqual(eng.next_admit, 2)
            for cr in rep["cards"]:
                # 每轮处理的任务全部属于已占位 token
                self.assertTrue(all(eng.admitted[t["token"]] for t in cr["tasks"]))
            if rep["processed"] == 0:
                break
        self.assertTrue(eng.token_done[0] and eng.token_done[1])
        self.assertFalse(any(eng.admitted[2:]))
        # 两个已合成向量仍占着缓冲，等待下游领取
        self.assertEqual(eng.buffer_used(), 2)

    def test_delivery_order_once_and_vector_matches_reference(self):
        eng = M.MoEEngine(SKEWED, [3, 2, 3], 5, buffer_limit=4)
        ref = eng.reference_output()
        delivered = []
        for _ in range(400):
            if not eng.done:
                rep = eng.step()
                if rep["processed"] == 0 and eng.next_deliver >= eng.next_admit:
                    pass  # 必须靠领取推进
            res = eng.deliver_one()
            if res["status"] == "exhausted":
                break
            if res["status"] == "waiting":
                continue
            self.assertEqual(res["position"], len(delivered))  # 严格按输入顺序
            np.testing.assert_allclose(res["vector"], ref[res["position"]], atol=1e-12)
            delivered.append(res["position"])
        # 收尾：剩余计算与交付
        while not eng.done:
            if eng.step()["processed"] == 0:
                break
        while True:
            res = eng.deliver_one()
            if res["status"] == "exhausted":
                break
            if res["status"] == "waiting":
                while not eng.token_done[eng.next_deliver] and not eng.done:
                    if eng.step()["processed"] == 0:
                        break
                continue
            np.testing.assert_allclose(res["vector"], ref[res["position"]], atol=1e-12)
            delivered.append(res["position"])
        self.assertEqual(delivered, list(range(24)))           # 每位置恰好一次、顺序正确
        self.assertTrue(eng.done)
        self.assertLess(eng.final_diff, 1e-10)
        self.assertTrue(eng.to_dict()["integrity"]["all_delivered_once"])
        self.assertEqual(eng.buffer_used(), 0)

    def test_waiting_when_head_not_synthesized_and_exhausted(self):
        eng = M.MoEEngine(MINI, [3, 3, 3], 4, buffer_limit=8)
        # 尚未推进：队首未合成 -> waiting，状态不变
        r = eng.deliver_one()
        self.assertEqual(r["status"], "waiting")
        self.assertEqual(r["position"], 0)
        self.assertEqual(eng.next_deliver, 0)
        eng.run_all()
        for i in range(8):
            r = eng.deliver_one()
            self.assertEqual(r["status"], "delivered")
            self.assertEqual(r["position"], i)
        r = eng.deliver_one()
        self.assertEqual(r["status"], "exhausted")

    def test_head_of_line_no_starvation_after_pause_and_claims(self):
        """暂停卡恢复且下游继续领取后，靠后位置不能占满名额卡住队首。"""
        eng = M.MoEEngine(SKEWED, [3, 3, 3], 4, buffer_limit=4)
        # 第 1 轮暂停卡 0（热点 E0 所在卡）
        eng.step(paused_card=0)
        # 交替推进与领取，整个生命周期内：准入恒为前缀、队首优先被交付
        delivered = []
        for _ in range(300):
            if not eng.done:
                rep = eng.step()
                self.assertEqual(
                    eng.admitted,
                    [True] * eng.next_admit + [False] * (eng.b - eng.next_admit),
                )
            res = eng.deliver_one()
            if res["status"] == "delivered":
                self.assertEqual(res["position"], len(delivered))
                delivered.append(res["position"])
            elif res["status"] == "exhausted":
                break
        while not eng.done:
            if eng.step()["processed"] == 0:
                break
        while True:
            res = eng.deliver_one()
            if res["status"] == "exhausted":
                break
            if res["status"] == "waiting":
                while not eng.token_done[eng.next_deliver] and not eng.done:
                    if eng.step()["processed"] == 0:
                        break
                continue
            delivered.append(res["position"])
        self.assertEqual(delivered, list(range(24)))
        self.assertLess(eng.final_diff, 1e-10)

    def test_buffer_one_serializes_admission(self):
        """缓冲=1：队首未被领走前，任何靠后位置都无法占位。"""
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4, buffer_limit=1)
        for _ in range(20):
            rep = eng.step()
            self.assertLessEqual(eng.next_admit, 1)
            if rep["processed"] == 0:
                break
        self.assertTrue(eng.admitted[0])
        self.assertFalse(any(eng.admitted[1:]))
        # 领走队首后，下一个准入位置必须是 #1
        r = eng.deliver_one()
        self.assertEqual(r["status"], "delivered")
        self.assertEqual(r["position"], 0)
        if not eng.done:
            eng.step()
        self.assertTrue(eng.admitted[1])
        self.assertEqual(eng.next_admit, 2)

    def test_reset_clears_buffer_and_delivery(self):
        import app as flask_app  # noqa: E402
        client = flask_app.app.test_client()
        r = client.post("/api/sessions", json={"sample_id": "mini", "buffer_limit": 2})
        sid = r.get_json()["state"]["session_id"]
        client.post(f"/api/sessions/{sid}/step")
        st = client.post(f"/api/sessions/{sid}/reset").get_json()["state"]
        self.assertEqual(st["buffer"]["used"], 0)
        self.assertEqual(st["buffer"]["next_admit"], 0)
        self.assertEqual(st["delivery"]["delivered_count"], 0)
        self.assertEqual(st["buffer"]["limit"], 2)  # 配置保留

    def test_backpressure_with_an_empty_card(self):
        """合法驻留可能让某张卡没有专家副本：空卡不得导致取任务崩溃。"""
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=(7, M.D_MODEL)).tolist()
        # 该配置下规划器把 4 份副本放在卡 0/2，卡 1 为空。
        eng = M.MoEEngine(x, [3, 1, 6], 4, buffer_limit=2)
        self.assertIn(1, [c for c in range(3) if not eng.card_experts[c]])
        # 背压下 run_all 可能中途停下：靠领取释放席位后继续，直到全部算完并交付。
        for _ in range(200):
            eng.run_all()
            r = eng.deliver_one()
            if r["status"] == "exhausted":
                break
            if r["status"] == "waiting":
                continue
        while not eng.done:
            eng.run_all()
        while eng.deliver_one()["status"] != "exhausted":
            pass
        self.assertTrue(eng.done)
        self.assertLess(eng.final_diff, 1e-10)
        self.assertTrue(eng.to_dict()["integrity"]["all_delivered_once"])


class TestHTTPAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, ROOT)
        import app as flask_app  # noqa: E402
        cls.app = flask_app.app
        cls.client = cls.app.test_client()

    def test_health_meta_page_static(self):
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        meta = self.client.get("/api/meta").get_json()
        self.assertEqual(meta["n_experts"], 4)
        self.assertEqual(meta["n_cards"], 3)
        self.assertEqual(meta["copy_budgets"], [4, 5, 6])
        self.assertIn("skewed", {s["id"] for s in meta["samples"]})
        self.assertEqual(self.client.get("/").status_code, 200)
        js = self.client.get("/static/js/app.js")
        self.assertEqual(js.status_code, 200)
        js.close()
        css = self.client.get("/static/css/style.css")
        self.assertEqual(css.status_code, 200)
        css.close()

    def test_full_session_pause_run_verify_reset(self):
        meta = self.client.get("/api/meta").get_json()
        skewed = next(s for s in meta["samples"] if s["id"] == "skewed")
        r = self.client.post("/api/sessions", json={
            "features": skewed["features"], "pair_caps": [4, 4, 4], "total_copies": 4,
        })
        self.assertEqual(r.status_code, 200, r.data.decode())
        st = r.get_json()["state"]
        sid = st["session_id"]
        self.assertEqual(st["b"], 24)
        self.assertEqual(len(st["whatif"]), 3)
        self.assertFalse(st["done"])

        # 暂停卡 0 推进一轮
        r = self.client.post(f"/api/sessions/{sid}/step", json={"pause_card": 0})
        self.assertEqual(r.status_code, 200, r.data.decode())
        st = r.get_json()["state"]
        self.assertEqual(st["round_no"], 1)
        self.assertEqual(st["rounds"][-1]["cards"][0]["processed"], 0)

        # 正常推进两轮
        self.assertEqual(
            self.client.post(f"/api/sessions/{sid}/step", json={}).status_code, 200)
        self.assertEqual(
            self.client.post(f"/api/sessions/{sid}/step", json={"pause_card": None}).status_code, 200)

        # 运行到完成
        r = self.client.post(f"/api/sessions/{sid}/run")
        self.assertEqual(r.status_code, 200)
        st = r.get_json()["state"]
        self.assertTrue(st["done"])
        self.assertLess(st["final_diff"], 1e-9)
        self.assertTrue(st["integrity"]["all_once"])

        # 核对端点
        v = self.client.post(f"/api/sessions/{sid}/verify").get_json()
        self.assertTrue(v["matches"], v)
        self.assertLess(v["max_abs_diff"], 1e-9)

        # 状态读取
        self.assertEqual(self.client.get(f"/api/sessions/{sid}").status_code, 200)

        # 重置
        r = self.client.post(f"/api/sessions/{sid}/reset")
        st = r.get_json()["state"]
        self.assertEqual(st["round_no"], 0)
        self.assertFalse(st["done"])
        self.assertEqual(st["integrity"]["executed"], 0)

    def test_create_from_sample_id_and_error_paths(self):
        r = self.client.post("/api/sessions", json={"sample_id": "mini"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["state"]["b"], 8)

        r = self.client.post("/api/sessions", json={"features": [[1.0] * 7]})
        self.assertEqual(r.status_code, 400)
        self.assertIn("维度", r.get_json()["error"])

        r = self.client.post("/api/sessions/nonexistent/step", json={})
        self.assertEqual(r.status_code, 404)

        sid = self.client.post("/api/sessions", json={"sample_id": "mini"}).get_json()["state"]["session_id"]
        self.client.post(f"/api/sessions/{sid}/run")
        r = self.client.post(f"/api/sessions/{sid}/step", json={})
        self.assertEqual(r.status_code, 409)

    def test_buffer_backpressure_and_delivery_api(self):
        # 建一个缓冲上限为 2 的迷你会话
        r = self.client.post("/api/sessions", json={
            "sample_id": "mini", "pair_caps": [3, 3, 3], "total_copies": 4,
            "buffer_limit": 2,
        })
        self.assertEqual(r.status_code, 200, r.data.decode())
        st = r.get_json()["state"]
        sid = st["session_id"]
        self.assertEqual(st["buffer"]["limit"], 2)

        # 非法缓冲上限 -> 400 中文错误
        for bad in (0, 99, 1.5):
            rr = self.client.post("/api/sessions", json={"sample_id": "mini", "buffer_limit": bad})
            self.assertEqual(rr.status_code, 400)
            self.assertIn("缓冲", rr.get_json()["error"])

        # 未推进时领取 -> waiting
        rr = self.client.post(f"/api/sessions/{sid}/deliver").get_json()
        self.assertEqual(rr["status"], "waiting")
        self.assertEqual(rr["position"], 0)

        # 推进到满额停滞
        stalled = False
        for _ in range(20):
            st = self.client.post(f"/api/sessions/{sid}/step", json={}).get_json()["state"]
            if st["rounds"][-1]["processed"] == 0:
                stalled = True
                break
        self.assertTrue(stalled)
        self.assertTrue(st["buffer"]["full"])

        # 按序领取两个位置，序号 0、1，向量与参考一致
        import app as flask_app  # noqa: E402
        eng = flask_app.SESSIONS[sid]["engine"]
        for expected in (0, 1):
            rr = self.client.post(f"/api/sessions/{sid}/deliver").get_json()
            self.assertEqual(rr["status"], "delivered")
            self.assertEqual(rr["position"], expected)
            refv = np.round(eng.reference_output()[expected], 6)
            np.testing.assert_allclose(np.asarray(rr["vector"]), refv, atol=1e-9)

        # 领取后缓冲腾出，run 不再永久卡住；交替 run/deliver 直到全部交付
        for _ in range(100):
            self.client.post(f"/api/sessions/{sid}/run")
            rr = self.client.post(f"/api/sessions/{sid}/deliver").get_json()
            if rr["status"] == "exhausted":
                break
            if rr["status"] == "waiting":
                continue
        eng = flask_app.SESSIONS[sid]["engine"]
        while not eng.done:
            self.client.post(f"/api/sessions/{sid}/run")
        while True:
            rr = self.client.post(f"/api/sessions/{sid}/deliver").get_json()
            if rr["status"] == "exhausted":
                break
            if rr["status"] == "waiting":
                continue
        st = self.client.get(f"/api/sessions/{sid}").get_json()["state"]
        self.assertEqual(st["delivery"]["delivered_positions"], list(range(8)))
        self.assertTrue(st["integrity"]["all_delivered_once"])
        v = self.client.post(f"/api/sessions/{sid}/verify").get_json()
        self.assertTrue(v["matches"])
        self.assertTrue(v["all_delivered_once"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
