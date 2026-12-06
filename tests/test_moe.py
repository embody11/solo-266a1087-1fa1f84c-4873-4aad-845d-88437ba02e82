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


class TestMicroBatch(unittest.TestCase):
    """微批合批：前向次数下降、派发矩阵不变、数值一致、暂停与失败回滚。"""

    def test_micro_batch_2_halves_forward_calls_skewed(self):
        e1 = M.MoEEngine(SKEWED, [4, 4, 4], 4, micro_batch_size=1).run_all()
        e2 = M.MoEEngine(SKEWED, [4, 4, 4], 4, micro_batch_size=2).run_all()
        # 48 个 pair 全部能两两合批 -> 前向次数恰好减半
        self.assertEqual(e1.forward_calls, 48)
        self.assertEqual(e2.forward_calls, 24)
        self.assertLess(e2.forward_calls, e1.forward_calls)
        # 轮次与每卡处理分工不变
        self.assertEqual(e1.round_no, e2.round_no)
        self.assertEqual(e1.card_totals, e2.card_totals)

    def test_dispatch_matrix_identical_both_sizes(self):
        for caps in ([4, 4, 4], [3, 5, 2], [1, 1, 1], [8, 6, 6]):
            for total in (4, 5, 6):
                e1 = M.MoEEngine(SKEWED, caps, total, micro_batch_size=1).run_all()
                e2 = M.MoEEngine(SKEWED, caps, total, micro_batch_size=2).run_all()
                m1 = [[c["processed"] for c in r["cards"]] for r in e1.rounds]
                m2 = [[c["processed"] for c in r["cards"]] for r in e2.rounds]
                self.assertEqual(m1, m2)
                # 每轮每卡前向次数 = 微批数，且不超过处理的 pair 数
                for r in e2.rounds:
                    for cr in r["cards"]:
                        self.assertEqual(cr["forward_calls"], len(cr["micro_batches"]))
                        self.assertLessEqual(cr["forward_calls"], cr["processed"])
                        self.assertEqual(
                            sum(b["batch_size"] for b in cr["micro_batches"]),
                            cr["processed"],
                        )
                        for b in cr["micro_batches"]:
                            self.assertLessEqual(b["batch_size"], 2)

    def test_micro_batch_matches_reference_all_samples(self):
        for sid, x in (("skewed", SKEWED), ("balanced", BALANCED), ("mini", MINI)):
            for mb in (1, 2):
                with self.subTest(sample=sid, mb=mb):
                    eng = M.MoEEngine(x, [4, 4, 4], 4, micro_batch_size=mb).run_all()
                    self.assertLess(eng.max_abs_diff(), 1e-9)
                    # 与“独立的逐项单机前向”逐向量比对
                    ref_y, _, _, _ = M.reference_forward(
                        eng.x, eng.gate_w, eng.gate_b, eng.expert_params
                    )
                    per_vec = np.max(np.abs(eng.y - ref_y), axis=1)
                    self.assertTrue(np.all(per_vec < 1e-9))

    def test_batched_forward_matches_row_by_row_within_tolerance(self):
        """合批前向 (k,D)@W 与逐行前向的结果在浮点容差内一致（求和顺序末位差）。"""
        params = M.make_expert_params()
        rng = np.random.default_rng(7)
        x = rng.normal(size=(5, M.D_MODEL))
        for e in range(M.N_EXPERTS):
            batched = M.expert_forward(params[e], x)
            for i in range(5):
                single = M.expert_forward(params[e], x[i])
                self.assertLess(float(np.max(np.abs(batched[i] - single))), 1e-12)

    def test_paused_card_takes_no_batch_with_micro_batch(self):
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4, micro_batch_size=2)
        r = eng.step(paused_card=0)
        self.assertEqual(r["cards"][0]["forward_calls"], 0)
        self.assertEqual(r["cards"][0]["micro_batches"], [])
        self.assertEqual(r["cards"][0]["processed"], 0)
        self.assertGreater(r["cards"][1]["forward_calls"], 0)
        # 暂停卡队列原样保留
        self.assertEqual(eng.queue_lengths()[0], eng.load[0])
        eng.run_all()
        self.assertTrue(eng.done)
        self.assertLess(eng.max_abs_diff(), 1e-9)

    def test_fault_rolls_back_whole_round_and_counters_stop(self):
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4, micro_batch_size=2, fault_cards=[0])
        with self.assertRaises(M.MicroBatchFault) as ctx:
            eng.step()
        fault = ctx.exception
        self.assertEqual(fault.card, 0)
        self.assertEqual(fault.batch_size, 2)
        self.assertGreaterEqual(fault.attempted_forward_calls, 1)
        # 轮次/贡献/派发计数全部停在第 0 个完整轮
        self.assertEqual(eng.round_no, 0)
        self.assertEqual(len(eng.executed_ids), 0)
        self.assertEqual(eng.forward_calls, 0)
        self.assertEqual(eng.card_forward_calls, [0, 0, 0])
        self.assertFalse(any(t.done for t in eng.tasks))
        self.assertEqual(sum(eng.queue_lengths().values()), eng.total_tasks)
        self.assertIsNotNone(eng.last_fault)

    def test_fault_retry_by_pausing_then_clear_and_finish(self):
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4, micro_batch_size=2, fault_cards=[0])
        with self.assertRaises(M.MicroBatchFault):
            eng.step()
        # 改选暂停故障卡：该卡本轮不取任务，轮次成功
        r = eng.step(paused_card=0)
        self.assertEqual(r["round"], 1)
        self.assertTrue(r["cards"][0]["paused"])
        self.assertEqual(eng.forward_calls, r["forward_calls_round"])
        # 取消故障后跑完全程
        eng.set_fault_cards([])
        eng.run_all()
        self.assertTrue(eng.done)
        self.assertLess(eng.max_abs_diff(), 1e-9)
        self.assertEqual(len(set(eng.executed_ids)), eng.total_tasks)

    def test_fault_on_later_card_counts_error_call_and_rolls_back(self):
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4, micro_batch_size=2, fault_cards=[1])
        with self.assertRaises(M.MicroBatchFault) as ctx:
            eng.step()
        # 卡0 的两个微批已成功发起（2 次）+ 卡1 报错的 1 次 = 3，含报错调用
        self.assertEqual(ctx.exception.attempted_forward_calls, 3)
        self.assertEqual(eng.forward_calls, 0)  # 持久计数不含失败轮
        self.assertEqual(eng.round_no, 0)

    def test_invalid_micro_batch_rejected(self):
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [4, 4, 4], 4, micro_batch_size=0)
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [4, 4, 4], 4, micro_batch_size=3)
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [4, 4, 4], 4, micro_batch_size=True)
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [4, 4, 4], 4, fault_cards=[3])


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

    def test_micro_batch_http_comparison_and_fault_retry(self):
        meta = self.client.get("/api/meta").get_json()
        self.assertEqual(meta["micro_batch_sizes"], [1, 2])
        skewed = next(s for s in meta["samples"] if s["id"] == "skewed")["features"]
        states = {}
        for mb in (1, 2):
            r = self.client.post("/api/sessions", json={
                "features": skewed, "pair_caps": [4, 4, 4], "total_copies": 4,
                "micro_batch_size": mb,
            })
            self.assertEqual(r.status_code, 200, r.data.decode())
            sid = r.get_json()["state"]["session_id"]
            st = self.client.post(f"/api/sessions/{sid}/run").get_json()["state"]
            states[mb] = st
            self.assertTrue(st["done"])
            self.assertLess(st["final_diff"], 1e-9)
        # 同配置仅改微批：前向次数 48 -> 24，轮次不变
        self.assertEqual(states[1]["forward_calls"], 48)
        self.assertEqual(states[2]["forward_calls"], 24)
        self.assertEqual(states[1]["round_no"], states[2]["round_no"])
        self.assertEqual(states[2]["card_forward_calls"], [10, 6, 8])

        # 非法微批被拒
        r = self.client.post("/api/sessions", json={"features": skewed, "micro_batch_size": 3})
        self.assertEqual(r.status_code, 400)

        # 故障注入 -> 409 回滚 -> 暂停卡重试 -> 取消故障跑完
        r = self.client.post("/api/sessions", json={
            "features": skewed, "pair_caps": [4, 4, 4], "total_copies": 4,
            "micro_batch_size": 2, "fault_cards": [0],
        })
        sid = r.get_json()["state"]["session_id"]
        r = self.client.post(f"/api/sessions/{sid}/step", json={})
        self.assertEqual(r.status_code, 409)
        body = r.get_json()
        self.assertEqual(body["fault"]["card"], 0)
        self.assertGreaterEqual(body["fault"]["attempted_forward_calls"], 1)
        st = body["state"]
        self.assertEqual(st["round_no"], 0)
        self.assertEqual(st["forward_calls"], 0)
        self.assertEqual(st["integrity"]["executed"], 0)
        self.assertIsNotNone(st["last_fault"])

        r = self.client.post(f"/api/sessions/{sid}/step", json={"pause_card": 0})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["state"]["round_no"], 1)

        r = self.client.post(f"/api/sessions/{sid}/faults", json={"fault_cards": []})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["state"]["fault_cards"], [])
        st = self.client.post(f"/api/sessions/{sid}/run").get_json()["state"]
        self.assertTrue(st["done"])
        self.assertLess(st["final_diff"], 1e-9)

        # reset 保留微批配置、清零进度与计数
        st = self.client.post(f"/api/sessions/{sid}/reset").get_json()["state"]
        self.assertEqual(st["micro_batch_size"], 2)
        self.assertEqual(st["round_no"], 0)
        self.assertEqual(st["forward_calls"], 0)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
