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

    # ------------------------------------------------------------------ C2
    hr("C2. 微批合批：同倾斜样例/同卡配置下微批 1→2，派发前向次数下降且数值不变")
    mb_engines = {}
    for mb in M.MICRO_BATCH_SIZES:
        e = M.MoEEngine(skewed, caps, 4, micro_batch_size=mb).run_all()
        mb_engines[mb] = e
        print(f"微批={mb}: 轮数={e.round_no} 贡献任务={len(e.executed_ids)} "
              f"实际派发前向={e.forward_calls} 各卡前向={e.card_forward_calls} "
              f"max|Δy|={e.max_abs_diff():.3e}")
        # 每轮每卡：微批数 == 前向次数，批内 token 数合计 == 处理 pair 数
        for rr in e.rounds:
            for cr in rr["cards"]:
                assert cr["forward_calls"] == len(cr["micro_batches"])
                assert sum(b["batch_size"] for b in cr["micro_batches"]) == cr["processed"]
                for b in cr["micro_batches"]:
                    assert b["forward_calls"] == 1 and b["batch_size"] <= mb
    e1, e2 = mb_engines[1], mb_engines[2]
    check("微批 1 的派发前向次数等于 pair 数（48）", e1.forward_calls == 48, str(e1.forward_calls))
    check("微批 2 实际派发前向次数下降（48 -> 24）",
          e2.forward_calls == 24 and e2.forward_calls < e1.forward_calls, str(e2.forward_calls))
    # 合批不改变各轮各卡处理矩阵与轮次
    matrix1 = [[c["processed"] for c in rr["cards"]] for rr in e1.rounds]
    matrix2 = [[c["processed"] for c in rr["cards"]] for rr in e2.rounds]
    check("两档逐轮各卡派发矩阵与总轮数完全一致", matrix1 == matrix2 and e1.round_no == e2.round_no,
          f"rounds {e1.round_no} vs {e2.round_no}")
    check("两档各卡分工总量一致", e1.card_totals == e2.card_totals, str(e2.card_totals))

    # 两档最终向量与“独立的逐项单机前向”逐向量比对，最大绝对差均 < 1e-9
    ref_y, _, _, _ = M.reference_forward(
        np.asarray(skewed), *M.make_gate(), M.make_expert_params()
    )
    for mb in M.MICRO_BATCH_SIZES:
        e = mb_engines[mb]
        per_vec = np.max(np.abs(e.y - ref_y), axis=1)
        check(f"微批 {mb}：24 个向量逐项比对独立单机前向，max|Δy| < 1e-9",
              float(per_vec.max()) < 1e-9,
              f"max={per_vec.max():.2e}")
        check(f"微批 {mb}：合批前向与逐行前向数值口径一致（< 1e-12）",
              float(per_vec.max()) < 1e-12)

    # 合批机制的直接数值证据：(k,D) 批量前向 == 逐行前向（容差内）
    params = M.make_expert_params()
    rng = np.random.default_rng(7)
    xprobe = rng.normal(size=(4, M.D_MODEL))
    worst = 0.0
    for ee in range(M.N_EXPERTS):
        batched = M.expert_forward(params[ee], xprobe)
        for i in range(4):
            worst = max(worst, float(np.max(np.abs(batched[i] - M.expert_forward(params[ee], xprobe[i])))))
    check("批量前向 vs 逐行前向最大差 < 1e-12", worst < 1e-12, f"worst={worst:.2e}")

    # ------------------------------------------------------------------ C3
    hr("C3. 微批报错回滚与改选暂停卡重试（故障注入，微批=2）")
    feng = M.MoEEngine(skewed, caps, 4, micro_batch_size=2, fault_cards=[0])
    try:
        feng.step()
        raise AssertionError("故障卡上的微批应当报错")
    except M.MicroBatchFault as fault:
        print("报错信息：" + str(fault))
        print(f"失败动作内实际发起前向 {fault.attempted_forward_calls} 次（含报错调用本身）")
        check("故障异常携带卡/专家/任务/合批大小/报错调用计数",
              fault.card == 0 and fault.batch_size == 2 and fault.attempted_forward_calls >= 1)
    check("失败后轮次停在最近完整轮（第 0 轮）", feng.round_no == 0)
    check("失败后贡献与派发计数停在最近完整轮（均为 0）",
          len(feng.executed_ids) == 0 and feng.forward_calls == 0 and feng.card_forward_calls == [0, 0, 0])
    check("失败后无任务被标记完成、队列完整保留",
          not any(t.done for t in feng.tasks)
          and sum(feng.queue_lengths().values()) == feng.total_tasks)
    check("引擎记录最近一次失败证据 last_fault", feng.last_fault is not None
          and feng.last_fault["type"] == "micro_batch_fault")

    # 改选暂停故障卡再推进：该卡本轮不取任务，轮次成功
    rr = feng.step(paused_card=0)
    check("暂停故障卡后重试成功（卡0处理0、其余卡照常）",
          rr["cards"][0]["paused"] and rr["cards"][0]["forward_calls"] == 0
          and rr["cards"][1]["processed"] == 4 and rr["cards"][2]["processed"] == 4,
          f"forward_calls={rr['forward_calls_round']}")
    check("成功轮的派发计数正常入账", feng.round_no == 1
          and feng.forward_calls == rr["forward_calls_round"])

    # 取消故障后一键跑完，数值一致
    feng.set_fault_cards([])
    feng.run_all()
    check("取消故障后跑完全程且与单机前向一致（< 1e-9）",
          feng.done and feng.max_abs_diff() < 1e-9, f"diff={feng.max_abs_diff():.2e}")
    check("失败重试全程每项贡献仍只执行一次",
          feng.to_dict()["integrity"]["all_once"] and len(set(feng.executed_ids)) == 48)

    # 第二个微批才报错的场景：报错调用也计入 attempted，持久计数仍回滚
    feng2 = M.MoEEngine(skewed, caps, 4, micro_batch_size=2, fault_cards=[1])
    try:
        feng2.step()
        raise AssertionError("应当报错")
    except M.MicroBatchFault as fault:
        check("失败动作的 attempted 计数含报错调用（卡0两批 + 卡1报错一批 = 3）",
              fault.attempted_forward_calls == 3, str(fault.attempted_forward_calls))
    check("部分轮次已发起的前向同样回滚（持久计数仍为 0）",
          feng2.forward_calls == 0 and feng2.round_no == 0)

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

    # 微批两档的 HTTP 调用数对比（同倾斜样例、同卡配置、同份数）
    http_states = {}
    for mb in (1, 2):
        resp = client.post("/api/sessions", json={
            "features": skewed, "pair_caps": caps, "total_copies": 4,
            "micro_batch_size": mb})
        check(f"建立微批={mb}会话 200", resp.status_code == 200)
        msid = resp.get_json()["state"]["session_id"]
        st = client.post(f"/api/sessions/{msid}/run").get_json()["state"]
        http_states[mb] = st
    check("HTTP 微批1 派发前向 48 次", http_states[1]["forward_calls"] == 48)
    check("HTTP 微批2 派发前向 24 次且两档 diff 均 < 1e-9",
          http_states[2]["forward_calls"] == 24
          and http_states[1]["final_diff"] < 1e-9
          and http_states[2]["final_diff"] < 1e-9,
          f"calls={http_states[2]['forward_calls']}")
    resp = client.post("/api/sessions", json={"features": skewed, "micro_batch_size": 3})
    check("非法微批大小返回 400", resp.status_code == 400
          and "微批" in resp.get_json()["error"])

    # HTTP 故障注入 -> 409 回滚 -> 暂停重试 -> 取消故障 -> 跑完
    resp = client.post("/api/sessions", json={
        "features": skewed, "pair_caps": caps, "total_copies": 4,
        "micro_batch_size": 2, "fault_cards": [0]})
    fsid = resp.get_json()["state"]["session_id"]
    resp = client.post(f"/api/sessions/{fsid}/step", json={})
    body = resp.get_json()
    check("故障步进返回 409 且带 fault 证据",
          resp.status_code == 409 and body["fault"]["card"] == 0
          and body["fault"]["attempted_forward_calls"] >= 1)
    check("409 响应中的状态停在第 0 完整轮、计数为 0",
          body["state"]["round_no"] == 0 and body["state"]["forward_calls"] == 0
          and body["state"]["integrity"]["executed"] == 0)
    resp = client.post(f"/api/sessions/{fsid}/step", json={"pause_card": 0})
    check("暂停故障卡重试 200 且进入第 1 轮",
          resp.status_code == 200 and resp.get_json()["state"]["round_no"] == 1)
    resp = client.post(f"/api/sessions/{fsid}/faults", json={"fault_cards": []})
    check("取消故障 200", resp.status_code == 200
          and resp.get_json()["state"]["fault_cards"] == [])
    st = client.post(f"/api/sessions/{fsid}/run").get_json()["state"]
    check("取消故障后跑完且一致", st["done"] and st["final_diff"] < 1e-9)
    st = client.post(f"/api/sessions/{fsid}/reset").get_json()["state"]
    check("reset 保留微批配置并清零计数",
          st["micro_batch_size"] == 2 and st["forward_calls"] == 0 and st["round_no"] == 0)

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
