"""Flask 后端：MoE 专家并行试跑页。

提供：
* ``GET /``                 演示页面；
* ``GET /api/meta``         固定结构常量与内置样例；
* ``POST /api/sessions``    用 token 特征 + 三卡 cap + 副本份数 + 缓冲上限创建试跑会话；
* ``GET /api/sessions/<id>`` 读取完整状态；
* ``POST /api/sessions/<id>/step``   推进一轮（可指定一张卡本轮暂停）；
* ``POST /api/sessions/<id>/run``     不暂停运行（缓冲满致三卡空转时自动停下等领取）；
* ``POST /api/sessions/<id>/deliver`` 模拟下游按输入顺序领取一个合成向量；
* ``POST /api/sessions/<id>/reset``   按原配置重置进度（含缓冲与交付游标）；
* ``POST /api/sessions/<id>/verify``  与不限额单机前向核对最大误差。

会话保存在进程内存中（演示用）；核心逻辑全部在 ``moe_engine.py``，
测试与 ``scripts/verify_demo.py`` 直接复用同一引擎。
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from moe_engine import (
    COPY_BUDGETS,
    MAX_BATCH,
    MAX_CAP,
    N_CARDS,
    N_EXPERTS,
    D_MODEL,
    ConfigError,
    MoEEngine,
    build_samples,
    evaluate_copy_budgets,
    validate_buffer_limit,
)

BASE_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.json.ensure_ascii = False  # 中文 JSON 直接输出

DEFAULT_CAPS = [4, 4, 4]
DEFAULT_COPIES = 4
# 页面缓冲上限输入框的初始值（仅前端默认；后端缺省为不限流，见 _client_buffer_limit）。
DEFAULT_BUFFER_LIMIT = 4

# sid -> {"engine": MoEEngine, "whatif": list[dict]}
SESSIONS: dict[str, dict[str, Any]] = {}
SESSION_LOCK = threading.Lock()
MAX_SESSIONS = 24


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
def _client_caps(body: dict[str, Any]) -> list[int]:
    caps = body.get("pair_caps", DEFAULT_CAPS)
    if not isinstance(caps, list) or len(caps) != N_CARDS:
        raise ConfigError("必须提供三张卡的每轮 token-专家对数上限 pair_caps=[c0,c1,c2]")
    out: list[int] = []
    for c, v in enumerate(caps):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ConfigError(f"卡 {c} 的上限必须是整数")
        if float(v) != int(v):
            raise ConfigError(f"卡 {c} 的上限必须是整数")
        iv = int(v)
        if not (1 <= iv <= MAX_CAP):
            raise ConfigError(f"卡 {c} 的每轮 pair 上限需在 1~{MAX_CAP} 之间")
        out.append(iv)
    return out


def _client_copies(body: dict[str, Any]) -> int:
    total = body.get("total_copies", DEFAULT_COPIES)
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        raise ConfigError("专家权重总份数必须是 4、5 或 6")
    if float(total) != int(total) or int(total) not in COPY_BUDGETS:
        raise ConfigError("专家权重总份数只能是 4、5 或 6")
    return int(total)


def _client_buffer_limit(body: dict[str, Any], batch: int) -> int:
    # 缺省不限制（容量=批大小），保持“纯派发演示”的既有口径与旧测试行为；
    # 页面配置区提供独立的缓冲上限输入，需要背压演示时显式调小。
    return validate_buffer_limit(body.get("buffer_limit", batch), batch)


def _payload(rec: dict[str, Any], sid: str) -> dict[str, Any]:
    state = rec["engine"].to_dict(rec["whatif"])
    state["session_id"] = sid
    return state


def _get_record(sid: str) -> dict[str, Any]:
    rec = SESSIONS.get(sid)
    if rec is None:
        raise KeyError(sid)
    return rec


@app.errorhandler(ConfigError)
def _handle_config_error(exc: ConfigError):
    return jsonify({"error": str(exc)}), 400


@app.errorhandler(KeyError)
def _handle_missing_session(exc: KeyError):
    return jsonify({"error": f"会话不存在或已过期：{exc.args[0]}，请重新应用配置"}), 404


# ---------------------------------------------------------------------------
# 页面与元信息
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "service": "moe-expert-parallel-demo"})


@app.get("/api/meta")
def meta():
    samples = build_samples()
    return jsonify({
        "d_model": D_MODEL,
        "n_experts": N_EXPERTS,
        "n_cards": N_CARDS,
        "copy_budgets": list(COPY_BUDGETS),
        "max_batch": MAX_BATCH,
        "max_cap": MAX_CAP,
        "max_buffer": MAX_BATCH,
        "default_pair_caps": DEFAULT_CAPS,
        "default_total_copies": DEFAULT_COPIES,
        "default_buffer_limit": DEFAULT_BUFFER_LIMIT,
        "samples": list(samples.values()),
    })


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------
@app.post("/api/sessions")
def create_session():
    body = request.get_json(silent=True) or {}
    features = body.get("features")
    sample_id = body.get("sample_id")
    if features is None:
        if sample_id in build_samples():
            features = build_samples()[sample_id]["features"]
        elif sample_id is None:
            features = build_samples()["skewed"]["features"]
        else:
            raise ConfigError(f"未知样例：{sample_id}")

    caps = _client_caps(body)
    total_copies = _client_copies(body)
    # 先确认批次大小，再校验缓冲上限（合法范围 1~batch）。
    batch = len(features)
    buffer_limit = _client_buffer_limit(body, batch)

    # 引擎构造即完成校验、门控路由、副本规划与任务分片（不执行专家网络）。
    eng = MoEEngine(features, caps, total_copies, buffer_limit=buffer_limit)
    whatif = evaluate_copy_budgets(eng.x, caps)

    sid = uuid.uuid4().hex[:12]
    with SESSION_LOCK:
        SESSIONS[sid] = {"engine": eng, "whatif": whatif}
        # 简单的会话上限保护：丢弃最旧会话。
        while len(SESSIONS) > MAX_SESSIONS:
            old_sid = next(iter(SESSIONS))
            SESSIONS.pop(old_sid, None)
    return jsonify({"state": _payload(SESSIONS[sid], sid)})


@app.get("/api/sessions/<sid>")
def get_session(sid: str):
    with SESSION_LOCK:
        return jsonify({"state": _payload(_get_record(sid), sid)})


@app.post("/api/sessions/<sid>/step")
def step_session(sid: str):
    body = request.get_json(silent=True) or {}
    pause_card = body.get("pause_card")
    if pause_card is not None:
        if isinstance(pause_card, bool) or not isinstance(pause_card, int) or not (0 <= pause_card < N_CARDS):
            raise ConfigError("pause_card 必须是 null、0、1 或 2")
    with SESSION_LOCK:
        rec = _get_record(sid)
        eng: MoEEngine = rec["engine"]
        if eng.done:
            return jsonify({"error": "整批已完成，请重置或新建试跑"}), 409
        eng.step(paused_card=pause_card)
        return jsonify({"state": _payload(rec, sid)})


@app.post("/api/sessions/<sid>/run")
def run_session(sid: str):
    with SESSION_LOCK:
        rec = _get_record(sid)
        eng: MoEEngine = rec["engine"]
        stalled = False
        while not eng.done:
            report = eng.step()
            if report["processed"] == 0:
                # 三卡都被满额缓冲卡住：必须等下游领取后才能继续，主动停下。
                stalled = True
                break
        payload = _payload(rec, sid)
        payload["backpressure_stalled"] = stalled
        return jsonify({"state": payload})


@app.post("/api/sessions/<sid>/deliver")
def deliver_session(sid: str):
    """模拟下游按原输入顺序领取一个合成向量（每位置仅一次）。"""
    with SESSION_LOCK:
        rec = _get_record(sid)
        eng: MoEEngine = rec["engine"]
        result = eng.deliver_one()
        # 向量在 JSON 中按展示精度舍入；原始精度以引擎 y 为准（核对端点仍按 float64 比对）。
        response = {
            "status": result["status"],
            "position": result["position"],
            "vector": (
                None if result["vector"] is None
                else [round(float(v), 6) for v in result["vector"]]
            ),
            "seq": result.get("seq"),
            "round_synthesized": result.get("round_synthesized"),
            "buffer": result["buffer"],
            "state": _payload(rec, sid),
        }
        return jsonify(response)


@app.post("/api/sessions/<sid>/reset")
def reset_session(sid: str):
    with SESSION_LOCK:
        rec = _get_record(sid)
        old = rec["engine"]
        eng = MoEEngine(
            old.x, old.caps, old.total_copies, buffer_limit=old.buffer_limit
        )
        rec["engine"] = eng
        rec["whatif"] = evaluate_copy_budgets(eng.x, eng.caps)
        return jsonify({"state": _payload(rec, sid)})


@app.post("/api/sessions/<sid>/verify")
def verify_session(sid: str):
    with SESSION_LOCK:
        rec = _get_record(sid)
        eng: MoEEngine = rec["engine"]
        diff = eng.max_abs_diff()
        return jsonify({
            "max_abs_diff": diff,
            "matches": bool(diff < 1e-9),
            "done": eng.done,
            "completed_tokens": sum(eng.token_done),
            "total_tokens": eng.b,
            "executed_tasks": len(eng.executed_ids),
            "total_tasks": eng.total_tasks,
            "delivered_tokens": eng.next_deliver,
            "all_delivered_once": (
                eng.next_deliver == eng.b
                and len(eng.delivery_log) == eng.b
                and sorted(r["position"] for r in eng.delivery_log) == list(range(eng.b))
            ),
        })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
