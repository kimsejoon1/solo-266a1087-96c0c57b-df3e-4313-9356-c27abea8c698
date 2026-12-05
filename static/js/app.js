/* MoE 专家并行试跑台前端（原生 JS，无外部依赖） */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const EXPERT_COLORS = ["#6366f1", "#0ea5e9", "#10b981", "#f59e0b"];
const CARD_COLORS = ["#4f46e5", "#0284c7", "#0d9488"];

let meta = null;
let state = null;
let selectedCopies = 4;
let bufferLimit = 4;
let busy = false;
let notice = "";
let lastNewTokens = new Set();
let lastDeliver = null;

/* ---------------- API ---------------- */
async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let data = null;
  try { data = await res.json(); } catch (_) { /* 非 JSON */ }
  if (!res.ok) {
    throw new Error((data && data.error) || `请求失败（HTTP ${res.status}）`);
  }
  return data;
}

function toast(msg, ms = 3600) {
  const el = $("#toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.hidden = true; }, ms);
}

/* ---------------- 特征文本解析 ---------------- */
function parseFeaturesText(text) {
  const t = (text || "").trim();
  if (!t) throw new Error("特征内容为空，请载入样例或粘贴特征");
  if (t.startsWith("[")) {
    let arr;
    try { arr = JSON.parse(t); } catch (e) { throw new Error("JSON 解析失败：" + e.message); }
    if (!Array.isArray(arr) || !arr.length) throw new Error("JSON 顶层必须是非空二维数组");
    return arr;
  }
  const lines = t.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  return lines.map((line, i) => {
    const parts = line.split(/[,\s\t;]+/).filter(Boolean);
    if (parts.length !== 8) {
      throw new Error(`第 ${i + 1} 行有 ${parts.length} 个数，固定门控要求每行 8 个数值`);
    }
    return parts.map((p) => {
      const v = Number(p);
      if (!Number.isFinite(v)) throw new Error(`第 ${i + 1} 行包含非数值内容：“${p}”`);
      return v;
    });
  });
}

function featuresToCsv(features) {
  return features.map((row) =>
    row.map((v) => {
      const n = Number(v);
      if (!Number.isFinite(n)) return "0";
      return String(Math.round(n * 1e6) / 1e6);
    }).join(", ")
  ).join("\n");
}

function readCaps() {
  const caps = [0, 1, 2].map((c) => {
    const v = Number($(`#capNum${c}`).value);
    if (!Number.isInteger(v) || v < 1 || v > 24) {
      throw new Error(`卡 ${c} 的每轮 pair 上限必须是 1~24 的整数`);
    }
    return v;
  });
  return caps;
}

function readBufferLimit(batch) {
  const v = Number($("#bufferNum").value);
  const max = batch || (meta ? meta.max_batch : 64);
  if (!Number.isInteger(v) || v < 1 || v > max) {
    throw new Error(`缓冲上限必须是 1~${max} 的整数`);
  }
  return v;
}

function setBufferInput(v, batch) {
  const max = batch || (meta ? meta.max_batch : 64);
  const clamped = Math.min(v, max);
  $("#bufferRange").max = String(Math.min(max, 24));
  $("#bufferRange").value = String(Math.min(clamped, 24));
  $("#bufferNum").max = String(max);
  $("#bufferNum").value = String(clamped);
}

function setCapInputs(caps) {
  caps.forEach((v, c) => {
    $(`#capRange${c}`).value = String(Math.min(v, 12));
    $(`#capNum${c}`).value = String(v);
    $(`#capVal${c}`).textContent = String(v);
  });
}

/* ---------------- 会话动作 ---------------- */
async function applySession({ fromSample = null } = {}) {
  if (busy) return;
  const errBox = $("#parseError");
  errBox.hidden = true;
  let features;
  try {
    features = parseFeaturesText($("#featuresText").value);
    readCaps(); // 校验
    readBufferLimit(features.length); // 校验（合法范围 1~批 token 数）
  } catch (e) {
    errBox.textContent = "⚠ " + e.message;
    errBox.hidden = false;
    return;
  }
  const caps = readCaps();
  const bufLimit = readBufferLimit(features.length);
  setBusy(true);
  try {
    const data = await api("/api/sessions", {
      method: "POST",
      body: JSON.stringify({
        features, pair_caps: caps, total_copies: selectedCopies,
        buffer_limit: bufLimit,
      }),
    });
    state = data.state;
    notice = "";
    lastNewTokens = new Set();
    lastDeliver = null;
    setBufferInput(state.buffer.limit, state.b);
    renderAll({ scrollRounds: false });
    if (fromSample) toast(`已载入${fromSample}并建立试跑（${state.b} 个 token，缓冲 ${state.buffer.limit} 席）`);
  } catch (e) {
    toast("建立试跑失败：" + e.message, 5000);
  } finally {
    setBusy(false);
  }
}

async function doStep(pauseCard = null) {
  if (busy || !state || state.done) return;
  setBusy(true);
  try {
    const data = await api(`/api/sessions/${state.session_id}/step`, {
      method: "POST",
      body: JSON.stringify({ pause_card: pauseCard }),
    });
    state = data.state;
    const last = state.rounds[state.rounds.length - 1];
    lastNewTokens = new Set(last.newly_completed_tokens);
    notice = pauseCard === null
      ? ""
      : `第 ${last.round} 轮已按要求暂停模拟卡 ${pauseCard}：该卡本轮处理 0 个 pair；卡 0/1/2 中其余卡照常派发。暂停仅持续一轮，下一次「推进一轮」即恢复。`;
    renderAll({ scrollRounds: true });
    if (state.done) {
      toast(`整批完成：共 ${state.round_no} 轮，输出已与单机前向核对`);
    }
  } catch (e) {
    toast("推进失败：" + e.message, 5000);
    if (e.message.includes("404") || e.message.includes("会话不存在")) {
      state = null;
      renderAll();
    }
  } finally {
    setBusy(false);
  }
}

async function doRunAll() {
  if (busy || !state || state.done) return;
  setBusy(true);
  try {
    const data = await api(`/api/sessions/${state.session_id}/run`, { method: "POST" });
    state = data.state;
    notice = "";
    const last = state.rounds[state.rounds.length - 1];
    lastNewTokens = new Set(last.newly_completed_tokens || []);
    renderAll({ scrollRounds: true });
    if (data.backpressure_stalled) {
      toast(`缓冲满额：各卡已空转等待，请先在下游领取向量再继续（已推进到第 ${state.round_no} 轮）`, 5200);
    } else {
      toast(`运行完成：${state.round_no} 轮，${state.integrity.executed} 项贡献各执行一次`);
    }
  } catch (e) {
    toast("运行失败：" + e.message, 5000);
  } finally {
    setBusy(false);
  }
}

async function doDeliver() {
  if (busy || !state) return;
  setBusy(true);
  try {
    const r = await api(`/api/sessions/${state.session_id}/deliver`, { method: "POST" });
    state = r.state;
    lastDeliver = r;
    renderAll({ scrollRounds: false });
    if (r.status === "delivered") {
      toast(`已领取位置 #${r.position}（第 ${r.seq} 次交付），缓冲腾出一席`);
    } else if (r.status === "waiting") {
      toast(`轮到位置 #${r.position}，但尚未合成：请先推进轮次，本轮不占用/释放缓冲`, 5200);
    } else if (r.status === "exhausted") {
      toast("全部位置均已交付，每个位置仅一次");
    }
  } catch (e) {
    toast("领取失败：" + e.message, 5000);
  } finally {
    setBusy(false);
  }
}

async function doReset() {
  if (busy || !state) return;
  setBusy(true);
  try {
    const data = await api(`/api/sessions/${state.session_id}/reset`, { method: "POST" });
    state = data.state;
    notice = "";
    lastNewTokens = new Set();
    lastDeliver = null;
    setBufferInput(state.buffer.limit, state.b);
    renderAll({ scrollRounds: false });
    toast("已按当前配置重置进度（缓冲与交付游标一并清空）");
  } catch (e) {
    toast("重置失败：" + e.message, 5000);
  } finally {
    setBusy(false);
  }
}

async function doVerify() {
  if (!state) return;
  const box = $("#verifyBox");
  box.className = "verify-box";
  box.textContent = "正在重新运行不限额单机参考前向并比对…";
  try {
    const r = await api(`/api/sessions/${state.session_id}/verify`, { method: "POST" });
    renderVerifyResult(r);
  } catch (e) {
    box.className = "verify-box mismatch";
    box.textContent = "核对失败：" + e.message;
  }
}

function setBusy(v) {
  busy = v;
  ["#applyBtn", "#stepBtn", "#pause0Btn", "#pause1Btn", "#pause2Btn", "#runBtn", "#resetBtn", "#verifyBtn", "#deliverBtn"]
    .forEach((sel) => { const el = $(sel); if (el) el.disabled = v; });
  $("#applyBtn").textContent = v ? "处理中…" : "应用配置并重建试跑";
  renderControl();
  // 领取按钮的禁用还要考虑“是否已全部交付”，按最新交付状态重算一次。
  if (state) renderDelivery();
}

/* ---------------- 渲染 ---------------- */
function fmt(v, n = 3) {
  if (v === null || v === undefined) return "—";
  return Number(v).toFixed(n);
}

function renderAll(opts = {}) {
  renderControl();
  renderRouting();
  renderPlacement();
  renderWhatif();
  renderRounds(opts.scrollRounds);
  renderTokens();
  renderDelivery();
  renderVerifyAuto();
  renderIntegrity();
  renderConfigSummary();
  renderPauseBanner();
}

function renderConfigSummary() {
  if (!state) { $("#configSummary").textContent = "正在初始化…"; return; }
  $("#configSummary").innerHTML =
    `B=${state.b} token × 维度 ${state.dim}｜top-2 贡献任务 <b>${2 * state.b}</b> 项｜` +
    `卡上限 [${state.pair_caps.join(", ")}]｜总份数 ${state.total_copies}｜` +
    `缓冲上限 <b>${state.buffer.limit}</b> 席`;
}

function renderPauseBanner() {
  const el = $("#pauseBanner");
  if (notice) { el.hidden = false; el.textContent = "⏸ " + notice; }
  else { el.hidden = true; el.textContent = ""; }
}

function renderControl() {
  if (!state) {
    $("#roundNo").textContent = "0";
    const pill = $("#runStatus");
    pill.className = "status-pill status-idle";
    pill.textContent = "初始化中";
    return;
  }
  $("#roundNo").textContent = String(state.round_no);
  const pill = $("#runStatus");
  const last = state.rounds[state.rounds.length - 1];
  if (state.done) {
    pill.className = "status-pill status-done";
    pill.textContent = `✓ 整批完成 · ${state.round_no} 轮`;
  } else if (state.round_no === 0) {
    pill.className = "status-pill status-idle";
    pill.textContent = "待推进";
  } else if (last && last.paused_card !== null && last.paused_card !== undefined) {
    pill.className = "status-pill status-paused";
    pill.textContent = `第 ${state.round_no} 轮 · 卡 ${last.paused_card} 暂停`;
  } else {
    pill.className = "status-pill status-running";
    pill.textContent = `进行中 · 第 ${state.round_no} 轮`;
  }

  const total = state.integrity.total_tasks;
  const done = state.integrity.executed;
  $("#pairProgressBar").style.width = `${total ? (100 * done / total) : 0}%`;
  $("#pairProgressText").textContent = `${done} / ${total}`;
  const tTotal = state.b;
  const tDone = state.tokens.filter((t) => t.done).length;
  $("#tokenProgressBar").style.width = `${tTotal ? (100 * tDone / tTotal) : 0}%`;
  $("#tokenProgressText").textContent = `${tDone} / ${tTotal}`;

  const finished = state.done;
  $("#stepBtn").disabled = busy || finished;
  ["#pause0Btn", "#pause1Btn", "#pause2Btn"].forEach((sel) => { $(sel).disabled = busy || finished; });
  $("#runBtn").disabled = busy || finished;
  $("#resetBtn").disabled = busy || !state;
  $("#verifyBtn").disabled = busy || !state;
}

function renderRouting() {
  if (!state) return;
  const { load, top1_counts } = state.routing;
  const totalPairs = load.reduce((a, b) => a + b, 0);
  const maxLoad = Math.max(...load, 1);
  const top1Expert = top1_counts.indexOf(Math.max(...top1_counts));
  const top1Share = top1_counts[top1Expert] / state.b;
  $("#skewHint").textContent =
    `Top-1 最集中：专家 ${top1Expert} 占 ${top1_counts[top1Expert]}/${state.b}（${(100 * top1Share).toFixed(0)}%）`;
  $("#routingBars").innerHTML = load.map((n, e) => `
    <div class="route-row">
      <div class="route-label">
        <span class="exp-chip" style="background:${EXPERT_COLORS[e]}">E${e}</span>专家 ${e}
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${(100 * n / maxLoad).toFixed(1)}%;background:${EXPERT_COLORS[e]}"></div></div>
      <div class="route-nums">pair ${n} · top1 ${top1_counts[e]}<br><span class="muted">${(100 * n / totalPairs).toFixed(1)}% of ${totalPairs}</span></div>
    </div>`).join("");
  $("#routingFoot").textContent =
    `每个 token 选 top-2，共 ${totalPairs} 个 token-专家对任务；门控温度 ${state.gate_temperature}，权重为 top-2 内 softmax。`;
}

function renderPlacement() {
  if (!state) return;
  const shards = state.home_shards || {};
  $("#placementMap").innerHTML = [0, 1, 2].map((c) => {
    const experts = state.card_experts[String(c)] || [];
    const copies = experts.map((e) => {
      const shardN = shards[String(e)] && shards[String(e)][String(c)] != null ? shards[String(e)][String(c)] : null;
      return `<span class="copy-chip" style="--ec:${EXPERT_COLORS[e]}">
        <span>E${e}</span><small>${shardN == null ? "权重份" : `分片 ${shardN} 对`}</small>
      </span>`;
    }).join("");
    const empties = [];
    for (let k = experts.length; k < 2; k++) empties.push(`<span class="copy-empty">空位（≤2 份/卡）</span>`);
    const shardLine = experts.map((e) => {
      const n = shards[String(e)] && shards[String(e)][String(c)];
      return n != null ? `E${e}→${n}` : null;
    }).filter(Boolean).join(" · ");
    return `
      <div class="gpu-card" style="--cc:${CARD_COLORS[c]}">
        <div class="gpu-head">
          <span class="gpu-name">模拟卡 ${c}</span>
          <span class="gpu-cap">每轮上限 ${state.pair_caps[c]} pair</span>
        </div>
        <div class="gpu-copies">${copies}${empties.join("")}</div>
        <div class="gpu-foot">
          <span>驻留 ${experts.length}/2 份 · 累计处理 ${state.card_totals[c]} 对</span>
          <span class="gpu-shards">归属分片：${shardLine || "—"}</span>
        </div>
      </div>`;
  }).join("");
}

function renderWhatif() {
  if (!state || !state.whatif) { $("#whatifBox").textContent = "—"; return; }
  const maxR = Math.max(...state.whatif.map((w) => w.rounds), 1);
  $("#whatifBox").innerHTML = state.whatif.map((w) => {
    const cur = w.total_copies === state.total_copies;
    const cards = w.card_totals.join("/");
    const idle = w.unused_slots.join("/");
    return `
      <div class="wi-row ${cur ? "current" : ""}">
        <div class="wi-c">${w.total_copies}份${cur ? "<br><span class='muted' style='font-size:10px'>当前</span>" : ""}</div>
        <div class="wi-mid">
          <div class="wi-rounds"><b>${w.rounds}</b> 轮完成 · 提速 ×${w.speedup_vs_c4} · 轮数 ${w.round_reduction_pct >= 0 ? "−" : "+"}${Math.abs(w.round_reduction_pct)}%</div>
          <div class="wi-bar"><i style="width:${(100 * w.rounds / maxR).toFixed(1)}%"></i></div>
          <div class="wi-sub">各卡处理 ${cards}｜空闲槽位 ${idle}</div>
        </div>
        <div class="wi-right">
          <span class="wi-speed">利用率 ${(w.card_utilization.reduce((a, b) => a + b, 0) / 3 * 100).toFixed(0)}%</span>
          <button type="button" class="btn btn-ghost wi-adopt" data-adopt-copies="${w.total_copies}">采用此份数</button>
        </div>
      </div>`;
  }).join("");
  $$("[data-adopt-copies]", $("#whatifBox")).forEach((btn) => {
    btn.addEventListener("click", async () => {
      selectedCopies = Number(btn.dataset.adoptCopies);
      syncCopiesSeg();
      await applySession();
    });
  });
}

function cardCellHtml(report, c) {
  const cr = report.cards[c];
  if (cr.paused) {
    return `<td><div class="cell-count cell-paused">暂停 · 0</div><div class="cell-cap">上限 ${cr.cap} · 队列余 ${cr.remaining}</div></td>`;
  }
  const splits = Object.entries(cr.per_expert)
    .filter(([, n]) => n > 0)
    .map(([e, n]) => `<span class="split-chip" style="background:${EXPERT_COLORS[Number(e)]}">E${e}×${n}</span>`)
    .join("");
  const stall = cr.stalled
    ? `<div class="cell-cap cell-stall">缓冲满 · 空转等领取</div>` : "";
  return `<td>
    <div><span class="cell-count">${cr.processed}</span><span class="cell-cap"> / ${cr.cap}</span></div>
    <div class="expert-split">${splits || `<span class="muted" style="font-size:11px">无任务</span>`}</div>
    ${stall}
  </td>`;
}

function renderRounds(scrollToBottom = false) {
  const tbody = $("#roundTbody");
  const empty = $("#roundEmpty");
  if (!state || !state.rounds.length) {
    tbody.innerHTML = "";
    empty.style.display = "block";
    return;
  }
  empty.style.display = "none";
  const wrap = $("#roundTableWrap");
  const nearBottom = wrap.scrollTop + wrap.clientHeight > wrap.scrollHeight - 140;
  tbody.innerHTML = state.rounds.map((r) => {
    let eventTag;
    if (r.paused_card !== null && r.paused_card !== undefined) {
      eventTag = `<span class="tag tag-warn">⏸ 暂停卡 ${r.paused_card}</span>`;
    } else if (r.processed === 0 && !r.done) {
      eventTag = `<span class="tag tag-stall">🟠 缓冲背压空转</span>`;
    } else if (r.done) {
      eventTag = `<span class="tag tag-done">✓ 本轮收尾</span>`;
    } else {
      eventTag = `<span class="tag tag-ok">正常派发</span>`;
    }
    const newTokens = (r.newly_completed_tokens || []).map((i) => `<span class="tok-idx">#${i}</span>`).join("")
      || `<span class="muted">—</span>`;
    const admitted = (r.newly_admitted_tokens || []).map((i) => `<span class="tok-idx tok-admit">#${i}</span>`).join("")
      || `<span class="muted">—</span>`;
    const buf = r.buffer || {};
    const bufCell = `<span class="cell-count ${buf.full ? "buf-full" : ""}">${buf.used ?? "—"}/${buf.limit ?? "—"}</span>`
      + (r.blocked_by_buffer ? `<div class="cell-cap">背压跳过 ${r.blocked_by_buffer} 槽</div>` : "");
    const detail = r.cards.map((cr) => {
      const chips = cr.tasks.map((t) => `
        <span class="task-chip" title="任务 ${t.task_id}：位置 ${t.token} → 专家 ${t.expert}，门控权重 ${t.weight}，输出范数 ${t.out_norm}">
          T${t.task_id} <b>#${t.token}</b>→<span class="te" style="color:${EXPERT_COLORS[t.expert]}">E${t.expert}</span>
          w=${fmt(t.weight, 3)} ‖y‖=${fmt(t.out_norm, 2)}
        </span>`).join("");
      const stallNote = cr.stalled
        ? `<div class="stall-note">缓冲满：剩余任务均属未占位 token，本轮 ${cr.blocked_by_buffer} 个槽位空转，等待下游领取</div>` : "";
      return `<div class="task-group">
        <h4>模拟卡 ${cr.card}${cr.paused ? "（本轮暂停）" : ` · 处理 ${cr.processed}/${cr.cap}`}</h4>
        ${chips || `<span class="muted" style="font-size:12px">${cr.paused ? "该卡本轮未执行任务，任务保留在队列" : "本轮无派发任务"}</span>`}
        ${stallNote}
      </div>`;
    }).join("");
    return `
      <tr class="round-main" data-toggle-detail="${r.round}">
        <td><span class="round-no">R${r.round}</span></td>
        <td>${eventTag}</td>
        ${cardCellHtml(r, 0)}
        ${cardCellHtml(r, 1)}
        ${cardCellHtml(r, 2)}
        <td><span class="cell-count">${r.processed}</span></td>
        <td><span class="cell-count">${r.cumulative_done}</span><span class="cell-cap">/${r.total_tasks}</span></td>
        <td><div class="new-tokens">${admitted}</div></td>
        <td><div class="new-tokens">${newTokens}</div></td>
        <td>${bufCell}</td>
      </tr>
      <tr class="detail-row" id="detail-${r.round}" hidden><td colspan="10">
        <div class="task-groups">${detail}</div>
      </td></tr>`;
  }).join("");
  if (scrollToBottom || nearBottom) wrap.scrollTop = wrap.scrollHeight;
}

function renderTokens() {
  if (!state) { $("#tokenGrid").innerHTML = ""; return; }
  $("#tokenGrid").innerHTML = state.tokens.map((t) => {
    let statusCls;
    let statusTxt;
    if (t.delivered) {
      statusCls = "st-delivered";
      statusTxt = "✓ 已领取";
    } else if (t.done) {
      statusCls = "st-done";
      statusTxt = "已合成·待领取";
    } else if (t.admitted || t.slots.some((s) => s)) {
      statusCls = "st-partial";
      statusTxt = t.slots.some((s) => s) ? "已占位 · 1/2 贡献" : "已占位·等待贡献";
    } else {
      statusCls = "st-wait";
      statusTxt = "等待派发";
    }
    const routes = t.top2.map((e, r) => {
      const slot = t.slots[r];
      return `<div class="contrib-row ${slot ? "ready" : ""}">
        <span class="contrib-dot" style="background:${EXPERT_COLORS[e]}"></span>
        <span class="contrib-name" style="color:${EXPERT_COLORS[e]}">E${e}</span>
        <span class="contrib-w">w=${fmt(t.weights[r], 3)}</span>
        <span class="contrib-meta">${slot
          ? `卡${slot.card} · R${slot.round}<br>‖专家输出‖=${fmt(slot.out_norm, 2)}`
          : "贡献未到"}</span>
      </div>`;
    }).join("");
    let outHtml = `<div class="tok-wait">两个专家结果收齐后，按门控权重合成 y#${t.index}</div>`;
    if (t.done && t.output) {
      const vals = t.output;
      const maxAbs = Math.max(...vals.map((v) => Math.abs(v)), 1e-9);
      const bars = vals.map((v, k) =>
        `<div class="out-bar" style="height:${Math.max(3, 100 * Math.abs(v) / maxAbs).toFixed(1)}%;background:${v >= 0 ? "linear-gradient(180deg,#34d399,#059669)" : "linear-gradient(180deg,#fca5a5,#dc2626)"}" title="y[${k}]=${v}"></div>`
      ).join("");
      outHtml = `<div class="tok-out">
        <div class="out-bars">${bars}</div>
        <div class="out-vec">y = [${vals.map((v) => fmt(v, 3)).join(", ")}]</div>
      </div>`;
    }
    const flash = lastNewTokens.has(t.index) ? "flash" : "";
    return `<div class="tok-card ${t.done ? "done" : ""} ${t.delivered ? "delivered" : ""} ${flash}">
      <div class="tok-head">
        <span class="tok-idx-label">输入位置 #${t.index}</span>
        <span class="tok-status ${statusCls}">${statusTxt}</span>
      </div>
      <div class="tok-routes">${routes}</div>
      ${outHtml}
    </div>`;
  }).join("");
}

function renderDelivery() {
  if (!state) return;
  const buf = state.buffer;
  const del = state.delivery;

  $("#bufferUsed").textContent = String(buf.used);
  $("#bufferLimit").textContent = String(buf.limit);
  const pct = buf.limit ? (100 * buf.used / buf.limit) : 0;
  const fill = $("#bufferFill");
  fill.style.width = `${pct}%`;
  fill.className = "buffer-fill" + (buf.full ? " full" : "");

  const headPos = buf.next_deliver < state.b ? `#${buf.next_deliver}` : "—";
  $("#bufferMeta").innerHTML =
    `<span>下一个可占位位置：<b>${buf.next_admit < state.b ? "#" + buf.next_admit : "无（全部已占位）"}</b></span>` +
    `<span>队首待交付：<b>${headPos}</b></span>` +
    `<span>已交付：<b>${del.delivered_count}/${del.total}</b></span>` +
    (buf.full ? `<span class="buf-warn">⚠ 缓冲满额：新 token 任务留队，等下游领取</span>` : "");

  // 每个位置的缓冲状态格：未占位 / 已占用（合成与否）/ 已领取
  $("#bufferPositions").innerHTML = state.tokens.map((t) => {
    let cls = "bp-cell";
    let label;
    if (t.delivered) { cls += " bp-delivered"; label = "✓"; }
    else if (t.done) { cls += " bp-synth"; label = "合成"; }
    else if (t.admitted) { cls += " bp-occupied"; label = "占位"; }
    else { cls += " bp-empty"; label = "·"; }
    return `<span class="${cls}" title="位置 #${t.index}：${label}">#${t.index}<br><b>${label}</b></span>`;
  }).join("");

  // 游标与领取结果
  const nextPos = del.next_position === null || del.next_position === undefined ? null : del.next_position;
  $("#deliverCursors").innerHTML =
    `<span class="cursor-pill">下次领取位置：<b>${nextPos === null ? "已全部交付" : "#" + nextPos}</b></span>` +
    `<span class="cursor-pill">已交付 <b>${del.delivered_count}</b> / ${del.total}（每位置仅一次）</span>`;

  const box = $("#deliverResult");
  if (lastDeliver && lastDeliver.status === "delivered") {
    const v = lastDeliver.vector || [];
    box.className = "deliver-result ok";
    box.innerHTML = `<div class="dr-head">✅ 刚领取位置 <b>#${lastDeliver.position}</b>
        <span class="muted">（第 ${lastDeliver.seq} 次交付，合成于 R${lastDeliver.round_synthesized ?? "—"}）</span></div>
      <div class="dr-vec">y = [${v.map((x) => fmt(x, 4)).join(", ")}]</div>`;
  } else if (lastDeliver && lastDeliver.status === "waiting") {
    box.className = "deliver-result waiting";
    box.innerHTML = `<div class="dr-head">⏳ 轮到位置 <b>#${lastDeliver.position}</b>，但该位置尚未合成</div>
      <div class="muted">请先「推进一轮 / 运行至完成」；本次领取不改变缓冲。</div>`;
  } else if (lastDeliver && lastDeliver.status === "exhausted") {
    box.className = "deliver-result ok";
    box.innerHTML = `<div class="dr-head">✅ 全部 ${del.total} 个位置均已按序交付，每个位置恰好一次</div>`;
  } else if (del.last) {
    const v = del.last.vector || [];
    box.className = "deliver-result ok";
    box.innerHTML = `<div class="dr-head">最近领取位置 <b>#${del.last.position}</b>
        <span class="muted">（第 ${del.last.seq} 次，R${del.last.round_synthesized ?? "—"}）</span></div>
      <div class="dr-vec">y = [${v.map((x) => fmt(x, 4)).join(", ")}]</div>`;
  } else {
    box.className = "deliver-result";
    box.textContent = "尚未领取。";
  }

  const btn = $("#deliverBtn");
  btn.disabled = busy || del.delivered_count >= del.total;
  btn.textContent = del.delivered_count >= del.total
    ? "✅ 已全部交付"
    : `📥 下游领取位置 #${nextPos === null ? "" : nextPos}（按输入顺序）`;
}

function renderVerifyAuto() {
  if (!state) return;
  const box = $("#verifyBox");
  if (state.done && state.final_diff !== null && state.final_diff !== undefined) {
    renderVerifyResult({
      max_abs_diff: state.final_diff,
      matches: state.final_diff < 1e-9,
      done: true,
      completed_tokens: state.b,
      total_tokens: state.b,
      executed_tasks: state.integrity.executed,
      total_tasks: state.integrity.total_tasks,
    });
  } else {
    box.className = "verify-box";
    box.innerHTML = `进度 ${state.integrity.executed}/${state.integrity.total_tasks} 项贡献；整批完成后将自动与不限额单机前向比对。`;
  }
}

function renderVerifyResult(r) {
  const box = $("#verifyBox");
  if (r.matches) {
    box.className = "verify-box match";
    box.innerHTML = `<span class="verify-icon">✅</span>
      <span>最终输出与<b>不限额单机前向</b>一致（${r.completed_tokens}/${r.total_tokens} 个位置全部合成）</span>
      <span class="diff-num">max|Δy| = ${Number(r.max_abs_diff).toExponential(2)}</span>`;
  } else if (r.done) {
    box.className = "verify-box mismatch";
    box.innerHTML = `<span class="verify-icon">❌</span><span>发现不一致：max|Δy| = ${Number(r.max_abs_diff).toExponential(3)}</span>`;
  } else {
    box.className = "verify-box";
    box.innerHTML = `当前未完成（${r.completed_tokens}/${r.total_tokens}），部分输出仍为零；完成后再核对。当前 max|Δy| = ${Number(r.max_abs_diff).toExponential(2)}`;
  }
}

function renderIntegrity() {
  if (!state) { $("#integrityBox").innerHTML = ""; return; }
  const ig = state.integrity;
  $("#integrityBox").innerHTML = `
    <span class="integrity-pill ${ig.no_duplicate ? "ok" : ""}">任务总数 ${ig.total_tasks}</span>
    <span class="integrity-pill">已执行 ${ig.executed}</span>
    <span class="integrity-pill ${ig.no_duplicate ? "ok" : ""}">唯一任务 id ${ig.unique_executed}</span>
    <span class="integrity-pill ${ig.all_once ? "ok" : ""}">${ig.all_once ? "✓ 每项贡献恰好一次" : "尚未完成/存在重复"}</span>
    <span class="integrity-pill ${ig.all_delivered_once ? "ok" : ""}">${ig.all_delivered_once ? "✓ 每位置恰好交付一次" : `已交付 ${state.delivery.delivered_count}/${state.b}`}</span>
    <span class="integrity-pill">各卡累计处理 ${state.card_totals.join(" / ")}</span>`;
}

function syncCopiesSeg() {
  $$("#copiesSeg .seg").forEach((b) => b.classList.toggle("active", Number(b.dataset.copies) === selectedCopies));
}

/* ---------------- 事件绑定 ---------------- */
function bindEvents() {
  $$(".btn-sample").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.sample;
      const s = meta.samples.find((x) => x.id === id);
      if (!s) return;
      $("#featuresText").value = featuresToCsv(s.features);
      // 切换样例后批大小变化，把缓冲输入收敛到新批次的合法范围（保留当前期望值）。
      setBufferInput(Number($("#bufferNum").value) || meta.default_buffer_limit, s.count);
      applySession({ fromSample: s.name });
    });
  });

  $$("#copiesSeg .seg").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedCopies = Number(btn.dataset.copies);
      syncCopiesSeg();
    });
  });

  [0, 1, 2].forEach((c) => {
    const range = $(`#capRange${c}`);
    const num = $(`#capNum${c}`);
    const val = $(`#capVal${c}`);
    range.addEventListener("input", () => {
      num.value = range.value;
      val.textContent = range.value;
    });
    num.addEventListener("input", () => {
      const v = Number(num.value);
      if (Number.isInteger(v) && v >= 1 && v <= 24) {
        range.value = String(Math.min(v, 12));
        val.textContent = String(v);
      } else {
        val.textContent = num.value || "?";
      }
    });
  });

  $("#applyBtn").addEventListener("click", () => applySession());
  $("#stepBtn").addEventListener("click", () => doStep(null));
  $("#pause0Btn").addEventListener("click", () => doStep(0));
  $("#pause1Btn").addEventListener("click", () => doStep(1));
  $("#pause2Btn").addEventListener("click", () => doStep(2));
  $("#runBtn").addEventListener("click", doRunAll);
  $("#resetBtn").addEventListener("click", doReset);
  $("#verifyBtn").addEventListener("click", doVerify);
  $("#deliverBtn").addEventListener("click", doDeliver);

  // 缓冲上限滑块与数字框联动（上限随当前批 token 数收敛）。
  const bufRange = $("#bufferRange");
  const bufNum = $("#bufferNum");
  bufRange.addEventListener("input", () => { bufNum.value = bufRange.value; });
  bufNum.addEventListener("input", () => {
    const v = Number(bufNum.value);
    const max = Number(bufNum.max || 64);
    if (Number.isInteger(v) && v >= 1 && v <= max) {
      bufRange.value = String(Math.min(v, 24));
    }
  });

  $("#roundTbody").addEventListener("click", (ev) => {
    const main = ev.target.closest("[data-toggle-detail]");
    if (!main) return;
    const r = main.dataset.toggleDetail;
    const detail = $(`#detail-${r}`);
    if (detail) detail.hidden = !detail.hidden;
  });

  $("#featuresText").addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") applySession();
  });
}

/* ---------------- 启动 ---------------- */
(async function init() {
  try {
    meta = await api("/api/meta");
    setCapInputs(meta.default_pair_caps);
    selectedCopies = meta.default_total_copies;
    bufferLimit = meta.default_buffer_limit;
    syncCopiesSeg();
    const skewed = meta.samples.find((s) => s.id === "skewed") || meta.samples[0];
    $("#featuresText").value = featuresToCsv(skewed.features);
    setBufferInput(bufferLimit, skewed.count);
    bindEvents();
    await applySession();
  } catch (e) {
    $("#configSummary").textContent = "初始化失败：" + e.message;
    toast("初始化失败：" + e.message, 8000);
  }
})();
