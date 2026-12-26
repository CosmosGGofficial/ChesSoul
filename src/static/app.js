/* ChesSoul Grandmaster Studio frontend controller (zero dependencies / zero CDN) */
(function () {
  "use strict";

  const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
  const RANKS = ["8", "7", "6", "5", "4", "3", "2", "1"];
  const FIGURE_META = [
    { file: "model_comparison.png", caption: "6-Model Comparison (NLL, Top-1, Time MAE)" },
    { file: "time_trouble_calibration.png", caption: "Time-Trouble Calibration (CPL Error & Quiet KL)" },
    { file: "think_time_pacing.png", caption: "Think-Time Pacing Calibration" },
    { file: "training_curves.png", caption: "Training & Validation Convergence" },
  ];

  const params = new URLSearchParams(window.location.search);
  const urlInstant = params.get("instant") === "1";

  const state = {
    gameId: null,
    gameState: null,
    flipped: false,
    selectedSq: null,
    legalTargets: new Map(), // dst -> array of full UCI strings (handles promotions)
    busy: false,
    lastMagnusTurn: null,
    turnStartedAt: performance.now(),
    clockTimer: null,
    pacingCancel: null,
    authenticPacing: !urlInstant,
    drag: null,
    cfTimer: null,
    evalLoaded: false,
  };

  const els = {
    board: document.getElementById("chessboard"),
    colorSelect: document.getElementById("color-select"),
    tcSelect: document.getElementById("tc-select"),
    tempSlider: document.getElementById("temp-slider"),
    tempValue: document.getElementById("temp-value"),
    tempGreedyBtn: document.getElementById("temp-greedy-btn"),
    pacingToggle: document.getElementById("pacing-toggle"),
    newGameBtn: document.getElementById("new-game-btn"),
    flipBtn: document.getElementById("flip-btn"),
    undoBtn: document.getElementById("undo-btn"),
    resignBtn: document.getElementById("resign-btn"),
    copyPgnBtn: document.getElementById("copy-pgn-btn"),
    downloadPgnBtn: document.getElementById("download-pgn-btn"),
    statusBar: document.getElementById("status-bar"),
    topClock: document.getElementById("top-clock"),
    bottomClock: document.getElementById("bottom-clock"),
    topName: document.getElementById("top-name"),
    topTag: document.getElementById("top-tag"),
    topAvatar: document.getElementById("top-avatar"),
    bottomName: document.getElementById("bottom-name"),
    bottomTag: document.getElementById("bottom-tag"),
    bottomAvatar: document.getElementById("bottom-avatar"),
    thinkingBanner: document.getElementById("thinking-banner"),
    thinkingText: document.getElementById("thinking-text"),
    skipWaitBtn: document.getElementById("skip-wait-btn"),
    promoModal: document.getElementById("promo-modal"),
    promoChoices: document.getElementById("promo-choices"),
    overrideBadge: document.getElementById("override-badge"),
    xrayMove: document.getElementById("xray-move"),
    xrayThink: document.getElementById("xray-think"),
    xrayCpl: document.getElementById("xray-cpl"),
    xrayPrior: document.getElementById("xray-prior"),
    gateVal: document.getElementById("gate-val"),
    gateBar: document.getElementById("gate-bar"),
    sharpVal: document.getElementById("sharp-val"),
    sharpBar: document.getElementById("sharp-bar"),
    wdlVal: document.getElementById("wdl-val"),
    wdlW: document.getElementById("wdl-w"),
    wdlD: document.getElementById("wdl-d"),
    wdlL: document.getElementById("wdl-l"),
    xrayBucket: document.getElementById("xray-bucket"),
    thinkCurve: document.getElementById("think-time-curve"),
    cfSlider: document.getElementById("counterfactual-clock"),
    cfReadout: document.getElementById("cf-clock-readout"),
    cfSummary: document.getElementById("cf-summary"),
    cfBadge: document.getElementById("cf-badge"),
    candTbody: document.getElementById("candidate-tbody"),
    movelogTbody: document.getElementById("movelog-tbody"),
    plyCount: document.getElementById("ply-count"),
    evalMeta: document.getElementById("eval-meta"),
    evalEmpty: document.getElementById("eval-empty"),
    evalTableWrap: document.getElementById("eval-table-wrap"),
    evalTbody: document.getElementById("eval-tbody"),
    figuresGrid: document.getElementById("figures-grid"),
    lightbox: document.getElementById("lightbox"),
    lightboxClose: document.getElementById("lightbox-close"),
    lightboxImg: document.getElementById("lightbox-img"),
    lightboxCaption: document.getElementById("lightbox-caption"),
  };

  function parseFenPieces(fen) {
    const map = {};
    const placement = (fen || "").split(" ")[0] || "";
    const rows = placement.split("/");
    for (let r = 0; r < rows.length && r < 8; r++) {
      let c = 0;
      for (const ch of rows[r]) {
        if (ch >= "1" && ch <= "8") {
          c += Number(ch);
        } else {
          const sq = FILES[c] + RANKS[r];
          map[sq] = ch;
          c += 1;
        }
      }
    }
    return map;
  }

  function isOwnPiece(pieceChar, color) {
    if (!pieceChar) return false;
    return color === "white" ? pieceChar === pieceChar.toUpperCase() : pieceChar === pieceChar.toLowerCase();
  }

  function formatClock(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    if (s < 20) {
      return `${mins}:${rem.toFixed(1).padStart(4, "0")}`;
    }
    return `${mins}:${String(Math.floor(rem)).padStart(2, "0")}`;
  }

  function setStatus(text) {
    els.statusBar.textContent = text;
  }

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function activeOrientation() {
    const base = state.gameState && state.gameState.human_color === "black" ? "black" : "white";
    if (!state.flipped) return base;
    return base === "white" ? "black" : "white";
  }

  function computeLegalTargetsFrom(srcSq) {
    const targets = new Map();
    if (!state.gameState || state.gameState.game_over) return targets;
    const moves = state.gameState.legal_moves || [];
    for (const uci of moves) {
      if (uci.slice(0, 2) === srcSq) {
        const dst = uci.slice(2, 4);
        if (!targets.has(dst)) targets.set(dst, []);
        targets.get(dst).push(uci);
      }
    }
    return targets;
  }

  function renderStrips() {
    if (!state.gameState) return;
    const orient = activeOrientation();
    const topColor = orient === "white" ? "black" : "white";
    const bottomColor = orient;

    const assignStrip = (side, nameEl, tagEl, avatarEl, clockEl) => {
      const isMagnus = side === state.gameState.magnus_color;
      nameEl.textContent = isMagnus ? "Magnus Carlsen (ChesSoul)" : "You";
      tagEl.textContent = isMagnus
        ? `Playing ${side[0].toUpperCase() + side.slice(1)} · Allie 2.2 + Reranker`
        : `Playing ${side[0].toUpperCase() + side.slice(1)}`;
      avatarEl.textContent = isMagnus ? "MC" : "YOU";
      avatarEl.className = `avatar ${isMagnus ? "avatar-magnus" : "avatar-human"}`;

      const clkVal = side === "white" ? state.gameState.clocks.white : state.gameState.clocks.black;
      clockEl.textContent = formatClock(clkVal);
      clockEl.classList.toggle("active", !state.gameState.game_over && state.gameState.turn === side);
      clockEl.classList.toggle("low", clkVal < 15);
    };

    assignStrip(topColor, els.topName, els.topTag, els.topAvatar, els.topClock);
    assignStrip(bottomColor, els.bottomName, els.bottomTag, els.bottomAvatar, els.bottomClock);
  }

  function renderBoard() {
    const orient = activeOrientation();
    els.board.setAttribute("data-orientation", orient);
    const pieces = state.gameState ? parseFenPieces(state.gameState.fen) : {};
    const lastMove = state.gameState ? state.gameState.last_move : null;
    const lastSrc = lastMove ? lastMove.slice(0, 2) : null;
    const lastDst = lastMove ? lastMove.slice(2, 4) : null;
    const checkSq = state.gameState ? state.gameState.check_square : null;

    const fileOrder = orient === "white" ? FILES : [...FILES].reverse();
    const rankOrder = orient === "white" ? RANKS : [...RANKS].reverse();

    const frag = document.createDocumentFragment();
    for (let rIdx = 0; rIdx < 8; rIdx++) {
      for (let fIdx = 0; fIdx < 8; fIdx++) {
        const file = fileOrder[fIdx];
        const rank = rankOrder[rIdx];
        const sq = file + rank;
        const origFile = FILES.indexOf(file);
        const origRank = Number(rank) - 1;
        const isLight = (origFile + origRank) % 2 === 1;

        const cell = document.createElement("div");
        cell.className = `square ${isLight ? "light" : "dark"}`;
        cell.setAttribute("data-square", sq);
        cell.setAttribute("role", "gridcell");
        cell.setAttribute("aria-label", sq);

        if (sq === lastSrc || sq === lastDst) cell.classList.add("last-move");
        if (sq === state.selectedSq) cell.classList.add("selected");
        if (sq === checkSq) cell.classList.add("in-check");
        if (state.legalTargets.has(sq)) {
          cell.classList.add(pieces[sq] ? "legal-capture" : "legal-dot");
        }

        if (fIdx === 0) {
          const rLbl = document.createElement("span");
          rLbl.className = "coord-rank";
          rLbl.textContent = rank;
          cell.appendChild(rLbl);
        }
        if (rIdx === 7) {
          const fLbl = document.createElement("span");
          fLbl.className = "coord-file";
          fLbl.textContent = file;
          cell.appendChild(fLbl);
        }

        const p = pieces[sq];
        if (p) {
          const wrap = document.createElement("div");
          wrap.className = "piece-wrap";
          wrap.setAttribute("data-piece", p);
          wrap.innerHTML = window.ChesSoulPieces.svgForPiece(p);
          cell.appendChild(wrap);
        }

        frag.appendChild(cell);
      }
    }
    els.board.innerHTML = "";
    els.board.appendChild(frag);
    renderStrips();
    if (state.gameState) {
      els.undoBtn.disabled = state.busy || !state.gameState.can_undo;
      els.resignBtn.disabled = state.busy || state.gameState.game_over;
    }
  }

  function renderMoveLog() {
    if (!state.gameState || !state.gameState.move_log || state.gameState.move_log.length === 0) {
      els.movelogTbody.innerHTML = '<tr><td colspan="3" class="muted-cell">No moves played yet.</td></tr>';
      els.plyCount.textContent = "0 plies";
      return;
    }
    const log = state.gameState.move_log;
    els.plyCount.textContent = `${log.length} plies`;
    const rows = [];
    for (let i = 0; i < log.length; i += 2) {
      const w = log[i];
      const b = log[i + 1];
      const moveNum = Math.floor(i / 2) + 1;
      const fmtCell = (m) => {
        if (!m) return "";
        const tag = m.is_override ? " ★" : "";
        return `<span class="mono">${escapeHtml(m.san)}${tag}</span> <span style="color:#64748b;font-size:10px">(${Number(m.think_sec).toFixed(1)}s)</span>`;
      };
      rows.push(`<tr><td class="mono">${moveNum}.</td><td>${fmtCell(w)}</td><td>${fmtCell(b)}</td></tr>`);
    }
    els.movelogTbody.innerHTML = rows.join("");
  }

  function renderThinkTimeCurve(mu, sigma, medianSec, sampledSec) {
    const svg = els.thinkCurve;
    const W = 420;
    const H = 116;
    const padL = 28;
    const padR = 16;
    const padT = 14;
    const padB = 24;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const s = Math.max(0.15, Math.min(2.0, Number(sigma) || 0.6));
    const m = Number.isFinite(Number(mu)) ? Number(mu) : Math.log(Math.max(0.2, medianSec || 1.0));
    const xMax = Math.max(4.0, Math.min(60.0, Math.exp(m + 2.1 * s)));

    const pdf = (t) => {
      if (t <= 1e-4) return 0;
      const z = (Math.log(t) - m) / s;
      return Math.exp(-0.5 * z * z) / (t * s * Math.sqrt(2 * Math.PI));
    };

    const samples = 64;
    const pts = [];
    let yMax = 1e-6;
    for (let i = 1; i <= samples; i++) {
      const t = (i / samples) * xMax;
      const y = pdf(t);
      if (y > yMax) yMax = y;
      pts.push([t, y]);
    }

    const toX = (t) => padL + Math.min(1, Math.max(0, t / xMax)) * plotW;
    const toY = (y) => padT + plotH - (y / yMax) * (plotH - 4);

    let dLine = "";
    pts.forEach(([t, y], i) => {
      dLine += `${i === 0 ? "M" : "L"}${toX(t).toFixed(1)},${toY(y).toFixed(1)} `;
    });
    const dArea = `${dLine} L${toX(xMax).toFixed(1)},${(padT + plotH).toFixed(1)} L${toX(0).toFixed(1)},${(padT + plotH).toFixed(1)} Z`;

    const medX = toX(medianSec || Math.exp(m));
    const smpX = toX(sampledSec || medianSec || 0.5);

    svg.innerHTML =
      `<defs><linearGradient id="ttGrad" x1="0" y1="0" x2="0" y2="1">` +
      `<stop offset="0%" stop-color="#d4a84f" stop-opacity="0.48"/>` +
      `<stop offset="100%" stop-color="#d4a84f" stop-opacity="0.03"/>` +
      `</linearGradient></defs>` +
      `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#334155" stroke-width="1"/>` +
      `<path d="${dArea}" fill="url(#ttGrad)"/>` +
      `<path d="${dLine}" fill="none" stroke="#f0c365" stroke-width="2"/>` +
      `<line x1="${medX.toFixed(1)}" y1="${padT}" x2="${medX.toFixed(1)}" y2="${padT + plotH}" stroke="#38bdf8" stroke-dasharray="3,2" stroke-width="1.3"/>` +
      `<circle cx="${smpX.toFixed(1)}" cy="${toY(pdf(sampledSec || medianSec || 0.5)).toFixed(1)}" r="4" fill="#34d399" stroke="#0b0f17" stroke-width="1.2"/>` +
      `<text x="${padL}" y="${H - 6}" fill="#94a3b8" font-size="10">0s</text>` +
      `<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 6}" fill="#94a3b8" font-size="10" text-anchor="middle">${(xMax / 2).toFixed(1)}s</text>` +
      `<text x="${W - padR}" y="${H - 6}" fill="#94a3b8" font-size="10" text-anchor="end">${xMax.toFixed(1)}s</text>` +
      `<text x="${W - padR}" y="14" fill="#38bdf8" font-size="10" text-anchor="end">median ${Number(medianSec || 0).toFixed(2)}s · sampled ${Number(sampledSec || 0).toFixed(2)}s</text>`;
  }

  function renderXRay(dec) {
    if (!dec) {
      els.overrideBadge.textContent = "Awaiting move";
      els.overrideBadge.className = "badge badge-neutral";
      els.xrayMove.textContent = "—";
      els.xrayThink.textContent = "—";
      els.xrayCpl.textContent = "—";
      els.xrayPrior.textContent = "—";
      els.gateVal.textContent = "0.00";
      els.gateBar.style.width = "0%";
      els.sharpVal.textContent = "0.00";
      els.sharpBar.style.width = "0%";
      els.wdlVal.textContent = "— / — / —";
      els.candTbody.innerHTML = '<tr><td colspan="5" class="muted-cell">No candidates analyzed yet.</td></tr>';
      return;
    }

    state.lastMagnusTurn = dec;
    els.xrayMove.textContent = `${dec.move_san} (${dec.move_uci})`;
    els.xrayThink.textContent = `${Number(dec.sampled_think_sec).toFixed(2)}s`;
    els.xrayCpl.textContent = `${Number(dec.expected_cpl).toFixed(1)} cp`;
    els.xrayPrior.textContent = dec.prior_used || "allie-2.2";
    els.xrayBucket.textContent = dec.time_pressure_bucket || "unknown";

    if (dec.is_tactical_override) {
      els.overrideBadge.textContent = `Tactical Override (vs ${dec.prior_top1_uci})`;
      els.overrideBadge.className = "badge badge-override";
    } else {
      els.overrideBadge.textContent = "Agrees w/ Prior #1";
      els.overrideBadge.className = "badge badge-agree";
    }

    const gate = Math.max(0, Math.min(1, Number(dec.tactical_gate) || 0));
    const sharp = Math.max(0, Math.min(1, Number(dec.sharpness) || 0));
    els.gateVal.textContent = gate.toFixed(2);
    els.gateBar.style.width = `${(gate * 100).toFixed(1)}%`;
    els.sharpVal.textContent = sharp.toFixed(2);
    els.sharpBar.style.width = `${(sharp * 100).toFixed(1)}%`;

    const wdl = dec.wdl || [0.33, 0.34, 0.33];
    const wp = (Number(wdl[0]) * 100).toFixed(0);
    const dp = (Number(wdl[1]) * 100).toFixed(0);
    const lp = (Number(wdl[2]) * 100).toFixed(0);
    els.wdlVal.textContent = `${wp}% / ${dp}% / ${lp}%`;
    els.wdlW.style.width = `${wp}%`;
    els.wdlD.style.width = `${dp}%`;
    els.wdlL.style.width = `${lp}%`;

    renderThinkTimeCurve(dec.time_mu, dec.time_sigma, dec.median_think_sec, dec.sampled_think_sec);

    const cands = dec.candidates || [];
    if (cands.length === 0) {
      els.candTbody.innerHTML = '<tr><td colspan="5" class="muted-cell">No candidates.</td></tr>';
      return;
    }
    els.candTbody.innerHTML = cands.slice(0, 10).map((c) => {
      const chosenCls = c.move_uci === dec.move_uci ? "chosen-row" : "";
      const delta = Number(c.logit_delta) || 0;
      const dCls = delta >= 0 ? "delta-pos" : "delta-neg";
      const dStr = `${delta >= 0 ? "+" : ""}${delta.toFixed(2)}`;
      return (
        `<tr class="${chosenCls}">` +
        `<td class="mono"><strong>${escapeHtml(c.move_san)}</strong> <span style="color:#64748b">${escapeHtml(c.move_uci)}</span></td>` +
        `<td class="mono">${(Number(c.prior_prob) * 100).toFixed(1)}%</td>` +
        `<td class="mono"><strong>${(Number(c.reranked_prob) * 100).toFixed(1)}%</strong></td>` +
        `<td class="${dCls}">${dStr}</td>` +
        `<td class="mono">${Number(c.cp_loss).toFixed(0)}</td>` +
        `</tr>`
      );
    }).join("");
  }

  function clearSelection() {
    state.selectedSq = null;
    state.legalTargets = new Map();
  }

  function showPromotionDialog(uciOptions) {
    return new Promise((resolve) => {
      const isWhite = state.gameState.human_color === "white";
      els.promoChoices.innerHTML = "";
      for (const uci of uciOptions) {
        const promo = uci.slice(4, 5).toLowerCase();
        const code = isWhite ? promo.toUpperCase() : promo;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "promo-btn";
        btn.innerHTML = window.ChesSoulPieces.svgForPiece(code);
        btn.addEventListener("click", () => {
          els.promoModal.classList.add("hidden");
          resolve(uci);
        });
        els.promoChoices.appendChild(btn);
      }
      els.promoModal.classList.remove("hidden");
    });
  }

  async function apiPost(url, body) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  function waitWithSkip(delaySec, magnusColor, startClockSec) {
    return new Promise((resolve) => {
      if (delaySec <= 0.05 || !state.authenticPacing) {
        resolve();
        return;
      }
      els.thinkingBanner.classList.remove("hidden");
      els.thinkingText.textContent = `Magnus is thinking… (${delaySec.toFixed(1)}s predicted)`;
      const t0 = performance.now();
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearInterval(iv);
        state.pacingCancel = null;
        els.thinkingBanner.classList.add("hidden");
        resolve();
      };
      const iv = setInterval(() => {
        const elapsed = (performance.now() - t0) / 1000;
        const rem = Math.max(0, startClockSec - elapsed);
        if (state.gameState) {
          state.gameState.clocks[magnusColor] = rem;
          renderStrips();
        }
        if (elapsed >= delaySec) {
          finish();
        }
      }, 60);
      state.pacingCancel = finish;
    });
  }

  async function submitHumanMove(moveUci) {
    if (state.busy || !state.gameState || state.gameState.game_over) return;
    state.busy = true;
    clearSelection();
    renderBoard();

    const humanThinkSec = Math.max(0.05, (performance.now() - state.turnStartedAt) / 1000);
    setStatus(`Played ${moveUci} — Magnus analyzing…`);
    try {
      const data = await apiPost("/api/game/move", {
        game_id: state.gameId,
        move_uci: moveUci,
        human_think_sec: humanThinkSec,
      });

      state.gameState = data.state_after_human;
      renderBoard();
      renderMoveLog();

      if (data.magnus_turn) {
        const waitSec = state.authenticPacing ? Math.min(Number(data.magnus_turn.sampled_think_sec) || 0, 12.0) : 0;
        const mColor = state.gameState.magnus_color;
        await waitWithSkip(waitSec, mColor, state.gameState.clocks[mColor]);
        state.gameState = data.state_after_magnus;
        renderXRay(data.magnus_turn);
        renderBoard();
        renderMoveLog();
        setStatus(
          state.gameState.game_over
            ? `Game over (${state.gameState.result}) — ${state.gameState.termination}`
            : `Magnus played ${data.magnus_turn.move_san} in ${Number(data.magnus_turn.sampled_think_sec).toFixed(2)}s. Your turn.`
        );
      } else {
        setStatus(`Game over (${state.gameState.result}) — ${state.gameState.termination}`);
      }
      state.turnStartedAt = performance.now();
    } catch (err) {
      setStatus(`Move error: ${err.message}`);
    } finally {
      state.busy = false;
      renderBoard();
    }
  }

  async function attemptMove(srcSq, dstSq) {
    const candidates = state.legalTargets.get(dstSq);
    if (!candidates || candidates.length === 0) return false;
    let chosen = candidates[0];
    if (candidates.length > 1) {
      chosen = await showPromotionDialog(candidates);
    }
    await submitHumanMove(chosen);
    return true;
  }

  function handleSquareInteraction(sq) {
    if (state.busy || !state.gameState || state.gameState.game_over) return;
    if (state.gameState.turn !== state.gameState.human_color) return;

    if (state.selectedSq && state.legalTargets.has(sq)) {
      attemptMove(state.selectedSq, sq);
      return;
    }
    const pieces = parseFenPieces(state.gameState.fen);
    if (isOwnPiece(pieces[sq], state.gameState.human_color)) {
      state.selectedSq = sq;
      state.legalTargets = computeLegalTargetsFrom(sq);
      renderBoard();
      return;
    }
    clearSelection();
    renderBoard();
  }

  function squareAtPoint(clientX, clientY) {
    const el = document.elementFromPoint(clientX, clientY);
    if (!el) return null;
    const sqEl = el.closest("[data-square]");
    return sqEl ? sqEl.getAttribute("data-square") : null;
  }

  function bindBoardPointerEvents() {
    els.board.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      if (state.busy || !state.gameState || state.gameState.game_over) return;
      if (state.gameState.turn !== state.gameState.human_color) return;
      const sq = squareAtPoint(ev.clientX, ev.clientY);
      if (!sq) return;

      // If user clicked a highlighted destination for already-selected square, move immediately!
      if (state.selectedSq && state.legalTargets.has(sq)) {
        attemptMove(state.selectedSq, sq);
        return;
      }

      const pieces = parseFenPieces(state.gameState.fen);
      if (!isOwnPiece(pieces[sq], state.gameState.human_color)) {
        clearSelection();
        renderBoard();
        return;
      }

      state.selectedSq = sq;
      state.legalTargets = computeLegalTargetsFrom(sq);
      renderBoard();

      const ghost = document.createElement("div");
      ghost.className = "drag-ghost";
      ghost.innerHTML = window.ChesSoulPieces.svgForPiece(pieces[sq]);
      ghost.style.left = `${ev.clientX}px`;
      ghost.style.top = `${ev.clientY}px`;
      document.body.appendChild(ghost);

      state.drag = { srcSq: sq, startX: ev.clientX, startY: ev.clientY, ghost, moved: false };
    });

    window.addEventListener("pointermove", (ev) => {
      if (!state.drag) return;
      const dx = ev.clientX - state.drag.startX;
      const dy = ev.clientY - state.drag.startY;
      if (Math.hypot(dx, dy) > 6) state.drag.moved = true;
      state.drag.ghost.style.left = `${ev.clientX}px`;
      state.drag.ghost.style.top = `${ev.clientY}px`;
    });

    window.addEventListener("pointerup", (ev) => {
      if (!state.drag) return;
      const drag = state.drag;
      state.drag = null;
      drag.ghost.remove();
      if (!drag.moved) return; // Plain click leaves square selected cleanly.
      const dstSq = squareAtPoint(ev.clientX, ev.clientY);
      if (dstSq && dstSq !== drag.srcSq && state.legalTargets.has(dstSq)) {
        attemptMove(drag.srcSq, dstSq);
      }
    });
  }

  async function startNewGame() {
    if (state.pacingCancel) state.pacingCancel();
    state.busy = true;
    clearSelection();
    const humanColor = els.colorSelect.value;
    const [baseS, incS] = els.tcSelect.value.split("+").map(Number);
    const temp = Number(els.tempSlider.value);
    setStatus("Starting new game…");
    try {
      const data = await apiPost("/api/game/new", {
        human_color: humanColor,
        base_sec: baseS,
        inc_sec: incS,
        temperature: temp,
        seed: Math.floor(Math.random() * 1_000_000),
      });
      state.gameId = data.game_id;
      state.gameState = data.state;
      state.flipped = false;
      state.turnStartedAt = performance.now();
      renderBoard();
      renderMoveLog();
      if (data.magnus_turn) {
        renderXRay(data.magnus_turn);
        setStatus(`Magnus opened with ${data.magnus_turn.move_san}. Your turn as Black.`);
      } else {
        renderXRay(null);
        setStatus(`Game ready (${baseS}+${incS}, temp ${temp.toFixed(2)}). Your turn as ${humanColor}.`);
      }
      els.cfSlider.max = String(Math.max(60, baseS));
      els.cfSlider.value = String(baseS);
      els.cfReadout.textContent = `${baseS}s`;
    } catch (err) {
      setStatus(`Failed to start game: ${err.message}`);
    } finally {
      state.busy = false;
      renderBoard();
    }
  }

  async function undoTurn() {
    if (!state.gameId || state.busy) return;
    if (state.pacingCancel) state.pacingCancel();
    state.busy = true;
    clearSelection();
    try {
      const data = await apiPost("/api/game/undo", { game_id: state.gameId });
      state.gameState = data.state;
      renderBoard();
      renderMoveLog();
      renderXRay(data.last_magnus_turn || null);
      state.turnStartedAt = performance.now();
      setStatus(data.undone ? "Last turn undone." : "Already at starting position.");
    } catch (err) {
      setStatus(`Undo error: ${err.message}`);
    } finally {
      state.busy = false;
      renderBoard();
    }
  }

  async function resignGame() {
    if (!state.gameId || state.busy || !state.gameState || state.gameState.game_over) return;
    if (state.pacingCancel) state.pacingCancel();
    state.busy = true;
    clearSelection();
    try {
      const data = await apiPost("/api/game/resign", { game_id: state.gameId });
      state.gameState = data.state;
      setStatus(`You resigned (${state.gameState.result}). Start a New Game to play again.`);
    } catch (err) {
      setStatus(`Resign error: ${err.message}`);
    } finally {
      state.busy = false;
      renderBoard();
    }
  }

  async function fetchPgn() {
    const resp = await fetch(`/api/game/pgn?game_id=${encodeURIComponent(state.gameId || "")}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.text();
  }

  async function runCounterfactualProbe(clockSec) {
    if (!state.gameId) return;
    els.cfReadout.textContent = `${clockSec}s`;
    els.cfBadge.textContent = "Probing…";
    try {
      const data = await apiPost("/api/analyze/counterfactual", {
        game_id: state.gameId,
        clock_override_sec: Number(clockSec),
        base_sec: state.gameState ? state.gameState.base_sec : 180,
        temperature: 0.0,
      });
      const d = data.decision;
      els.cfBadge.textContent = d.time_pressure_bucket || "done";
      els.cfSummary.innerHTML =
        `At <strong>${Number(clockSec).toFixed(0)}s</strong> (${escapeHtml(d.time_pressure_bucket)}): ` +
        `move <strong class="mono">${escapeHtml(d.move_san)}</strong>, median think ` +
        `<strong>${Number(d.median_think_sec).toFixed(2)}s</strong>, gate ` +
        `<strong>${Number(d.tactical_gate).toFixed(2)}</strong>, expected CPL ` +
        `<strong>${Number(d.expected_cpl).toFixed(1)}</strong>.`;
    } catch (err) {
      els.cfBadge.textContent = "error";
      els.cfSummary.textContent = `Counterfactual error: ${err.message}`;
    }
  }

  async function loadEvalResults() {
    if (state.evalLoaded) return;
    try {
      const resp = await fetch("/api/eval/summary");
      const data = await resp.json();
      if (!data.available) {
        els.evalEmpty.classList.remove("hidden");
        els.evalTableWrap.classList.add("hidden");
        els.evalMeta.textContent = "Unavailable";
        return;
      }
      state.evalLoaded = true;
      els.evalEmpty.classList.add("hidden");
      els.evalTableWrap.classList.remove("hidden");
      const ds = data.dataset_info || {};
      const nTest = ds.num_test || (data.split_sizes && data.split_sizes.test) || "—";
      els.evalMeta.textContent = `${nTest} test decisions`;

      const order = [
        "base_prior",
        "temp_scaled_prior",
        "linear_tactical_fusion",
        "chessoul_no_clock",
        "chessoul_no_kl",
        "chessoul_full",
      ];
      const models = data.models || {};
      const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
      els.evalTbody.innerHTML = order
        .filter((k) => models[k])
        .map((k) => {
          const raw = models[k];
          const m = raw.test_metrics || raw;
          const nllVal = m.cross_entropy_nats ?? m.nll;
          const cls = k === "chessoul_full" ? "highlight-model" : "";
          return (
            `<tr class="${cls}">` +
            `<td class="mono"><strong>${escapeHtml(k)}</strong></td>` +
            `<td class="mono">${fmt(nllVal, 4)}</td>` +
            `<td class="mono">${fmt((m.top1_acc || 0) * 100, 1)}%</td>` +
            `<td class="mono">${fmt((m.top3_acc || 0) * 100, 1)}%</td>` +
            `<td class="mono">${fmt(m.think_time_mae_sec, 2)}s</td>` +
            `<td class="mono">${fmt(m.quiet_kl_from_prior, 4)}</td>` +
            `<td class="mono">${fmt(m.time_trouble_cpl_error, 2)}</td>` +
            `</tr>`
          );
        })
        .join("");

      const availFigs = new Set(data.figures || []);
      els.figuresGrid.innerHTML = FIGURE_META.filter((f) => availFigs.has(f.file))
        .map(
          (f) =>
            `<figure class="figure-card" data-src="/api/eval/figures/${f.file}" data-cap="${escapeHtml(f.caption)}">` +
            `<img src="/api/eval/figures/${f.file}" alt="${escapeHtml(f.caption)}" loading="eager">` +
            `<figcaption>${escapeHtml(f.caption)}</figcaption>` +
            `</figure>`
        )
        .join("");

      els.figuresGrid.querySelectorAll(".figure-card").forEach((card) => {
        card.addEventListener("click", () => {
          els.lightboxImg.src = card.getAttribute("data-src");
          els.lightboxCaption.textContent = card.getAttribute("data-cap");
          els.lightbox.classList.remove("hidden");
        });
      });
    } catch (err) {
      els.evalMeta.textContent = "Error";
      els.evalEmpty.classList.remove("hidden");
      els.evalEmpty.textContent = `Could not load evaluation summary: ${err.message}`;
    }
  }

  function bindTabsAndControls() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `tab-${target}`);
        });
        if (target === "eval") {
          loadEvalResults();
        }
      });
    });

    els.pacingToggle.checked = state.authenticPacing;
    els.pacingToggle.addEventListener("change", () => {
      state.authenticPacing = els.pacingToggle.checked;
      if (!state.authenticPacing && state.pacingCancel) state.pacingCancel();
    });
    els.skipWaitBtn.addEventListener("click", () => {
      if (state.pacingCancel) state.pacingCancel();
    });

    els.tempSlider.addEventListener("input", () => {
      els.tempValue.textContent = Number(els.tempSlider.value).toFixed(2);
    });
    els.tempGreedyBtn.addEventListener("click", () => {
      els.tempSlider.value = "0";
      els.tempValue.textContent = "0.00";
    });

    els.newGameBtn.addEventListener("click", startNewGame);
    els.flipBtn.addEventListener("click", () => {
      state.flipped = !state.flipped;
      renderBoard();
    });
    els.undoBtn.addEventListener("click", undoTurn);
    els.resignBtn.addEventListener("click", resignGame);

    els.copyPgnBtn.addEventListener("click", async () => {
      try {
        const pgn = await fetchPgn();
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(pgn);
        }
        setStatus("PGN copied with [%clk] timestamps.");
      } catch (err) {
        setStatus(`PGN copy error: ${err.message}`);
      }
    });

    els.downloadPgnBtn.addEventListener("click", async () => {
      try {
        const pgn = await fetchPgn();
        const blob = new Blob([pgn], { type: "application/x-chess-pgn" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `chessoul_magnus_${state.gameId || "game"}.pgn`;
        a.click();
        URL.revokeObjectURL(url);
        setStatus("PGN exported.");
      } catch (err) {
        setStatus(`PGN export error: ${err.message}`);
      }
    });

    els.cfSlider.addEventListener("input", () => {
      els.cfReadout.textContent = `${els.cfSlider.value}s`;
    });
    els.cfSlider.addEventListener("change", () => {
      clearTimeout(state.cfTimer);
      runCounterfactualProbe(Number(els.cfSlider.value));
    });

    const closeLightbox = () => els.lightbox.classList.add("hidden");
    els.lightboxClose.addEventListener("click", closeLightbox);
    els.lightbox.addEventListener("click", (ev) => {
      if (ev.target === els.lightbox) closeLightbox();
    });
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") closeLightbox();
    });
  }

  bindBoardPointerEvents();
  bindTabsAndControls();
  startNewGame();
})();
