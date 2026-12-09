/**
 * Event Budget Overrun Early-Warning Tool — Update 2
 *
 * New Capabilities:
 * 1. Dual Forecasting & Comparison:
 *    - Linear Run-Rate: (NetSpent / ElapsedFraction) + Committed
 *    - Exponentially Weighted Moving Average (EWMA): weights recent daily/bucket spend via smoothing α,
 *      projecting remaining unelapsed days at the EWMA daily rate + Committed.
 *    - Simulated Spending Histories (Late Surge, Steady Linear, Front-Loaded, Post-Refund Cooldown).
 * 2. Contingency Pool with Transfer Rules:
 *    - Enforces Min Reserve Floor %, Max Single Transfer %, and Risk-Eligibility Rule.
 * 3. Linked Refund Reversals:
 *    - Refunds link directly to an original Actual invoice, check remaining refundable balance,
 *      and can be reversed (voided) back into net spend with an audit trail.
 * 4. Seeded Monte Carlo What-If Mode:
 *    - Deterministic Mulberry32 PRNG reports per-category & overall breach probabilities (P50 / P90).
 */

(() => {
  const state = {
    model: {
      alpha: 0.55,
      elapsedDays: 15,
      totalDays: 30,
      warningPct: 80,
      limitPct: 100,
    },
    contingency: {
      initialPool: 25000,
      minReservePct: 20,
      maxSingleTransferPct: 50,
      requireRiskRule: true,
      transfers: [], // { id, targetKey, targetName, amount, poolAfter, note }
    },
    monteCarlo: {
      seed: 2026,
      trials: 2000,
      volatilityPct: 25,
      shockPct: 0,
    },
    budgets: {}, // { normKey: { name, baseAmount } }
    entries: [], // { id, invoice, category, type: 'actual'|'planned'|'refund', amount, day, linkedInvoice?, reversed? }
    logs: [],
  };

  // ---------- Helpers ----------
  const round2 = (n) => Math.round((Number(n) + Number.EPSILON) * 100) / 100;
  const norm = (s) => String(s || "").trim().toLowerCase();
  const clean = (s) => String(s || "").trim();
  const fmtINR = (n) => {
    const v = round2(n);
    return (v < 0 ? "-" : "") + "₹" + Math.abs(v).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  };
  const esc = (s) => String(s).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));

  function toast(msg, cls = "") {
    const el = document.createElement("div");
    el.className = `toast ${cls}`;
    el.textContent = msg;
    document.getElementById("toastContainer").appendChild(el);
    setTimeout(() => el.remove(), 3800);
  }

  function logAudit(level, text) {
    state.logs.unshift({ level, text });
    if (state.logs.length > 50) state.logs.length = 50;
  }

  // ---------- Seeded PRNG (Mulberry32) + Box-Muller Normal ----------
  function createSeededRng(seed) {
    let a = (Number(seed) || 1) >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function nextNormal(rng) {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  // ---------- Forecasting Engine (Linear Run-Rate vs. EWMA) ----------
  function computeEwmaDailyRate(catEntries, elapsedDays, alpha) {
    // Build net actual spend per day 1..elapsedDays (accounting for active linked refunds)
    const daily = new Array(elapsedDays).fill(0);
    catEntries.forEach((e) => {
      if (e.reversed) return;
      const dIdx = Math.max(0, Math.min(elapsedDays - 1, (Number(e.day) || 1) - 1));
      if (e.type === "actual") daily[dIdx] += e.amount;
      else if (e.type === "refund") daily[dIdx] -= e.amount;
    });

    // Exponentially weighted moving average across elapsed days
    let ewma = daily[0] || 0;
    for (let i = 1; i < elapsedDays; i++) {
      ewma = alpha * daily[i] + (1 - alpha) * ewma;
    }
    return Math.max(0, ewma);
  }

  function getContingencyTransferredTo(catKey) {
    return round2(
      state.contingency.transfers
        .filter((t) => t.targetKey === catKey)
        .reduce((sum, t) => sum + t.amount, 0)
    );
  }

  function getTotalContingencyTransferred() {
    return round2(state.contingency.transfers.reduce((sum, t) => sum + t.amount, 0));
  }

  function getRemainingContingencyPool() {
    return round2(state.contingency.initialPool - getTotalContingencyTransferred());
  }

  // ---------- Core Calculation + Seeded Monte Carlo ----------
  function computeReport() {
    const { alpha, elapsedDays, totalDays, warningPct, limitPct } = state.model;
    const elapsedFrac = Math.max(0.05, Math.min(1, elapsedDays / Math.max(1, totalDays)));
    const remainingDays = Math.max(0, totalDays - elapsedDays);

    const map = new Map();

    Object.entries(state.budgets).forEach(([key, b]) => {
      const transferred = getContingencyTransferredTo(key);
      const effectiveLimit = round2(b.baseAmount + transferred);
      map.set(key, {
        key,
        category: b.name,
        budgeted: true,
        baseBudget: round2(b.baseAmount),
        transferred,
        effectiveLimit,
        grossActual: 0,
        activeRefunds: 0,
        spent: 0,
        committed: 0,
        obligated: 0,
        remaining: effectiveLimit,
        linearForecast: 0,
        ewmaForecast: 0,
        forecastDelta: 0,
        breachProb: 0,
        p50: 0,
        p90: 0,
        flag: "Healthy",
        badge: "b-ok",
        flagged: false,
        catEntries: [],
      });
    });

    state.entries.forEach((e) => {
      const key = norm(e.category);
      if (!map.has(key)) {
        const transferred = getContingencyTransferredTo(key);
        map.set(key, {
          key,
          category: e.category,
          budgeted: false,
          baseBudget: 0,
          transferred,
          effectiveLimit: transferred,
          grossActual: 0,
          activeRefunds: 0,
          spent: 0,
          committed: 0,
          obligated: 0,
          remaining: transferred,
          linearForecast: 0,
          ewmaForecast: 0,
          forecastDelta: 0,
          breachProb: 100,
          p50: 0,
          p90: 0,
          flag: "Absent from Budget",
          badge: "b-unbud",
          flagged: true,
          catEntries: [],
        });
      }
      const row = map.get(key);
      row.catEntries.push(e);
      if (e.reversed) return;
      if (e.type === "actual") row.grossActual = round2(row.grossActual + e.amount);
      else if (e.type === "refund") row.activeRefunds = round2(row.activeRefunds + e.amount);
      else if (e.type === "planned") row.committed = round2(row.committed + e.amount);
    });

    const rows = Array.from(map.values()).map((r) => {
      r.spent = round2(r.grossActual - r.activeRefunds);
      r.obligated = round2(r.spent + r.committed);
      r.remaining = round2(r.effectiveLimit - r.obligated);

      // Method 1: Linear Run-Rate Forecast
      const linearExtrapolated = r.spent > 0 ? round2(r.spent / elapsedFrac) : r.spent;
      r.linearForecast = round2(Math.max(r.obligated, linearExtrapolated + r.committed));

      // Method 2: Exponentially Weighted Moving Average (EWMA) Forecast
      const ewmaDaily = computeEwmaDailyRate(r.catEntries, elapsedDays, alpha);
      const ewmaProjected = round2(r.spent + ewmaDaily * remainingDays + r.committed);
      r.ewmaForecast = round2(Math.max(r.obligated, ewmaProjected));

      r.forecastDelta = round2(r.ewmaForecast - r.linearForecast);

      // Status classification (Inclusive limit policy: <= effectiveLimit within limit; > effectiveLimit overrun)
      if (!r.budgeted && r.effectiveLimit === 0) {
        r.flagged = r.obligated > 0;
        r.flag = r.obligated > 0 ? "Absent (Overrun)" : "Absent from Budget";
      } else if (r.obligated > r.effectiveLimit) {
        r.flagged = true;
        r.flag = "Overrun (>100%)";
        r.badge = "b-over";
      } else if (r.obligated === r.effectiveLimit) {
        r.flagged = true;
        r.flag = "Exact Limit (100% Incl.)";
        r.badge = "b-exact";
      } else if (Math.max(r.linearForecast, r.ewmaForecast) > r.effectiveLimit) {
        r.flagged = true;
        r.flag = r.ewmaForecast > r.effectiveLimit && r.linearForecast <= r.effectiveLimit
          ? "EWMA Pace Overrun"
          : "Forecast Overrun";
        r.badge = "b-pace";
      } else {
        const usedPct = r.effectiveLimit > 0 ? (r.obligated / r.effectiveLimit) * 100 : 0;
        if (usedPct >= limitPct) {
          r.flagged = true;
          r.flag = `At Level (≥${limitPct}%)`;
          r.badge = "b-over";
        } else if (usedPct >= warningPct) {
          r.flagged = true;
          r.flag = `Warning (≥${warningPct}%)`;
          r.badge = "b-warn";
        } else {
          r.flagged = false;
          r.flag = "Healthy";
          r.badge = "b-ok";
        }
      }
      return r;
    });

    // Seeded Monte Carlo What-If Simulation
    const { seed, trials, volatilityPct, shockPct } = state.monteCarlo;
    const rng = createSeededRng(seed);
    const vol = Math.max(0, volatilityPct / 100);
    const shockMult = 1 + shockPct / 100;
    let anyBreachCount = 0;

    const trialResults = rows.map(() => []);
    for (let t = 0; t < trials; t++) {
      let trialBreachedAny = false;
      rows.forEach((r, idx) => {
        // Blend Linear and EWMA as expected baseline final spend, apply what-if shock,
        // and add stochastic noise proportional to remaining uncertain spend
        const expectedFinal = ((r.linearForecast + r.ewmaForecast) / 2) * shockMult;
        const uncertainPortion = Math.max(r.effectiveLimit * 0.1, expectedFinal - r.spent);
        const simulatedFinal = Math.max(
          r.obligated,
          expectedFinal + nextNormal(rng) * vol * uncertainPortion
        );
        trialResults[idx].push(simulatedFinal);
        if (simulatedFinal > r.effectiveLimit) {
          trialBreachedAny = true;
        }
      });
      if (trialBreachedAny) anyBreachCount++;
    }

    rows.forEach((r, idx) => {
      const arr = trialResults[idx].sort((a, b) => a - b);
      const breaches = arr.filter((v) => v > r.effectiveLimit).length;
      r.breachProb = round2((breaches / trials) * 100);
      r.p50 = round2(arr[Math.floor(trials * 0.5)] || r.obligated);
      r.p90 = round2(arr[Math.floor(trials * 0.9)] || r.obligated);
    });

    const totals = rows.reduce(
      (a, r) => {
        a.baseBudget = round2(a.baseBudget + r.baseBudget);
        a.transferred = round2(a.transferred + r.transferred);
        a.effectiveLimit = round2(a.effectiveLimit + r.effectiveLimit);
        a.spent = round2(a.spent + r.spent);
        a.committed = round2(a.committed + r.committed);
        a.obligated = round2(a.obligated + r.obligated);
        a.remaining = round2(a.remaining + r.remaining);
        a.activeRefunds = round2(a.activeRefunds + r.activeRefunds);
        a.linearForecast = round2(a.linearForecast + r.linearForecast);
        a.ewmaForecast = round2(a.ewmaForecast + r.ewmaForecast);
        return a;
      },
      {
        baseBudget: 0,
        transferred: 0,
        effectiveLimit: 0,
        spent: 0,
        committed: 0,
        obligated: 0,
        remaining: 0,
        activeRefunds: 0,
        linearForecast: 0,
        ewmaForecast: 0,
        anyBreachProb: round2((anyBreachCount / trials) * 100),
      }
    );

    return { rows, totals };
  }

  // ---------- Contingency Pool Transfer Rules ----------
  function executeContingencyTransfer(targetKey, rawAmount) {
    const amount = round2(rawAmount);
    if (!targetKey || isNaN(amount) || amount <= 0) {
      return toast("Select a target category and positive transfer amount.", "error");
    }

    const { rows } = computeReport();
    const targetRow = rows.find((r) => r.key === targetKey);
    if (!targetRow) return toast("Target category not found.", "error");

    const poolRemaining = getRemainingContingencyPool();
    const minReserve = round2((state.contingency.initialPool * state.contingency.minReservePct) / 100);
    const maxSingle = round2((state.contingency.initialPool * state.contingency.maxSingleTransferPct) / 100);

    // Rule 1: Max single transfer cap
    if (amount > maxSingle) {
      const msg = `Transfer blocked by Rule: ₹${amount.toLocaleString("en-IN")} exceeds max single transfer cap of ${fmtINR(maxSingle)} (${state.contingency.maxSingleTransferPct}% of pool).`;
      logAudit("err", msg);
      render();
      return toast(msg, "error");
    }

    // Rule 2: Minimum reserve floor
    if (round2(poolRemaining - amount) < minReserve) {
      const msg = `Transfer blocked by Rule: Pool after transfer (${fmtINR(poolRemaining - amount)}) would drop below minimum reserve floor of ${fmtINR(minReserve)} (${state.contingency.minReservePct}%).`;
      logAudit("err", msg);
      render();
      return toast(msg, "error");
    }

    // Rule 3: Target must be flagged / at risk (if enabled)
    if (state.contingency.requireRiskRule && !targetRow.flagged && targetRow.breachProb < 25) {
      const msg = `Transfer blocked by Rule: "${targetRow.category}" is Healthy (${targetRow.breachProb}% breach risk). Disable risk-only rule to transfer anyway.`;
      logAudit("err", msg);
      render();
      return toast(msg, "error");
    }

    const poolAfter = round2(poolRemaining - amount);
    const id = `TRF-${String(state.contingency.transfers.length + 1).padStart(3, "0")}`;
    state.contingency.transfers.unshift({
      id,
      targetKey,
      targetName: targetRow.category,
      amount,
      poolAfter,
      ruleNote: `Passed floor (≥${state.contingency.minReservePct}%) & cap (≤${state.contingency.maxSingleTransferPct}%)`,
    });

    logAudit("info", `${id}: Transferred ${fmtINR(amount)} from Contingency Pool to "${targetRow.category}". Pool left: ${fmtINR(poolAfter)}.`);
    render();
    toast(`Transferred ${fmtINR(amount)} to "${targetRow.category}".`, "ok");
  }

  // ---------- Linked Refunds & Reversals ----------
  function getRefundableRemainingForInvoice(actualInvoice) {
    const invKey = norm(actualInvoice);
    const orig = state.entries.find(
      (e) => e.type === "actual" && !e.reversed && norm(e.invoice) === invKey
    );
    if (!orig) return 0;

    const alreadyRefunded = state.entries
      .filter((e) => e.type === "refund" && !e.reversed && norm(e.linkedInvoice) === invKey)
      .reduce((sum, e) => sum + e.amount, 0);

    return round2(orig.amount - alreadyRefunded);
  }

  function addEntry({ invoice, category, type, amount, day, linkedInvoice }) {
    const inv = clean(invoice);
    const val = round2(amount);
    const d = Math.max(1, Math.min(state.model.totalDays, Number(day) || state.model.elapsedDays));

    if (!inv || isNaN(val) || val <= 0) {
      return toast("Enter a valid invoice number and positive amount.", "error");
    }

    // Duplicate invoice check (across non-reversed entries)
    if (state.entries.some((e) => norm(e.invoice) === norm(inv))) {
      logAudit("err", `Duplicate invoice "${inv}" blocked.`);
      render();
      return toast(`Duplicate invoice "${inv}" blocked!`, "error");
    }

    let finalCat = clean(category);
    let linkRef = null;

    if (type === "refund") {
      if (!linkedInvoice) {
        return toast("Select an original Actual invoice to link this refund.", "error");
      }
      const orig = state.entries.find(
        (e) => e.type === "actual" && !e.reversed && norm(e.invoice) === norm(linkedInvoice)
      );
      if (!orig) {
        return toast("Linked invoice not found.", "error");
      }
      const maxRefundable = getRefundableRemainingForInvoice(orig.invoice);
      if (val > maxRefundable) {
        const msg = `Refund blocked: ${fmtINR(val)} exceeds remaining refundable balance (${fmtINR(maxRefundable)}) on invoice ${orig.invoice}.`;
        logAudit("err", msg);
        render();
        return toast(msg, "error");
      }
      finalCat = orig.category;
      linkRef = orig.invoice;
    } else {
      if (!finalCat) return toast("Select or enter a category.", "error");
      const existingBudget = state.budgets[norm(finalCat)];
      if (existingBudget) finalCat = existingBudget.name;
      else logAudit("warn", `Category "${finalCat}" is absent from approved budgets (Invoice ${inv}).`);
    }

    state.entries.unshift({
      id: "e_" + Math.random().toString(36).slice(2, 9),
      invoice: inv,
      category: finalCat,
      type,
      amount: val,
      day: d,
      linkedInvoice: linkRef,
      reversed: false,
    });

    logAudit(
      "info",
      type === "refund"
        ? `Linked Refund ${inv} (${fmtINR(val)}) applied against ${linkRef} in "${finalCat}".`
        : `Recorded ${type} ${inv} (${fmtINR(val)}) on Day ${d} in "${finalCat}".`
    );
    render();
    toast(`Recorded ${inv}.`, "ok");
    return true;
  }

  function reverseLinkedRefund(entryId) {
    const entry = state.entries.find((e) => e.id === entryId);
    if (!entry || entry.type !== "refund" || entry.reversed) return;

    entry.reversed = true;
    logAudit(
      "warn",
      `Refund Reversal: Voided refund ${entry.invoice} (${fmtINR(entry.amount)}) linked to ${entry.linkedInvoice}. Net spent in "${entry.category}" restored.`
    );
    render();
    toast(`Refund ${entry.invoice} reversed! Net spend restored.`, "warn");
  }

  // ---------- Simulated Spending Histories ----------
  function loadSimulatedHistory(preset) {
    state.model = {
      alpha: 0.55,
      elapsedDays: 15,
      totalDays: 30,
      warningPct: 80,
      limitPct: 100,
    };
    state.contingency = {
      initialPool: 25000,
      minReservePct: 20,
      maxSingleTransferPct: 50,
      requireRiskRule: true,
      transfers: [],
    };
    state.budgets = {
      venue: { name: "Venue", baseAmount: 50000 },
      food: { name: "Food", baseAmount: 40000 },
      sound: { name: "Sound", baseAmount: 30000 },
      prizes: { name: "Prizes", baseAmount: 20000 },
    };

    const basePlanned = [
      { id: "p1", invoice: "PO-101", category: "Venue", type: "planned", amount: 12000, day: 5, reversed: false },
      { id: "p2", invoice: "PO-102", category: "Food", type: "planned", amount: 10000, day: 8, reversed: false },
      { id: "p3", invoice: "PO-103", category: "Prizes", type: "planned", amount: 12000, day: 10, reversed: false },
    ];

    if (preset === "surge") {
      // Recent days spike sharply -> EWMA forecast significantly exceeds Linear Run-Rate
      state.entries = [
        ...basePlanned,
        { id: "s1", invoice: "INV-101", category: "Venue", type: "actual", amount: 14000, day: 3, reversed: false },
        { id: "s2", invoice: "INV-102", category: "Food", type: "actual", amount: 4000, day: 4, reversed: false },
        { id: "s3", invoice: "INV-103", category: "Food", type: "actual", amount: 16000, day: 15, reversed: false },
        { id: "s4", invoice: "INV-104", category: "Sound", type: "actual", amount: 3000, day: 5, reversed: false },
        { id: "s5", invoice: "INV-105", category: "Sound", type: "actual", amount: 14000, day: 15, reversed: false },
        { id: "s6", invoice: "INV-106", category: "Prizes", type: "actual", amount: 8000, day: 12, reversed: false }, // Exact 20,000 limit
      ];
      state.logs = [{ level: "warn", text: "Loaded 'Late Surge' history: recent Day-15 spend spikes push EWMA above Linear Run-Rate." }];
    } else if (preset === "steady") {
      state.entries = [
        ...basePlanned,
        { id: "st1", invoice: "INV-201", category: "Venue", type: "actual", amount: 7500, day: 5, reversed: false },
        { id: "st2", invoice: "INV-202", category: "Venue", type: "actual", amount: 7500, day: 14, reversed: false },
        { id: "st3", invoice: "INV-203", category: "Food", type: "actual", amount: 9000, day: 7, reversed: false },
        { id: "st4", invoice: "INV-204", category: "Food", type: "actual", amount: 9000, day: 14, reversed: false },
        { id: "st5", invoice: "INV-205", category: "Sound", type: "actual", amount: 7000, day: 6, reversed: false },
        { id: "st6", invoice: "INV-206", category: "Sound", type: "actual", amount: 7000, day: 14, reversed: false },
        { id: "st7", invoice: "INV-207", category: "Prizes", type: "actual", amount: 8000, day: 14, reversed: false },
      ];
      state.logs = [{ level: "info", text: "Loaded 'Steady Linear' history: uniform spend pace across elapsed days." }];
    } else if (preset === "frontloaded") {
      // Heavy early deposits on Day 1-2, quiet recently -> EWMA cools below Linear Run-Rate
      state.entries = [
        ...basePlanned,
        { id: "fl1", invoice: "INV-301", category: "Venue", type: "actual", amount: 24000, day: 1, reversed: false },
        { id: "fl2", invoice: "INV-302", category: "Food", type: "actual", amount: 18000, day: 2, reversed: false },
        { id: "fl3", invoice: "INV-303", category: "Sound", type: "actual", amount: 15000, day: 1, reversed: false },
        { id: "fl4", invoice: "INV-304", category: "Prizes", type: "actual", amount: 8000, day: 3, reversed: false },
      ];
      state.logs = [{ level: "info", text: "Loaded 'Front-Loaded' history: early deposits settled down, so EWMA projects lower final spend than Linear." }];
    } else {
      // Post-refund cooldown with linked refund ready to test reversal
      state.entries = [
        ...basePlanned,
        { id: "cr1", invoice: "INV-401", category: "Venue", type: "actual", amount: 18000, day: 4, reversed: false },
        { id: "cr2", invoice: "INV-402", category: "Food", type: "actual", amount: 22000, day: 10, reversed: false },
        { id: "cr3", invoice: "REF-401", category: "Food", type: "refund", amount: 6000, day: 14, linkedInvoice: "INV-402", reversed: false },
        { id: "cr4", invoice: "INV-403", category: "Sound", type: "actual", amount: 12000, day: 9, reversed: false },
        { id: "cr5", invoice: "INV-404", category: "Prizes", type: "actual", amount: 8000, day: 11, reversed: false },
      ];
      state.logs = [{ level: "info", text: "Loaded 'Post-Refund Cooldown' history with linked refund REF-401 (try reversing it in the ledger)." }];
    }

    render();
    toast(`Loaded simulated history: ${preset}`, "ok");
  }

  // ---------- Rendering ----------
  function render() {
    const { rows, totals } = computeReport();
    const poolLeft = getRemainingContingencyPool();
    const minFloor = round2((state.contingency.initialPool * state.contingency.minReservePct) / 100);

    // Sync controls
    document.getElementById("ewmaAlpha").value = state.model.alpha;
    document.getElementById("elapsedDays").value = state.model.elapsedDays;
    document.getElementById("totalDays").value = state.model.totalDays;
    document.getElementById("warnThreshold").value = state.model.warningPct;
    document.getElementById("critThreshold").value = state.model.limitPct;
    document.getElementById("poolInitial").value = state.contingency.initialPool;
    document.getElementById("poolMinReservePct").value = state.contingency.minReservePct;
    document.getElementById("poolMaxSinglePct").value = state.contingency.maxSingleTransferPct;
    document.getElementById("ruleRequireRisk").checked = state.contingency.requireRiskRule;
    document.getElementById("mcSeed").value = state.monteCarlo.seed;
    document.getElementById("mcTrials").value = state.monteCarlo.trials;
    document.getElementById("mcVolatility").value = state.monteCarlo.volatilityPct;
    document.getElementById("mcWhatIfShock").value = state.monteCarlo.shockPct;
    document.getElementById("poolBadge").textContent = `Pool: ${fmtINR(poolLeft)} (Floor: ${fmtINR(minFloor)})`;

    // KPIs
    document.getElementById("kpiBudget").textContent = fmtINR(totals.effectiveLimit);
    document.getElementById("kpiTransferMeta").textContent = `Base: ${fmtINR(totals.baseBudget)} + Transfers: ${fmtINR(totals.transferred)}`;
    document.getElementById("kpiContingency").textContent = fmtINR(poolLeft);
    document.getElementById("kpiContingencyMeta").textContent = `Min reserve floor: ${fmtINR(minFloor)}`;
    document.getElementById("kpiSpentCommitted").textContent = `${fmtINR(totals.spent)} / ${fmtINR(totals.committed)}`;
    document.getElementById("kpiNetRefundMeta").textContent = `Active refunds: ${fmtINR(totals.activeRefunds)}`;
    document.getElementById("kpiLinear").textContent = fmtINR(totals.linearForecast);
    document.getElementById("kpiLinearMeta").textContent = `${round2((state.model.elapsedDays / state.model.totalDays) * 100)}% elapsed pace`;
    document.getElementById("kpiAlpha").textContent = state.model.alpha.toFixed(2);
    document.getElementById("kpiEwma").textContent = fmtINR(totals.ewmaForecast);
    const diffTotal = round2(totals.ewmaForecast - totals.linearForecast);
    document.getElementById("kpiEwmaMeta").textContent = `${diffTotal >= 0 ? "+" : ""}${fmtINR(diffTotal)} vs. Linear`;
    const mcEl = document.getElementById("kpiMcBreach");
    mcEl.textContent = `${totals.anyBreachProb.toFixed(1)}%`;
    mcEl.className = "kpi-value " + (totals.anyBreachProb >= 50 ? "text-danger" : totals.anyBreachProb >= 20 ? "text-warn" : "text-success");
    document.getElementById("kpiMcMeta").textContent = `Seed: ${state.monteCarlo.seed} • ${state.monteCarlo.trials.toLocaleString()} runs`;

    // Dropdowns
    const catNames = Object.values(state.budgets).map((b) => b.name).sort();
    const expCatSel = document.getElementById("expenseCategorySelect");
    const prevExpCat = expCatSel.value;
    expCatSel.innerHTML =
      `<option value="" disabled selected>Select category...</option>` +
      catNames.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("") +
      `<option value="__custom__">+ Absent / Custom Category</option>`;
    if (prevExpCat && (prevExpCat === "__custom__" || catNames.includes(prevExpCat))) expCatSel.value = prevExpCat;

    const trfSel = document.getElementById("transferTargetCat");
    const prevTrf = trfSel.value;
    trfSel.innerHTML = rows.map((r) => `<option value="${esc(r.key)}">${esc(r.category)} (${r.flag})</option>`).join("");
    if (prevTrf && rows.some((r) => r.key === prevTrf)) trfSel.value = prevTrf;

    // Linked refund dropdown (only Actual invoices with remaining refundable balance > 0)
    const linkSel = document.getElementById("linkedInvoiceSelect");
    const refundableActuals = state.entries.filter(
      (e) => e.type === "actual" && !e.reversed && getRefundableRemainingForInvoice(e.invoice) > 0
    );
    linkSel.innerHTML = refundableActuals.length
      ? refundableActuals
          .map(
            (e) =>
              `<option value="${esc(e.invoice)}">${esc(e.invoice)} — ${esc(e.category)} (Refundable: ${fmtINR(
                getRefundableRemainingForInvoice(e.invoice)
              )})</option>`
          )
          .join("")
      : `<option value="">No refundable actual invoices available</option>`;

    // Report Table
    const tbody = document.getElementById("reportBody");
    tbody.innerHTML = rows
      .map((r) => {
        const deltaClass = r.forecastDelta > 0 ? "text-warn" : r.forecastDelta < 0 ? "text-teal" : "";
        const probClass = r.breachProb >= 50 ? "text-danger" : r.breachProb >= 20 ? "text-warn" : "text-success";
        return `
        <tr>
          <td>
            <strong>${esc(r.category)}</strong>
            ${r.transferred > 0 ? `<div class="sub-cell text-teal">+${fmtINR(r.transferred)} from Contingency</div>` : ""}
          </td>
          <td class="num">
            ${fmtINR(r.effectiveLimit)}
            <div class="sub-cell">Base: ${fmtINR(r.baseBudget)}</div>
          </td>
          <td class="num">
            ${fmtINR(r.spent)} / ${fmtINR(r.committed)}
            ${r.activeRefunds > 0 ? `<div class="sub-cell text-teal">Refunds: −${fmtINR(r.activeRefunds)}</div>` : ""}
          </td>
          <td class="num ${r.remaining < 0 ? "text-danger" : "text-success"}">${fmtINR(r.remaining)}</td>
          <td class="num ${r.linearForecast > r.effectiveLimit ? "text-danger" : ""}">${fmtINR(r.linearForecast)}</td>
          <td class="num ${r.ewmaForecast > r.effectiveLimit ? "text-danger" : ""}"><strong>${fmtINR(r.ewmaForecast)}</strong></td>
          <td class="num ${deltaClass}">${r.forecastDelta >= 0 ? "+" : ""}${fmtINR(r.forecastDelta)}</td>
          <td class="num">
            <span class="${probClass}">${r.breachProb.toFixed(1)}%</span>
            <div class="sub-cell">P50: ${fmtINR(r.p50)} | P90: ${fmtINR(r.p90)}</div>
          </td>
          <td><span class="badge ${r.badge}">${esc(r.flag)}</span></td>
        </tr>`;
      })
      .join("");

    document.getElementById("reportFoot").innerHTML = `
      <tr>
        <td>Grand Total</td>
        <td class="num">${fmtINR(totals.effectiveLimit)}</td>
        <td class="num">${fmtINR(totals.spent)} / ${fmtINR(totals.committed)}</td>
        <td class="num ${totals.remaining < 0 ? "text-danger" : "text-success"}">${fmtINR(totals.remaining)}</td>
        <td class="num">${fmtINR(totals.linearForecast)}</td>
        <td class="num">${fmtINR(totals.ewmaForecast)}</td>
        <td class="num">${diffTotal >= 0 ? "+" : ""}${fmtINR(diffTotal)}</td>
        <td class="num">Any Breach: ${totals.anyBreachProb.toFixed(1)}%</td>
        <td>—</td>
      </tr>`;

    // Ledger Table
    document.getElementById("ledgerCount").textContent = String(state.entries.length);
    document.getElementById("ledgerBody").innerHTML = state.entries
      .map((e) => {
        const typeDesc =
          e.type === "refund"
            ? `Linked Refund → <code>${esc(e.linkedInvoice)}</code>`
            : e.type === "actual"
            ? "Actual (Spent)"
            : "Planned (Committed)";
        const actionHTML =
          e.type === "refund" && !e.reversed
            ? `<button class="btn-link-warn" data-reverse="${esc(e.id)}">Reverse Refund</button>`
            : e.reversed
            ? `<span class="badge b-rev">Reversed</span>`
            : `<button class="btn-del" data-del="${esc(e.id)}">✕</button>`;

        return `
        <tr style="${e.reversed ? "opacity: 0.58;" : ""}">
          <td>Day ${e.day}</td>
          <td><code>${esc(e.invoice)}</code></td>
          <td>${esc(e.category)}</td>
          <td>${typeDesc}</td>
          <td class="num ${e.type === "refund" && !e.reversed ? "text-teal" : ""}">${
          e.type === "refund" ? "−" : ""
        }${fmtINR(e.amount)}</td>
          <td>${actionHTML}</td>
        </tr>`;
      })
      .join("");

    // Contingency Transfers Table
    document.getElementById("transferCount").textContent = String(state.contingency.transfers.length);
    document.getElementById("transfersBody").innerHTML = state.contingency.transfers.length
      ? state.contingency.transfers
          .map(
            (t) => `
          <tr>
            <td><code>${esc(t.id)}</code></td>
            <td><strong>${esc(t.targetName)}</strong></td>
            <td class="num text-teal">+${fmtINR(t.amount)}</td>
            <td class="num">${fmtINR(t.poolAfter)}</td>
            <td>${esc(t.ruleNote)}</td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="empty">No contingency transfers executed yet.</td></tr>`;

    // Audit Log
    document.getElementById("auditCount").textContent = String(state.logs.length);
    document.getElementById("auditLog").innerHTML = state.logs
      .map((l) => `<div class="log-item log-${l.level}">${esc(l.text)}</div>`)
      .join("");
  }

  // ---------- Event Wiring ----------
  document.addEventListener("DOMContentLoaded", () => {
    loadSimulatedHistory("surge");

    document.getElementById("btnLoadSim").addEventListener("click", () => {
      loadSimulatedHistory(document.getElementById("simHistoryPreset").value);
    });

    document.getElementById("btnResetAll").addEventListener("click", () => {
      state.budgets = {};
      state.entries = [];
      state.contingency.transfers = [];
      state.logs = [];
      render();
    });

    // Forecast & Thresholds
    document.getElementById("btnApplyModel").addEventListener("click", () => {
      const a = Number(document.getElementById("ewmaAlpha").value);
      const ed = Number(document.getElementById("elapsedDays").value);
      const td = Number(document.getElementById("totalDays").value);
      const w = Number(document.getElementById("warnThreshold").value);
      const c = Number(document.getElementById("critThreshold").value);
      if (a < 0.1 || a > 0.9 || ed < 1 || ed > td || w >= c) {
        return toast("Check α (0.1–0.9), Elapsed ≤ Total Days, and Warning < Limit.", "error");
      }
      state.model = { alpha: a, elapsedDays: ed, totalDays: td, warningPct: w, limitPct: c };
      render();
      toast("Forecast & threshold settings applied.", "ok");
    });

    // Contingency Pool Transfer
    document.getElementById("btnTransferPool").addEventListener("click", () => {
      state.contingency.initialPool = Math.max(0, round2(document.getElementById("poolInitial").value));
      state.contingency.minReservePct = Math.max(0, Math.min(90, Number(document.getElementById("poolMinReservePct").value)));
      state.contingency.maxSingleTransferPct = Math.max(5, Math.min(100, Number(document.getElementById("poolMaxSinglePct").value)));
      state.contingency.requireRiskRule = document.getElementById("ruleRequireRisk").checked;

      executeContingencyTransfer(
        document.getElementById("transferTargetCat").value,
        document.getElementById("transferAmount").value
      );
      document.getElementById("transferAmount").value = "";
    });

    // Monte Carlo What-If
    document.getElementById("btnRunMonteCarlo").addEventListener("click", () => {
      state.monteCarlo.seed = parseInt(document.getElementById("mcSeed").value, 10) || 2026;
      state.monteCarlo.trials = Math.max(100, Math.min(20000, parseInt(document.getElementById("mcTrials").value, 10) || 2000));
      state.monteCarlo.volatilityPct = Math.max(1, Math.min(100, Number(document.getElementById("mcVolatility").value) || 25));
      state.monteCarlo.shockPct = Math.max(-50, Math.min(100, Number(document.getElementById("mcWhatIfShock").value) || 0));
      logAudit(
        "info",
        `Monte Carlo run completed (Seed=${state.monteCarlo.seed}, Trials=${state.monteCarlo.trials}, Volatility=±${state.monteCarlo.volatilityPct}%, Shock=${state.monteCarlo.shockPct >= 0 ? "+" : ""}${state.monteCarlo.shockPct}%).`
      );
      render();
      toast(`Monte Carlo simulated (Seed ${state.monteCarlo.seed}).`, "ok");
    });

    // Budget Form
    document.getElementById("budgetForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const name = clean(document.getElementById("budgetCategory").value);
      const amt = round2(document.getElementById("budgetAmount").value);
      if (!name || isNaN(amt) || amt < 0) return toast("Invalid budget input.", "error");
      state.budgets[norm(name)] = { name, baseAmount: amt };
      logAudit("info", `Registered budget "${name}" with base limit ${fmtINR(amt)}.`);
      e.target.reset();
      render();
      toast(`Saved budget for "${name}".`, "ok");
    });

    // Entry Type & Category toggles
    const typeSel = document.getElementById("expenseType");
    const catGrp = document.getElementById("categorySelectGroup");
    const catSel = document.getElementById("expenseCategorySelect");
    const customGrp = document.getElementById("customCategoryGroup");
    const customInp = document.getElementById("customCategoryInput");
    const linkGrp = document.getElementById("linkedInvoiceGroup");

    function syncEntryFormVisibility() {
      const isRefund = typeSel.value === "refund";
      linkGrp.classList.toggle("hidden", !isRefund);
      catGrp.classList.toggle("hidden", isRefund);
      const isCustom = !isRefund && catSel.value === "__custom__";
      customGrp.classList.toggle("hidden", !isCustom);
      customInp.required = isCustom;
    }

    typeSel.addEventListener("change", syncEntryFormVisibility);
    catSel.addEventListener("change", syncEntryFormVisibility);

    document.getElementById("expenseForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const type = typeSel.value;
      const category = catSel.value === "__custom__" ? customInp.value : catSel.value;
      const ok = addEntry({
        invoice: document.getElementById("invoiceNumber").value,
        category,
        type,
        amount: document.getElementById("expenseAmount").value,
        day: document.getElementById("entryDay").value,
        linkedInvoice: document.getElementById("linkedInvoiceSelect").value,
      });
      if (ok) {
        document.getElementById("invoiceNumber").value = "";
        document.getElementById("expenseAmount").value = "";
        customInp.value = "";
      }
    });

    // Ledger actions (Reverse Linked Refund / Delete)
    document.getElementById("ledgerBody").addEventListener("click", (e) => {
      const revBtn = e.target.closest("[data-reverse]");
      if (revBtn) return reverseLinkedRefund(revBtn.dataset.reverse);

      const delBtn = e.target.closest("[data-del]");
      if (delBtn) {
        state.entries = state.entries.filter((x) => x.id !== delBtn.dataset.del);
        render();
      }
    });

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-content").forEach((c) => c.classList.toggle("active", c.id === btn.dataset.tab));
      });
    });

    // CSV & Print
    document.getElementById("btnExportCSV").addEventListener("click", () => {
      const { rows } = computeReport();
      const csv = ["Category,BaseBudget,ContingencyTransfer,EffectiveLimit,Spent,Committed,Remaining,LinearForecast,EwmaForecast,Delta,MCBreachProbPct,P50,P90,Flag"]
        .concat(
          rows.map(
            (r) =>
              `"${r.category}",${r.baseBudget},${r.transferred},${r.effectiveLimit},${r.spent},${r.committed},${r.remaining},${r.linearForecast},${r.ewmaForecast},${r.forecastDelta},${r.breachProb},${r.p50},${r.p90},"${r.flag}"`
          )
        )
        .join("\n");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
      a.download = `budget-forecast-mc-seed-${state.monteCarlo.seed}.csv`;
      a.click();
    });

    document.getElementById("btnPrint").addEventListener("click", () => window.print());
  });
})();