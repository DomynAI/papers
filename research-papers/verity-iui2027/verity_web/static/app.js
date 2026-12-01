/* Interaction layer.
 *
 * Three jobs, no dependencies:
 *   1. Fragment swaps — selecting a candidate, a trace step, or a graph node
 *      replaces one region in place. No navigation, no modal, no scroll jump.
 *   2. Keyboard operation — full use without a mouse.
 *   3. Stage polling — a running stage names its sub-step and its elapsed time.
 *
 * Read-only interactions are logged for measurement (which steps a reviewer opens
 * before acting) but never change a rule's state.
 */

(function () {
  'use strict';

  const frame = document.querySelector('.frame');
  const runId = frame && frame.dataset.run;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---- helpers -------------------------------------------------------- */

  function logEvent(action, payload) {
    if (!runId) return;
    const body = JSON.stringify(Object.assign({ action: action }, payload || {}));
    // keepalive so the beacon survives the navigation a verdict triggers.
    fetch(`/run/${runId}/log`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: body,
      keepalive: true,
    }).catch(function () { /* measurement only; never block the reviewer */ });
  }

  async function swap(target, url, animation) {
    try {
      const response = await fetch(url, { headers: { 'X-Fragment': '1' } });
      if (!response.ok) return false;
      const html = await response.text();
      const holder = document.createElement('div');
      holder.innerHTML = html;
      const next = holder.firstElementChild;
      if (!next) return false;
      if (animation && !reduced) next.classList.add(animation);
      target.replaceWith(next);
      return true;
    } catch (error) {
      return false;
    }
  }

  function setQuery(updates) {
    const url = new URL(window.location.href);
    Object.keys(updates).forEach(function (key) {
      if (updates[key] === null || updates[key] === undefined) url.searchParams.delete(key);
      else url.searchParams.set(key, updates[key]);
    });
    window.history.replaceState({}, '', url);
  }

  /* ---- Screen 1: candidate selection --------------------------------- */

  const list = document.getElementById('candidates');

  // Selecting is a read, so it never overwrites a verdict tag — it only replaces
  // "not visited" with the fact that the rule has now been on screen.
  function markVisited(button) {
    if (button.dataset.status !== 'unvisited') return;
    button.dataset.status = 'visited';
    const tag = button.querySelector('[data-status-tag]');
    if (!tag) return;
    tag.classList.remove('tag--unvisited');
    tag.classList.add('tag--visited');
    tag.textContent = 'Not accepted';
  }

  function selectCandidate(button) {
    if (!button) return;
    const ruleId = button.dataset.rule;
    list.querySelectorAll('.candidate').forEach(function (row) {
      row.setAttribute('aria-selected', row === button ? 'true' : 'false');
    });
    markVisited(button);
    frame.dataset.selected = ruleId;
    setQuery({ rule: ruleId });

    // Verdict forms act on the selection, so they follow it.
    document.querySelectorAll('.verdicts input[name="rule_id"]').forEach(function (input) {
      input.value = ruleId;
    });
    const modify = document.querySelector('.verdicts a[data-key="m"]');
    if (modify) modify.href = `/run/${runId}/author/${ruleId}`;

    const apparatus = document.getElementById('apparatus');
    if (apparatus) swap(apparatus, `/run/${runId}/_apparatus?rule=${encodeURIComponent(ruleId)}`);
  }

  if (list) {
    list.addEventListener('click', function (event) {
      const button = event.target.closest('.candidate');
      if (button) selectCandidate(button);
    });
  }

  function moveSelection(delta) {
    if (!list) return;
    const rows = Array.from(list.querySelectorAll('.candidate'));
    if (!rows.length) return;
    const current = rows.findIndex(function (r) { return r.getAttribute('aria-selected') === 'true'; });
    const next = rows[Math.min(rows.length - 1, Math.max(0, (current < 0 ? 0 : current) + delta))];
    if (!next) return;
    selectCandidate(next);
    next.scrollIntoView({ block: 'nearest' });
  }

  /* ---- Screen 2: audit rail ------------------------------------------ */

  const stations = document.getElementById('stations');

  async function openStep(index) {
    if (!stations) return;
    const button = stations.querySelector(`.station[data-step="${index}"]`);
    if (!button) return;
    stations.querySelectorAll('.station').forEach(function (s) {
      s.setAttribute('aria-selected', s === button ? 'true' : 'false');
    });
    setQuery({ step: index });
    const detail = document.getElementById('step-detail');
    const ruleId = frame.dataset.rule;
    if (detail) {
      // The fragment endpoint records (rule_id, step_index, timestamp) itself.
      await swap(detail, `/run/${runId}/_step?rule=${encodeURIComponent(ruleId)}&i=${index}`, 'v-rise');
    }
  }

  if (stations) {
    stations.addEventListener('click', function (event) {
      const button = event.target.closest('.station');
      if (button) openStep(parseInt(button.dataset.step, 10));
    });
  }

  /* ---- Screen 5: provenance field ------------------------------------ */

  const fieldView = document.getElementById('field-view');

  // The graph is laid out in fixed pixels because the labels are HTML positioned
  // over the SVG. Opening the detail panel takes ~450px off the column, which used
  // to clip the far side of the graph behind the panel. Scale the wrapper — SVG and
  // labels together — so the whole field stays on screen at any width.
  function fitField() {
    const wrap = fieldView && fieldView.querySelector('.field-graph__svg-wrap');
    const column = fieldView && fieldView.querySelector('.field-graph');
    if (!wrap || !column) return;
    const content = parseFloat(wrap.dataset.contentW) || wrap.offsetWidth;
    const available = column.clientWidth - 34 - 18;  // left offset + breathing room
    if (content <= 0 || available <= 0) return;
    wrap.style.setProperty('--field-scale', Math.min(1, available / content).toFixed(4));
  }

  if (fieldView) {
    fitField();
    window.addEventListener('resize', fitField);

    fieldView.addEventListener('click', async function (event) {
      const label = event.target.closest('.node-label');
      if (!label) return;
      event.preventDefault();
      const kind = label.dataset.node;
      const ruleId = fieldView.dataset.rule;
      fieldView.querySelectorAll('.node-label').forEach(function (l) {
        l.setAttribute('aria-current', l === label ? 'true' : 'false');
      });
      setQuery({ node: kind });
      const detail = document.getElementById('node-detail');
      if (detail) {
        await swap(detail, `/run/${runId}/_node?rule=${encodeURIComponent(ruleId)}&kind=${kind}`, 'v-fade');
      }
    });
  }

  /* ---- Keyboard ------------------------------------------------------- */

  function clickVerdict(key) {
    const control = document.querySelector(`[data-key="${key}"]`);
    if (!control) return false;
    control.click();
    return true;
  }

  document.addEventListener('keydown', function (event) {
    const tag = (event.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || event.target.isContentEditable) {
      return;
    }
    if (event.metaKey || event.ctrlKey || event.altKey) return;

    // Shift+Enter opens evidence, from either the ledger or the bench.
    if (event.shiftKey && event.key === 'Enter') {
      const open = document.querySelector('[data-evidence]')
        || document.querySelector('.apparatus a.btn');
      if (open) { event.preventDefault(); open.click(); }
      return;
    }
    if (event.shiftKey) return;

    switch (event.key) {
      case 'ArrowDown': event.preventDefault(); moveSelection(1); return;
      case 'ArrowUp': event.preventDefault(); moveSelection(-1); return;
      case 'ArrowRight': {
        const ruleId = frame && frame.dataset.selected;
        if (ruleId) { event.preventDefault(); window.location.href = `/run/${runId}/inspect/${ruleId}`; }
        return;
      }
      case 'Escape': {
        const banner = document.getElementById('resume-banner');
        if (banner && banner.open) { event.preventDefault(); banner.open = false; return; }
        if (stations || fieldView) {
          event.preventDefault();
          const back = document.querySelector('a.btn[href*="/run/"][href*="rule="]');
          if (back) back.click();
        }
        return;
      }
      default: break;
    }

    if (/^[1-8]$/.test(event.key) && stations) {
      event.preventDefault();
      openStep(parseInt(event.key, 10));
      return;
    }
    const key = event.key.toLowerCase();
    if (['k', 'r', 'm', 'j'].indexOf(key) >= 0) {
      if (clickVerdict(key)) event.preventDefault();
    }
  });

  /* ---- Synchronous posts: say that the work started -------------------- */

  // Bind the form's submit, not the button's click, and defer the disable to a
  // later task. A submit button disabled from inside its own click listener has
  // no activation behaviour left to run, so the form never posts at all.
  function markPending(button, label, onSubmit) {
    const form = button.closest('form');
    if (!form) return;
    form.addEventListener('submit', function () {
      setTimeout(function () {
        button.disabled = true;
        button.textContent = label;
        button.classList.add('btn--working');
      }, 0);
      if (onSubmit) onSubmit(form);
    });
  }

  document.querySelectorAll('button[data-preview]').forEach(function (button) {
    markPending(button, 'Executing…', function (form) {
      const well = form.parentElement.querySelector('.preview-well')
        || document.querySelector('.preview-well');
      if (well) {
        // Never collapse the well: the skeleton holds the same height.
        well.innerHTML =
          '<div class="skeleton"><div class="skeleton__bar"></div>' +
          '<div class="skeleton__bar" style="width:70%"></div>' +
          '<div class="skeleton__bar" style="width:45%"></div></div>';
      }
    });
  });

  // An oracle call is a page-blocking POST that can run for a minute or more. With
  // no acknowledgement the reviewer reads a working request as a broken one, so the
  // wait has to be visible and the box has to refuse a second send.
  document.querySelectorAll('button[data-oracle]').forEach(function (button) {
    markPending(button, button.dataset.oracle || 'Working…', function (form) {
      const box = form.querySelector('textarea');
      if (box) box.readOnly = true;
      const note = form.querySelector('[data-oracle-note]');
      if (note) note.textContent = 'Waiting for the assistant — this can take a minute.';
    });
  });

  /* ---- Session composer ----------------------------------------------- */

  // A suggestion fills the box; it never sends. The request that reaches the
  // assistant is always one the reviewer chose to send.
  document.querySelectorAll('[data-suggest]').forEach(function (button) {
    button.addEventListener('click', function () {
      const box = document.getElementById('request');
      if (!box) return;
      box.value = button.dataset.suggest;
      box.focus();
      box.setSelectionRange(box.value.length, box.value.length);
    });
  });

  // The transcript opens at the latest turn, as a conversation should.
  const transcript = document.getElementById('transcript');
  if (transcript) transcript.scrollTop = transcript.scrollHeight;

  /* ---- Stage polling -------------------------------------------------- */

  const poll = frame && frame.dataset.poll;
  if (poll) {
    let timer = null;
    const tick = async function () {
      try {
        const response = await fetch(poll);
        if (!response.ok) return;
        const data = await response.json();
        const summary = document.getElementById('resume-summary');
        if (summary) summary.textContent = data.summary;

        const overallBar = document.getElementById('overall-bar');
        const overallText = document.getElementById('overall-text');
        if (overallBar && data.overall) {
          const fill = overallBar.querySelector('span');
          if (fill) fill.style.width = `${data.overall.pct}%`;
          overallBar.setAttribute('aria-valuenow', String(Math.round(data.overall.pct)));
        }
        if (overallText && data.overall) {
          overallText.textContent =
            `${data.overall.sealed} of ${data.overall.total} stages sealed`;
        }

        let reload = false;
        data.stages.forEach(function (stage) {
          const card = document.querySelector(`.stage-card[data-stage="${stage.id}"]`);
          if (!card) return;
          const state = card.querySelector('[data-role="state"]');
          // A finished stage changes the available actions, so reload once.
          if (state && state.textContent.trim() !== stage.display_state && !stage.active) {
            reload = true;
            return;
          }
          if (state) state.textContent = stage.display_state;
          const elapsed = card.querySelector('[data-role="elapsed"]');
          if (elapsed && stage.active) elapsed.textContent = `${stage.elapsed}s`;
          const reason = card.querySelector('[data-role="reason"]');
          if (reason && stage.reason) reason.textContent = stage.reason;
          const log = card.querySelector('[data-role="log"]');
          if (log && stage.log && stage.log.length) {
            log.textContent = stage.log.join('\n');
            log.scrollTop = log.scrollHeight;
          }
          const count = card.querySelector('[data-role="count"]');
          if (count && stage.total) count.textContent = `${stage.done} of ${stage.total}`;
          const progressText = card.querySelector('[data-role="progress-text"]');
          if (progressText && stage.progress_text) progressText.textContent = stage.progress_text;

          const subBlock = card.querySelector('[data-role="subprogress-block"]');
          const subText = card.querySelector('[data-role="subprogress-text"]');
          const subCount = card.querySelector('[data-role="subprogress-count"]');
          const subBar = card.querySelector('[data-role="subprogress-bar"]');
          if (subBlock && (stage.subtext || stage.subfraction !== null && stage.subfraction !== undefined)) {
            subBlock.classList.remove('stage-card__subprogress--hidden');
            if (subText) subText.textContent = stage.subtext || '';
            if (subCount) {
              subCount.textContent = stage.subtotal ? `${stage.subdone} of ${stage.subtotal}` : '';
            }
            if (subBar && stage.subfraction !== null && stage.subfraction !== undefined) {
              const subFill = subBar.querySelector('span');
              const subPct = Math.max(0, Math.min(100, stage.subfraction * 100));
              if (subFill) subFill.style.width = `${subPct.toFixed(1)}%`;
              subBar.setAttribute('aria-valuenow', String(Math.round(subPct)));
            }
          } else if (subBlock) {
            subBlock.classList.add('stage-card__subprogress--hidden');
            if (subText) subText.textContent = '';
            if (subCount) subCount.textContent = '';
          }

          // Swap the sweep for a real bar the moment a stage starts reporting a
          // count, and keep the width in step after that.
          const holder = card.querySelector('[data-role="progress"]');
          if (!holder) return;
          const determinate = holder.querySelector('.progress-determinate');
          if (stage.fraction === null || stage.fraction === undefined) return;
          const pct = Math.max(0, Math.min(100, stage.fraction * 100));
          if (determinate) {
            const fill = determinate.querySelector('span');
            if (fill) fill.style.width = `${pct.toFixed(1)}%`;
            determinate.setAttribute('aria-valuenow', String(Math.round(pct)));
          } else {
            holder.innerHTML =
              `<div class="progress-determinate" role="progressbar" aria-valuemin="0" ` +
              `aria-valuemax="100" aria-valuenow="${Math.round(pct)}" style="width:300px">` +
              `<span style="width:${pct.toFixed(1)}%"></span></div>`;
          }
        });
        if (reload) { window.location.reload(); return; }

        if (!data.running && timer) { clearInterval(timer); timer = null; }
      } catch (error) { /* keep polling */ }
    };
    timer = setInterval(tick, 2000);
    tick();
  }

  /* ---- Log the initial selection so a session has a starting point ---- */

  if (list && frame.dataset.selected) {
    logEvent('select', { rule_id: frame.dataset.selected });
    // The server resumes on the last candidate worked on; the list has to show it.
    // Coming back from evidence must not mean scrolling down to find your place.
    const resumed = list.querySelector('.candidate[aria-selected="true"]');
    if (resumed) resumed.scrollIntoView({ block: 'center' });
  }
})();
