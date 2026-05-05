/**
 * app.js — Ingestion Agent UI
 *
 * Ingest tab:
 *  1. User drops / selects N files
 *  2. POST /ingest (multipart) with all files → [{job_id, filename, status}]
 *  3. Each job_id gets a table row and a polling loop (GET /ingest/{job_id})
 *  4. Row updates in-place until status is terminal
 *
 * Chat tab:
 *  1. User types a question and clicks Send
 *  2. POST /query with {messages, top_k, filters} → SSE stream
 *  3. SSE events: citations → token(s) → done | error
 *  4. Messages are rendered incrementally; citations shown in a side panel
 */

const POLL_INTERVAL_MS = 1500;
const TERMINAL = new Set(['ingested', 'updated', 'skipped', 'error', 'rejected']);

// ── DOM refs — Ingest ─────────────────────────────────────────────────────────
const dropZone   = document.getElementById('drop-zone');
const fileInput  = document.getElementById('file-input');
const tbody      = document.getElementById('jobs-tbody');
const btnClear   = document.getElementById('btn-clear');
const emptyState = document.getElementById('empty-state');
const resultsSec = document.getElementById('results-section');

// ── DOM refs — Chat ───────────────────────────────────────────────────────────
const chatMessages   = document.getElementById('chat-messages');
const chatInput      = document.getElementById('chat-input');
const chatSendBtn    = document.getElementById('chat-send-btn');
const chatClearBtn   = document.getElementById('chat-clear-btn');
const chatTopK       = document.getElementById('chat-top-k');
const chatFilterType = document.getElementById('chat-filter-type');
const chatCitations  = document.getElementById('chat-citations');
const citationsList  = document.getElementById('citations-list');
const citationsClose = document.getElementById('citations-close');

// ── Tab switching ─────────────────────────────────────────────────────────────
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('tab-active'));
    document.querySelectorAll('.tab-panel').forEach(p => { p.style.display = 'none'; });
    btn.classList.add('tab-active');
    document.getElementById('tab-' + btn.dataset.tab).style.display = '';
  });
});

// ── Drag & drop ───────────────────────────────────────────────────────────────
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  handleFiles([...e.dataTransfer.files]);
});
fileInput.addEventListener('change', () => {
  handleFiles([...fileInput.files]);
  fileInput.value = '';
});

btnClear.addEventListener('click', () => {
  tbody.innerHTML = '';
  showEmpty(true);
});

// ── Upload ────────────────────────────────────────────────────────────────────
async function handleFiles(files) {
  if (!files.length) return;
  showEmpty(false);

  const fd = new FormData();
  files.forEach(f => fd.append('files', f));

  const placeholders = files.map(f => addRow({ filename: f.name, status: 'queued', job_id: null }));

  let results;
  try {
    const res = await fetch('/ingest', { method: 'POST', body: fd });
    results = await res.json();
  } catch (err) {
    placeholders.forEach((tr, i) => updateRow(tr, {
      filename: files[i].name, status: 'error', error: String(err)
    }));
    return;
  }

  results.forEach((job, i) => {
    const tr = placeholders[i];
    updateRow(tr, job);
    if (job.job_id && !TERMINAL.has(job.status)) {
      poll(tr, job.job_id);
    }
  });
}

// ── Polling ───────────────────────────────────────────────────────────────────
function poll(tr, jobId) {
  const interval = setInterval(async () => {
    try {
      const res = await fetch(`/ingest/${jobId}`);
      if (!res.ok) return;
      const job = await res.json();
      updateRow(tr, job);
      if (TERMINAL.has(job.status)) clearInterval(interval);
    } catch (_) { /* network blip — keep polling */ }
  }, POLL_INTERVAL_MS);
}

// ── Table helpers ─────────────────────────────────────────────────────────────
function addRow(job) {
  const tr = document.createElement('tr');
  tr.innerHTML = rowHTML(job);
  tbody.prepend(tr);
  return tr;
}

function updateRow(tr, job) {
  tr.innerHTML = rowHTML(job);
}

function rowHTML(job) {
  const statusBadge = badgeHTML(job.status);
  const hash = job.document_id
    ? `<div class="hash">${job.document_id.slice(0, 16)}…</div>`
    : '—';
  const chunks = job.chunks_written != null && job.chunks_written > 0
    ? `<strong>${job.chunks_written}</strong>`
    : (job.status === 'skipped' ? '<span style="color:var(--text-dim)">skipped</span>' : '—');
  const duration = job.duration_ms ? `${job.duration_ms.toLocaleString()} ms` : '—';
  const timings  = timingsHTML(job.stage_timings || {});
  const errBlock = job.error ? `<div class="error-msg">${escHtml(job.error)}</div>` : '';

  return `
    <td><div class="filename" title="${escHtml(job.filename)}">${escHtml(job.filename)}</div></td>
    <td>${statusBadge}</td>
    <td>${hash}</td>
    <td>${chunks}</td>
    <td>${duration}${timings}${errBlock}</td>
  `;
}

function badgeHTML(status) {
  const icons = {
    queued:   '•',
    running:  '<span class="spinner"></span>',
    ingested: '✓',
    updated:  '✓',
    skipped:  '⟳',
    error:    '✕',
    rejected: '✕',
  };
  const icon = icons[status] || '•';
  return `<span class="badge badge-${status}">${icon} ${status}</span>`;
}

function timingsHTML(timings) {
  const entries = Object.entries(timings);
  if (!entries.length) return '';
  const maxMs = Math.max(...entries.map(([, v]) => v), 1);
  const items = entries.map(([stage, ms]) => {
    const pct = Math.round((ms / maxMs) * 100);
    return `
      <span class="timing-item">
        <span>${stage}</span>
        <span class="timing-bar-wrap"><span class="timing-bar" style="width:${pct}%"></span></span>
        <span>${ms} ms</span>
      </span>`;
  }).join('');
  return `<div class="timings">${items}</div>`;
}

function escHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function showEmpty(show) {
  emptyState.style.display = show ? 'block' : 'none';
}

// ── Chat — state ──────────────────────────────────────────────────────────────
/** @type {{role: string, content: string}[]} */
let chatHistory = [];
let chatStreaming = false;

// ── Chat — input controls ──────────────────────────────────────────────────────
chatInput.addEventListener('input', () => {
  chatSendBtn.disabled = chatInput.value.trim() === '' || chatStreaming;
});

chatInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    if (!chatSendBtn.disabled) sendMessage();
  }
});

chatSendBtn.addEventListener('click', sendMessage);

chatClearBtn.addEventListener('click', () => {
  chatHistory = [];
  chatMessages.innerHTML = `
    <div class="chat-welcome">
      <div class="chat-welcome-icon">💬</div>
      <h3>Ask about your documents</h3>
      <p>Upload and ingest files first, then ask questions here.<br/>
         Powered by LlamaIndex Workflow — HyDE · hybrid retrieval · RRF · LLM reranking.</p>
    </div>`;
  chatCitations.style.display = 'none';
});

citationsClose.addEventListener('click', () => {
  chatCitations.style.display = 'none';
});

// ── Chat — send ───────────────────────────────────────────────────────────────
async function sendMessage() {
  const text = chatInput.value.trim();
  if (!text || chatStreaming) return;

  // Clear welcome message on first message
  const welcome = chatMessages.querySelector('.chat-welcome');
  if (welcome) welcome.remove();

  chatInput.value = '';
  chatSendBtn.disabled = true;
  chatStreaming = true;

  // Append user bubble
  chatHistory.push({ role: 'user', content: text });
  appendBubble('user', text);

  // Append empty assistant bubble (will be filled by stream)
  const assistantEl = appendBubble('assistant', '');
  const assistantContent = assistantEl.querySelector('.bubble-content');
  assistantContent.innerHTML = '<span class="spinner"></span>';

  // Build request body
  const body = {
    messages: chatHistory,
    top_k: parseInt(chatTopK.value) || 20,
    max_context_tokens: 6000,
  };
  const filterType = chatFilterType.value.trim();
  if (filterType) body.filters = { input_type: filterType };

  let assistantText = '';

  try {
    const resp = await fetch('/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let firstToken = true;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // Parse SSE lines
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';

      let event = '';
      for (const line of lines) {
        if (line.startsWith('event: ')) {
          event = line.slice(7).trim();
        } else if (line.startsWith('data: ')) {
          const dataStr = line.slice(6).trim();
          let data;
          try { data = JSON.parse(dataStr); } catch { continue; }

          if (event === 'citations') {
            renderCitations(data);
          } else if (event === 'token') {
            if (firstToken) {
              assistantContent.innerHTML = '';
              firstToken = false;
            }
            assistantText += data.text;
            assistantContent.textContent = assistantText;
            chatMessages.scrollTop = chatMessages.scrollHeight;
          } else if (event === 'done') {
            // nothing extra needed
          } else if (event === 'error') {
            assistantContent.innerHTML = `<span class="chat-error">${escHtml(data.detail)}</span>`;
          }
          event = '';
        }
      }
    }

    // Add final assistant message to history
    if (assistantText) {
      chatHistory.push({ role: 'assistant', content: assistantText });
    }

  } catch (err) {
    assistantContent.innerHTML = `<span class="chat-error">${escHtml(String(err))}</span>`;
  } finally {
    chatStreaming = false;
    chatSendBtn.disabled = chatInput.value.trim() === '';
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }
}

// ── Chat — DOM helpers ────────────────────────────────────────────────────────
function appendBubble(role, content) {
  const div = document.createElement('div');
  div.className = `chat-bubble chat-bubble-${role}`;
  div.innerHTML = `
    <div class="bubble-role">${role === 'user' ? 'You' : 'Assistant'}</div>
    <div class="bubble-content">${escHtml(content)}</div>
  `;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return div;
}

function renderCitations(citations) {
  if (!citations || !citations.length) return;
  citationsList.innerHTML = citations.map(c => `
    <li class="citation-item">
      <span class="citation-index">[${c.index}]</span>
      <div class="citation-body">
        <div class="citation-source">${escHtml(c.source)}</div>
        <div class="citation-breadcrumb">${escHtml(c.breadcrumb)}</div>
        <div class="citation-score">score ${c.score.toFixed(3)}</div>
        <div class="citation-preview">${escHtml(c.preview)}</div>
      </div>
    </li>
  `).join('');
  chatCitations.style.display = 'flex';
}

// ── Init ──────────────────────────────────────────────────────────────────────
showEmpty(true);
