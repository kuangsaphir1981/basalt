const { invoke, Channel } = window.__TAURI__.core;

// Variant ids currently downloading. The downloaded-model list reads the file
// on disk (a snapshot that lags the live progress events); knowing which one
// is active lets us label it "下载中…" instead of showing two competing
// percentages like "95.4%" vs "97%".
const activeDownloadIds = new Set();

function $(id) { return document.getElementById(id); }
function toast(msg) {
  const t = $('toast');
  t.textContent = msg; t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 3000);
}
function fmtSize(bytes) {
  if (!bytes) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0; let v = bytes;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(1)} ${units[i]}`;
}
function fmtEta(seconds) {
  if (!isFinite(seconds) || seconds < 0) return '—';
  if (seconds < 60) return `${Math.ceil(seconds)} 秒`;
  const m = Math.floor(seconds / 60);
  if (m < 60) return `${m} 分 ${Math.ceil(seconds % 60)} 秒`;
  return `${Math.floor(m / 60)} 小时 ${m % 60} 分`;
}

document.querySelectorAll('.nav').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.nav').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    $('page-' + btn.dataset.page).classList.add('active');
    if (btn.dataset.page === 'logs') refreshLog();
    if (btn.dataset.page === 'control') refreshStatus();
    if (btn.dataset.page === 'storage') refreshPaths();
    if (btn.dataset.page === 'api') { refreshApi(); refreshRequests(); }
  });
});

function setStatus(text, cls = '') {
  $('statusText').textContent = text;
  $('statusPill').className = 'status-pill ' + cls;
}

async function checkEnv() {
  setStatus('环境检测中...');
  try {
    const env = await invoke('check_environment');
    const card = (label, value, detail, ok) =>
      `<div class="check-card ${ok ? 'ok' : 'warn'}">
        <div class="label">${label}</div>
        <div class="value">${value}</div>
        <div class="detail">${detail || ''}</div>
      </div>`;
    const gpu = env.gpu;
    let html = '';
    html += card('显卡', gpu ? gpu.name : '未检测到', gpu ? `计算能力 ${gpu.computeCapability} · 驱动 ${gpu.driverVersion}` : '需要 NVIDIA 显卡', gpu && gpu.isBlackwell);
    if (gpu) {
      html += card('显存', `${(gpu.vramTotalMib / 1024).toFixed(0)} GB`, `可用 ${(gpu.vramFreeMib / 1024).toFixed(1)} GB`, gpu.vramTotalMib >= 16000);
      html += card('驱动', gpu.driverVersion, gpu.driverOk ? '满足 R580+ 要求' : '需要更新到 R580+', gpu.driverOk);
    }
    html += card('内存', `${env.ramTotalGb.toFixed(1)} GB`, `可用 ${env.ramFreeGb.toFixed(1)} GB`, env.ramTotalGb >= 32);

    // Model disk first — this is where large model files actually go.
    if (env.modelDisk) {
      const md = env.modelDisk;
      window.__modelDiskFree = md.freeGb;
      html += card('模型盘 ' + md.mount, `${md.freeGb.toFixed(1)} GB 可用`, `共 ${md.totalGb.toFixed(1)} GB · 存放模型文件`, md.freeGb >= 60);
    }
    // Show all real disks.
    for (const d of (env.disks || [])) {
      if (env.modelDisk && d.mount === env.modelDisk.mount) continue;
      html += card('磁盘 ' + d.mount, `${d.freeGb.toFixed(1)} GB 可用`, `共 ${d.totalGb.toFixed(1)} GB`, true);
    }
    html += card('Python', env.pythonVersion || '未检测到', env.pythonVersion ? '服务进程依赖' : '需要 Python 3.10+', !!env.pythonVersion);

    if (env.issues && env.issues.length) {
      html += '<div style="grid-column:1/3">' + env.issues.map(i => `<div class="issue-card">${i}</div>`).join('') + '</div>';
    }
    $('envChecks').innerHTML = html;
    if (env.ready) setStatus('环境就绪', 'ok');
    else setStatus('有问题需处理', 'warn');
  } catch (e) {
    $('envChecks').innerHTML = `<div class="issue-card">检测失败: ${e}</div>`;
    setStatus('检测失败', 'warn');
  }
}

async function refreshEngines() {
  try {
    const list = await invoke('list_installed_engines');
    $('engineList').innerHTML = list.length
      ? list.map(e => `<div class="list-item"><span>Basalt v${e.version}</span><span class="tag">已安装</span></div>`).join('')
      : '<div class="list-empty">尚未安装引擎</div>';
    const cfgEngine = $('cfgEngine');
    if (!cfgEngine.value && list.length) cfgEngine.value = list[0].version;
  } catch (e) { toast('刷新失败: ' + e); }
}

// ---- Runtime dependencies (CUDA DLLs + Python venv) ----
async function refreshRuntime() {
  try {
    const r = await invoke('check_runtime');
    const item = (label, ready, detail) =>
      `<div class="check-card ${ready ? 'ok' : 'warn'}">
        <div class="label">${label}</div>
        <div class="value">${ready ? '✓ 已就绪' : '✗ 缺失'}</div>
        <div class="detail">${detail || ''}</div>
      </div>`;
    let html = '';
    if (!r.version) {
      $('runtimeChecks').innerHTML = '<div class="check-card warn"><div class="label">运行环境</div><div class="value">未安装引擎</div><div class="detail">请先下载 Basalt 引擎包</div></div>';
      $('runtimeTag').textContent = '未安装引擎';
      $('runtimeTag').className = 'tag';
      return;
    }
    html += item('CUDA cuBLAS 13', r.cublasReady, 'cublas64_13.dll / cublasLt64_13.dll');
    html += item('CUDA 混合运行时', r.hybridReady, 'nvcudart_hybrid64.dll（来自显卡驱动）');
    html += item('Python 环境', r.venvReady, '.venv + requirements.txt');
    $('runtimeChecks').innerHTML = html;
    $('runtimeTag').textContent = r.allReady ? '全部就绪' : '需要补齐';
    $('runtimeTag').className = 'tag ' + (r.allReady ? 'ok' : 'warn');
  } catch (e) {
    $('runtimeChecks').innerHTML = '<div class="check-card warn"><div class="label">运行环境</div><div class="value">检测失败</div><div class="detail">' + e + '</div></div>';
  }
}

async function prepareRuntime() {
  const btn = $('btnPrepareRuntime');
  btn.disabled = true;
  const logEl = $('runtimeLog');
  logEl.classList.remove('hidden');
  logEl.textContent = '';
  const channel = setupProgress($('runtimeProgress'), $('runtimeFill'), $('runtimeProgressText'));
  // Intercept log events to append to runtime log too.
  const origOnMessage = channel.onmessage;
  channel.onmessage = (payload) => {
    origOnMessage(payload);
    const e = payload.event || payload;
    const data = payload.data || payload;
    if (e === 'log' && data.line) {
      logEl.textContent += data.line + '\n';
      logEl.scrollTop = logEl.scrollHeight;
    }
  };
  try {
    await invoke('prepare_runtime', { onEvent: channel });
    toast('运行环境已补齐，可以启动引擎了');
    refreshRuntime();
  } catch (e) {
    toast('补齐失败: ' + e);
    logEl.textContent += '\n✗ 错误: ' + e + '\n';
  } finally {
    btn.disabled = false;
  }
}

async function refreshModels() {
  try {
    const models = await invoke('list_models');
    const downloaded = await invoke('list_downloaded_models');
    const downloadedIds = new Set(downloaded.map(d => d.id));
    // Clean id -> display name map for resume buttons (no status badges).
    window.__modelVariantLabels = {};
    models.forEach(m => m.variants.forEach(v => {
      window.__modelVariantLabels[v.id] = m.name;
    }));
    $('modelList').innerHTML = models.map(m => {
      const options = m.variants.map(v => `<option value="${v.id}">${v.label} — ${v.sizeGb.toFixed(1)} GB</option>`).join('');
      const firstVariant = m.variants[0];
      const isDone = downloadedIds.has(m.id);
      return `<div class="model-card">
        <h3>${m.name}</h3>
        <div class="meta">上下文 ${m.context} · ${m.vramHint}</div>
        <div class="form-row" style="margin-bottom:10px">
          <select class="variant-select" data-model="${m.id}">
            ${options}
          </select>
        </div>
        <div class="gguf-meta" style="margin-bottom:10px">${firstVariant.note}</div>
        <button class="btn ${isDone ? 'ghost' : 'primary'} download-btn" data-model="${m.id}" ${isDone ? 'disabled' : ''}>
          ${isDone ? '已下载' : '下载'}
        </button>
      </div>`;
    }).join('');
    document.querySelectorAll('.variant-select').forEach(sel => {
      sel.addEventListener('change', () => {
        const m = models.find(x => x.id === sel.dataset.model);
        const v = m.variants.find(x => x.id === sel.value);
        const note = sel.parentElement.parentElement.querySelector('.gguf-meta');
        if (note && v) note.textContent = v.note;
        const diskFree = window.__modelDiskFree;
        if (v && diskFree && v.sizeGb > diskFree) {
          note.textContent += ` ⚠ 磁盘空间不足（可用 ${diskFree.toFixed(0)} GB）`;
        }
      });
    });
    document.querySelectorAll('.download-btn').forEach(b => {
      b.addEventListener('click', () => {
        const sel = document.querySelector(`.variant-select[data-model="${b.dataset.model}"]`);
        downloadModel(sel.value, b);
      });
    });
    $('downloadedList').innerHTML = downloaded.length
      ? downloaded.map(d => {
          // Status and progress are separate boxes with different colors:
          // status = what state the file is in, progress = how much is on disk.
          let statusBox, progressBox = '';
          if (!d.valid) {
            statusBox = `<span class="tag warn-tag">格式不符</span>`;
          } else if (d.complete) {
            statusBox = `<span class="tag ok">可用</span>`;
          } else if (activeDownloadIds.has(d.id)) {
            statusBox = `<span class="tag warn">下载中…</span>`;
          } else {
            statusBox = `<span class="tag warn">未完成</span>`;
            progressBox = `<span class="tag progress">已完成 ${d.progress.toFixed(1)}%</span>`;
          }
          const badge = statusBox + progressBox;
          const short = d.path.length > 60 ? '…' + d.path.slice(-57) : d.path;
          const sizeLine = d.complete
            ? `${d.sizeGb.toFixed(1)} GB`
            : `${d.sizeGb.toFixed(1)} / ${(d.expectedSize / 1024 / 1024 / 1024).toFixed(1)} GB`;
          // Incomplete known models can be resumed from their breakpoint.
          const resumeBtn = (!d.complete && d.resumeVariantId)
            ? `<button class="btn primary resume-model" data-variant="${d.resumeVariantId}" style="margin-left:6px">续传</button>` : '';
          const useBtn = d.complete
            ? `<button class="btn ghost use-model" data-path="${d.path}">选用</button>` : '';
          // During an active download the live panel owns the progress bar;
          // the on-disk snapshot here lags behind and would look contradictory.
          const progressBar = (!d.complete && d.valid && !activeDownloadIds.has(d.id))
            ? `<div class="mini-progress"><div class="mini-progress-fill" style="width:${d.progress.toFixed(1)}%"></div></div>` : '';
          return `<div class="list-item model-found">
            <div>
              <div>${d.name} ${badge}</div>
              <div class="path-hint" title="${d.path}">${short}</div>
              ${progressBar}
            </div>
            <div style="text-align:right">
              <div>${sizeLine}</div>
              ${useBtn}${resumeBtn}
            </div>
          </div>`;
        }).join('')
      : '<div class="list-empty">未找到模型。可将 .basalt 文件放入模型目录后点「重新扫描」，或直接下载。</div>';
    document.querySelectorAll('.use-model').forEach(b => {
      b.addEventListener('click', () => {
        $('cfgModel').value = b.dataset.path;
        toast('已选用模型，请到「启动控制」确认');
      });
    });
    // Resume an incomplete model download from the breakpoint (aria2 -c).
    document.querySelectorAll('.resume-model').forEach(b => {
      b.addEventListener('click', () => {
        downloadModel(b.dataset.variant, b);
      });
    });
    const cfgModel = $('cfgModel');
    const firstComplete = downloaded.find(d => d.complete && d.valid);
    if (!cfgModel.value && firstComplete) cfgModel.value = firstComplete.path;
    const completeCount = downloaded.filter(d => d.complete && d.valid).length;
    const partialCount = downloaded.filter(d => d.valid && !d.complete).length;
    $('scanInfo').textContent = downloaded.length
      ? `扫描到 ${downloaded.length} 个模型文件（${completeCount} 个完整可用${partialCount ? `，${partialCount} 个未完成可续传` : ''}）`
      : '扫描完成，未找到 .basalt 模型文件';
  } catch (e) {
    toast('加载模型失败: ' + e);
    $('scanInfo').textContent = '扫描失败: ' + e;
  }
}

function setupProgress(area, fill, text, options = {}) {
  const { panel, titleEl, badgeEl, label } = options;
  if (area.classList.contains('hidden')) area.classList.remove('hidden');
  if (panel) {
    panel.classList.remove('idle');
    if (badgeEl) { badgeEl.textContent = '准备中'; badgeEl.classList.remove('active'); }
  }
  fill.style.width = '0%';
  text.dataset.lastProgress = '';
  // Title carries only the clean model name; the percentage belongs in the
  // badge (live session progress) so the two never mix into one confusing line.
  if (label && titleEl) titleEl.textContent = `正在下载：${label}`;
  text.textContent = '正在启动下载引擎...';

  // Dedicated stats row (speed / size / ETA / connections). The plain text
  // line below is frequently replaced by aria2 log messages, so the key
  // numbers must live in their own fixed elements.
  const stats = {};
  area.querySelectorAll('[data-stat]').forEach(el => { stats[el.dataset.stat] = el; });
  const setStat = (key, value, warn = false) => {
    const el = stats[key];
    if (!el) return;
    el.textContent = value;
    el.classList.toggle('warn', warn);
  };
  Object.values(stats).forEach(el => { el.textContent = '—'; el.classList.remove('warn'); });

  let lastSessionBytes = 0;
  let lastMoveTs = 0;
  let smoothSpeed = 0;
  let sampleBytes = 0;
  let sampleTs = 0;
  let stalled = false;
  let lastStatus = '';
  // Liveness comes from aria2's RPC `completedLength` via `sessionBytes`,
  // which advances with every written byte. The bitfield `downloaded` only
  // moves once per 10MiB piece and must never be used for stall detection.
  // The RPC also gives us explicit status/errorCode — no more guessing.
  const STALL_MS = 25000;
  const stallTimer = setInterval(() => {
    if (text.dataset.lastProgress === 'done' || !lastMoveTs) return;
    if (Date.now() - lastMoveTs > STALL_MS) {
      stalled = true;
      setStat('speed', '⚠ 已停滞', true);
      setStat('eta', '⚠ 检查网络/链接', true);
    }
  }, 5000);
  const channel = new Channel();
  channel.onmessage = (payload) => {
    const e = payload.event || payload;
    const data = payload.data || payload;
    if (e === 'progress') {
      const pct = data.total ? (data.downloaded / data.total) * 100 : 0;
      fill.style.width = pct.toFixed(1) + '%';
      const now = Date.now();
      // engine is now "aria2/<status>" from the official RPC. Show the real
      // aria2 state (active / waiting / paused / error) in the connection cell.
      const engineRaw = String(data.engine || '');
      const ariaState = engineRaw.startsWith('aria2/') ? engineRaw.slice(6) : '';
      lastStatus = ariaState;
      // Use the live RPC counter for liveness, never the coarse bitfield.
      const live = Number.isFinite(data.sessionBytes) ? data.sessionBytes : data.downloaded;
      if (live > lastSessionBytes) { lastSessionBytes = live; lastMoveTs = now; stalled = false; }
      if (!lastMoveTs) lastMoveTs = now;
      if (!sampleTs) { sampleBytes = live; sampleTs = now; }
      // Speed: same approach as Ghost Downloader's SpeedMeter — accumulate
      // bytes and measure the delta each tick. Prefer aria2's DL when present;
      // otherwise derive from the live session byte delta (never from the
      // stepwise bitfield, which reads 0 most seconds on a slow download).
      let instant = data.speedBps || 0;
      const sampleDelta = live - sampleBytes;
      if (now - sampleTs >= 1000 && sampleDelta > 0) {
        const measured = Math.round(sampleDelta * 1000 / (now - sampleTs));
        // Trust our own measurement when DL is missing OR clearly stale.
        if (!instant || measured > instant * 0.4) instant = measured;
        sampleBytes = live;
        sampleTs = now;
      }
      // Exponential smoothing avoids an ETA that jumps wildly every second.
      if (instant > 0) smoothSpeed = smoothSpeed ? smoothSpeed * 0.7 + instant * 0.3 : instant;
      // Stall only when the LIVE RPC bytes stop advancing — not when the
      // displayed bitfield percentage stands still for a few seconds.
      // aria2's explicit "paused"/"error" states take priority over the timer.
      const stateIsStalled = ariaState === 'error' || ariaState === 'paused';
      const isStalled = stateIsStalled || stalled || (now - lastMoveTs > STALL_MS && pct < 99.9);
      const shownSpeed = isStalled ? 0 : smoothSpeed;
      const remaining = Math.max((data.total || 0) - data.downloaded, 0);
      setStat('speed', isStalled ? '⚠ 已停滞' : (shownSpeed ? `${fmtSize(shownSpeed)}/s` : '—'), isStalled);
      setStat('size', `${fmtSize(data.downloaded)} / ${data.total ? fmtSize(data.total) : '?'}`);
      setStat('eta', stateIsStalled ? `⚠ ${ariaState === 'error' ? 'aria2 报错' : '已暂停'}` : (isStalled ? '⚠ 检查网络/链接' : (shownSpeed && remaining ? fmtEta(remaining / shownSpeed) : (pct >= 99.9 ? '即将完成' : '—'))), isStalled);
      const label = ariaState ? `aria2 ${ariaState}` : 'aria2';
      setStat('conn', `${data.connections || '0'} · ${label}`);
      text.textContent = `${pct.toFixed(1)}% · ${fmtSize(data.downloaded)} / ${data.total ? fmtSize(data.total) : '?'} · ${shownSpeed ? fmtSize(shownSpeed) + '/s' : ''}`;
      // Backend now reports total on-disk progress (same basis as the model
      // list), so use the same "已完成" wording for consistency.
      if (badgeEl) { badgeEl.textContent = `已完成 ${pct.toFixed(1)}%`; badgeEl.classList.add('active'); }
    } else if (e === 'log') {
      if (data.line && text.dataset.lastProgress !== 'done') {
        text.textContent = data.line;
        if (badgeEl && badgeEl.textContent === '准备中') badgeEl.textContent = data.line.length > 24 ? data.line.slice(0, 24) + '…' : data.line;
        // A rate-limit / expired-URL warning should also surface in the stats row.
        if (/限流|过期|expired|403|429/i.test(data.line)) setStat('eta', '⚠ ' + data.line.slice(0, 16), true);
      }
    } else if (e === 'done') {
      clearInterval(stallTimer);
      text.dataset.lastProgress = 'done';
      fill.style.width = '100%';
      text.textContent = '✓ 下载完成';
      setStat('speed', '完成');
      setStat('eta', '已完成');
      if (badgeEl) { badgeEl.textContent = '完成'; badgeEl.classList.add('active'); }
    } else if (e === 'error') {
      clearInterval(stallTimer);
      text.textContent = '✗ 错误: ' + data.message;
      setStat('eta', '✗ 失败', true);
      if (badgeEl) { badgeEl.textContent = '失败'; badgeEl.classList.remove('active'); }
    }
  };
  return channel;
}

async function downloadEngine() {
  const version = $('engineVersion').value.trim();
  if (!version) return toast('请输入版本号');
  const handler = setupProgress($('engineProgress'), $('engineFill'), $('engineProgressText'));
  const btn = $('btnDownloadEngine'); btn.disabled = true;
  try {
    await invoke('download_engine', { version, onEvent: handler });
    toast('引擎安装完成');
    refreshEngines();
  } catch (e) { toast('安装失败: ' + e); }
  finally { btn.disabled = false; }
}

async function downloadModel(variantId, btn) {
  // Determine a clean label. NEVER scrape the row's DOM text here: it contains
  // status badges like "未完成 98.7%", which would leak into the progress title
  // and produce "正在下载：模型 未完成 98.7%" next to a different live badge %.
  let label = '';
  const card = btn.closest('.model-card');
  const sel = card ? card.querySelector('.variant-select') : null;
  if (sel && sel.selectedIndex >= 0) {
    label = sel.options[sel.selectedIndex].text.split(' — ')[0].trim();
  }
  if (!label) {
    // Resume button: look up the variant/model name from the freshly loaded
    // model list instead of the DOM text (which includes badges).
    label = (window.__modelVariantLabels || {})[variantId]
      || variantId.replace(/-/g, ' ');
  }
  const handler = setupProgress($('modelProgress'), $('modelFill'), $('modelProgressText'), {
    panel: $('modelProgress'),
    titleEl: $('modelProgressTitle'),
    badgeEl: $('modelProgressBadge'),
    label,
  });
  btn.disabled = true; btn.textContent = '下载中...';
  activeDownloadIds.add(variantId);
  // Refresh the on-disk snapshot occasionally so completed/renamed files show
  // up without waiting for the whole download to finish. The badge for the
  // active file stays "下载中…" so the two views never contradict each other.
  const refreshTimer = setInterval(() => refreshModels(), 5000);
  try {
    await invoke('download_model', { variantId, onEvent: handler });
    toast('模型下载完成');
  } catch (e) { toast('下载失败: ' + e); $('modelProgressBadge').textContent = '失败'; $('modelProgressText').textContent = '✗ ' + e; btn.disabled = false; btn.textContent = '下载'; }
  finally {
    clearInterval(refreshTimer);
    activeDownloadIds.delete(variantId);
    refreshModels();
  }
}

async function refreshGguf() {
  try {
    const files = await invoke('list_gguf_files');
    $('ggufInfo').textContent = files.length
      ? `找到 ${files.length} 个 GGUF 文件。转换只需一次，之后可直接长期使用。`
      : '模型目录中未找到 GGUF 文件。';
    $('ggufList').innerHTML = files.map((g, i) => {
      const short = g.path.length > 70 ? '…' + g.path.slice(-67) : g.path;
      const archTag = g.detectedArch
        ? `<span class="tag">${g.detectedArch}</span>`
        : `<span class="tag warn-tag">架构不匹配</span>`;
      const mmprojTag = g.isMmproj ? `<span class="tag warn-tag">视觉投影(非主模型)</span>` : '';
      return `<div class="list-item gguf-item">
        <div class="gguf-row">
          <span class="gguf-name">${g.name}</span>
          <span>${g.sizeGb.toFixed(1)} GB</span>
        </div>
        <div class="gguf-row">
          <span class="gguf-meta" title="${g.path}">${short} ${archTag} ${mmprojTag}</span>
          <button class="btn ${g.detectedArch && !g.isMmproj ? 'primary' : 'ghost'} convert-btn" data-index="${i}">${g.detectedArch && !g.isMmproj ? '预检并转换' : '尝试转换'}</button>
        </div>
      </div>`;
    }).join('');
    document.querySelectorAll('.convert-btn').forEach(b => {
      b.addEventListener('click', () => convertGguf(files[parseInt(b.dataset.index)], b));
    });
  } catch (e) {
    $('ggufInfo').textContent = '扫描失败: ' + e;
  }
}

async function convertGguf(gguf, btn) {
  const defaultName = gguf.suggestedName;
  const name = prompt('转换后的模型名称（直接回车用默认值）：', defaultName);
  if (name === null) return;

  const outName = (name.trim() || defaultName).replace(/[^\w\-\.]/g, '_') + '.basalt';
  const parentDir = gguf.path.replace(/[\\/][^\\/]*$/, '');
  const outputPath = parentDir + '\\' + outName;

  if (!confirm(`开始转换？\n\n输入: ${gguf.name} (${gguf.sizeGb.toFixed(1)} GB)\n输出: ${outputPath}\n\n转换是 CPU 密集操作，大文件可能需要几十分钟。`)) return;

  btn.disabled = true; btn.textContent = '预检中...';
  $('convertProgress').classList.remove('hidden');
  $('convertFill').style.width = '0%';
  $('convertLog').textContent = '';
  $('convertLog').textContent += '正在预检 GGUF 是否可转换（不写入文件）...\n';

  // Preflight: verify the GGUF is convertible before committing to a long run.
  try {
    const preflight = await invoke('check_gguf_convertible', { ggufPath: gguf.path });
    $('convertLog').textContent += '预检通过: ' + preflight + '\n';
  } catch (e) {
    $('convertLog').textContent += '预检失败: ' + e + '\n';
    $('convertProgressText').textContent = '该文件无法转换';
    toast('预检失败：该 GGUF 不符合 Basalt 要求');
    btn.disabled = false; btn.textContent = '转换';
    return;
  }

  btn.textContent = '转换中...';

  const channel = new Channel();
  channel.onmessage = (payload) => {
    const e = payload.event || payload;
    const data = payload.data || payload;
    if (e === 'log') {
      const log = $('convertLog');
      log.textContent += data.line + '\n';
      log.scrollTop = log.scrollHeight;
    } else if (e === 'progress') {
      $('convertFill').style.width = data.percent + '%';
      $('convertProgressText').textContent = `${data.stage} (${data.percent}%)`;
    } else if (e === 'done') {
      $('convertFill').style.width = '100%';
      $('convertProgressText').textContent = '转换完成！模型已出现在「已下载的模型」列表';
      toast('转换完成');
      refreshModels();
    } else if (e === 'error') {
      $('convertProgressText').textContent = '转换失败: ' + data.message;
    }
  };

  try {
    await invoke('convert_gguf', {
      ggufPath: gguf.path,
      outputPath: outputPath,
      modelName: name.trim() || defaultName,
      mmprojPath: null,
      onEvent: channel,
    });
  } catch (e) {
    toast('转换失败: ' + e);
    $('convertLog').textContent += '\n错误: ' + e + '\n';
    $('convertProgressText').textContent = '转换失败: ' + e;
  } finally {
    btn.disabled = false; btn.textContent = '转换';
  }
}

// Context mode: auto uses a safe 64K for agent clients; manual uses the
// advanced input. Switch visibility of the manual field accordingly.
function syncContextMode() {
  const mode = $('cfgContextMode').value;
  $('ctxManualRow').style.display = mode === 'manual' ? '' : 'none';
  $('ctxAutoHint').style.display = mode === 'auto' ? '' : 'none';
}

async function saveConfig() {
  const ecRaw = $('cfgExpertCache').value.trim();
  const vrRaw = $('cfgVramReserve').value.trim();
  const mcRaw = $('cfgMaxContext').value.trim();
  const ctxMode = $('cfgContextMode').value;
  // auto = 131072 (safe for long WorkBuddy / Claude Code agent sessions)
  const maxContext = ctxMode === 'auto' ? 131072 : (mcRaw === '' ? 131072 : parseInt(mcRaw));
  const config = {
    engineVersion: $('cfgEngine').value.trim(),
    port: parseInt($('cfgPort').value) || 8080,
    modelPath: $('cfgModel').value.trim(),
    kv: $('cfgKv').value,
    gpu: $('cfgGpu').value.trim() || '0',
    expertCache: ecRaw === '' ? null : parseInt(ecRaw),
    vramReserveMib: vrRaw === '' ? null : parseInt(vrRaw),
    maxContext,
    fitMaxTokens: $('cfgFitMaxTokens').checked,
    vision: $('cfgVision') ? $('cfgVision').value : 'dynamic',
    residentExperts: false,
  };
  try {
    await invoke('save_config', { config });
    toast('配置已保存');
  } catch (e) { toast('保存失败: ' + e); }
}

// 低显存一键预设：把大模型权重与 KV 压力放到内存，显卡只放部分专家。
// Inkling 2 Mini 在本机 16GB 卡 + 128K 上下文下实测 expert-cache=1600 最快；
// 其他模型仍使用更保守的 1200，避免显存不足。
function applyLowVramPreset() {
  const model = ($('cfgModel') && $('cfgModel').value || '').toLowerCase();
  const inkling = model.includes('inkling');
  const cache = inkling ? '1600' : '1200';
  $('cfgKv').value = 'nvfp4';
  $('cfgExpertCache').value = cache;
  $('cfgVramReserve').value = '300';
  $('cfgMaxContext').value = '131072';
  $('cfgContextMode').value = 'auto';
  syncContextMode();
  $('cfgFitMaxTokens').checked = true;
  // Keep image input on: `dynamic` holds no VRAM at rest on the 16GB preset.
  if ($('cfgVision')) $('cfgVision').value = 'dynamic';
  if ($('expertCacheHint')) {
    $('expertCacheHint').textContent = inkling
      ? 'Inkling 2 Mini 实测最优：1600 专家驻留显存；1800 在 128K 下会超出显存预留'
      : '越小越多专家卸载到内存；16GB 卡通用默认 1200，Inkling 2 Mini 实测 1600 更快';
  }
  toast(inkling
    ? '已应用 Inkling 2 Mini 实测优化预设：expert-cache=1600 + 128K'
    : '已应用 16GB 显卡低显存 + 128K 上下文预设');
}

async function refreshStatus(showToastOnCrash = false) {
  try {
    const s = await invoke('get_status');
    const el = $('runStatus');
    if (s.running) {
      el.textContent = `运行中 · PID ${s.pid}`;
      el.className = 'run-status on';
      setStatus('引擎运行中', 'ok');
    } else {
      el.textContent = s.error ? '已停止 / 崩溃' : '未运行';
      el.className = 'run-status';
      setStatus(s.error ? '引擎异常' : '环境就绪', s.error ? 'warn' : 'ok');
      if (s.error) {
        if (showToastOnCrash) toast('引擎启动失败: ' + s.error);
        // Surface the real error in the log view too.
        const logEl = $('logContent');
        if (logEl) logEl.textContent = '引擎异常: ' + s.error + '\n\n' + logEl.textContent;
      }
    }
  } catch (e) { toast('状态查询失败: ' + e); }
}

async function startEngine() {
  try {
    // Ensure runtime deps are present before trying to start.
    const rt = await invoke('check_runtime');
    if (!rt.allReady) {
      toast('运行环境未就绪，请先到「引擎安装」页一键补齐');
      return;
    }
    await saveConfig();
    toast('正在启动引擎，加载大模型通常需要 10-60 秒...');
    await invoke('start_engine');
    refreshStatus();
    // Poll: only open the Web UI once the port is really listening.
    // The engine loads weights asynchronously and can still crash afterwards.
    const port = parseInt($('cfgPort').value) || 8080;
    let opened = false;
    for (let i = 0; i < 60; i++) {
      await new Promise(r => setTimeout(r, 2000));
      const s = await invoke('get_status');
      if (!s.running) {
        toast('引擎启动失败: ' + (s.error || '进程已退出'));
        refreshLog();
        return;
      }
      // probe_port is a plain TCP connect from Rust: no CORS / CSP surprises
      // inside the WebView. Once the port listens, ask the OS to open it.
      if (!opened && await invoke('probe_port', { port })) {
        opened = true;
        await openWeb();
        toast('引擎已就绪，Web 界面已在浏览器中打开');
        break;
      }
    }
    if (!opened) toast('引擎运行中，但 Web 界面尚未就绪，请稍后点「打开 Web 界面」');
  } catch (e) { toast('启动失败: ' + e); }
}

async function stopEngine() {
  try { await invoke('stop_engine'); refreshStatus(); toast('引擎已停止'); }
  catch (e) { toast('停止失败: ' + e); }
}

// ---- API service: probe, copy endpoint info, run a real chat request ----
let apiState = null;

async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (_) { /* fall back to execCommand */ }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(ta);
    return ok;
  } catch (_) { return false; }
}

let apiKeyValue = ''; // revealed key, only held in memory for copy/curl

function updateCurl(info) {
  const model = ($('apiTestModel').value.trim() || info.modelId || 'MODEL_ID').replace(/"/g, '\\"');
  let extra = '';
  if (apiKeyValue) extra += ` \\\n  -H "Authorization: Bearer ${apiKeyValue}"`;
  const sessionId = $('apiSessionId') ? $('apiSessionId').value.trim() : '';
  if (sessionId) extra += ` \\\n  -H "${$('apiSessionHeader').value}: ${sessionId}"`;
  $('apiCurl').textContent =
    `curl ${info.chatUrl} \\\n` +
    `  -H "Content-Type: application/json"${extra} \\\n` +
    `  -d '{"model":"${model}","messages":[{"role":"user","content":"你好"}],"stream":false}'`;
}

async function refreshApi(silent = false) {
  try {
    const info = await invoke('check_api');
    apiState = info;
    $('apiBaseUrl').textContent = info.baseUrl;
    $('apiModelsUrl').textContent = info.modelsUrl;
    $('apiChatUrl').textContent = info.chatUrl;
    $('apiModelId').textContent = info.modelId || '—';
    if (!$('apiTestModel').value && info.modelId) $('apiTestModel').value = info.modelId;

    await refreshKeyStatus();
    updateCurl(info);

    const tag = $('apiTag');
    const st = $('apiStatus');
    if (info.online) {
      tag.textContent = '在线';
      tag.className = 'tag ok';
      st.className = 'api-status ok';
      st.textContent = `✓ API 可用 · ${info.latencyMs} ms · 模型：${info.modelId || '未知'}`;
    } else {
      tag.textContent = '离线';
      tag.className = 'tag warn';
      st.className = 'api-status warn';
      st.textContent = `✗ ${info.error || '无法连接'} · 请确认引擎已启动`;
    }
    if (!silent) toast(info.online ? 'API 检测通过' : 'API 未就绪');
  } catch (e) {
    $('apiTag').textContent = '错误';
    $('apiTag').className = 'tag warn';
    $('apiStatus').className = 'api-status warn';
    $('apiStatus').textContent = '检测失败: ' + e;
  }
}

async function testApi() {
  const btn = $('btnApiTest');
  const out = $('apiTestResult');
  btn.disabled = true;
  out.textContent = '正在请求（模型可能需要十几秒到几分钟）...';
  const info = apiState || { port: parseInt($('cfgPort').value) || 8080 };
  const model = $('apiTestModel').value.trim() || info.modelId;
  if (!model) {
    out.textContent = '请先填写模型 ID';
    btn.disabled = false;
    return;
  }
  try {
    const sessionId = $('apiSessionId').value.trim();
    const headers = sessionId
      ? [[$('apiSessionHeader').value, sessionId]]
      : [];
    const res = await invoke('test_api_chat', {
      req: {
        port: info.port,
        model,
        message: $('apiTestMessage').value.trim() || '你好，用一句话介绍自己',
        maxTokens: 128,
        headers,
      },
    });
    const text = (res && res.choices && res.choices[0] && res.choices[0].message)
      ? res.choices[0].message.content
      : JSON.stringify(res, null, 2);
    const usage = res && res.usage ? '\n\n[usage] ' + JSON.stringify(res.usage) : '';
    out.textContent = text + usage;
    toast('API 测试成功');
  } catch (e) {
    out.textContent = '✗ 测试失败: ' + e;
    toast('API 测试失败');
  } finally {
    btn.disabled = false;
  }
}

async function openWeb() {
  const port = (apiState && apiState.port) || parseInt($('cfgPort').value) || 8080;
  try {
    // Open through the local proxy so the official Web UI receives the saved
    // API key in its sessionStorage automatically (no manual paste). The proxy
    // only injects into HTML on 127.0.0.1 and forwards everything to Basalt.
    const info = await invoke('start_web_proxy');
    await invoke('open_external_url', { url: info.url });
    toast('已打开 Web UI（API Key 已自动填入）');
  } catch (e) {
    // Fallback: direct URL if the proxy cannot start for any reason.
    try {
      await invoke('open_external_url', { url: `http://127.0.0.1:${port}/` });
      toast('已打开 Web UI（如提示输入密钥，请在 API 服务页复制）');
    } catch (e2) {
      toast('打开浏览器失败: ' + e2);
    }
  }
}

// ---- One-click performance tuning (basalt-probe) ----
async function runProbe() {
  const btn = $('btnRunProbe');
  const logEl = $('probeLog');
  logEl.classList.remove('hidden');
  logEl.textContent = '';
  $('probeTag').textContent = '运行中';
  $('probeTag').className = 'tag warn';
  btn.disabled = true;

  // Probe needs the GPU exclusively: stop the running engine first.
  let wasRunning = false;
  try {
    const s = await invoke('get_status');
    wasRunning = !!s.running;
    if (wasRunning) {
      logEl.textContent += '> 正在停止当前引擎以释放显卡...\n';
      await invoke('stop_engine');
      await new Promise(r => setTimeout(r, 1500));
    }
  } catch (_) {}

  const channel = new Channel();
  channel.onmessage = (payload) => {
    // Tauri serializes enum variants as { variantName: data }.
    const log = payload.log || payload.Log;
    const done = payload.done || payload.Done;
    const err = payload.error || payload.Error;
    if (log) {
      logEl.textContent += (log.line || '') + '\n';
      logEl.scrollTop = logEl.scrollHeight;
    } else if (done) {
      if (done.unsupported) {
        $('probeTag').textContent = '模型不支持';
        $('probeTag').className = 'tag warn';
        logEl.textContent += '\n⚠ 当前模型不支持官方自动调优（has no probe）。\n' +
          '该工具仅支持带自适应专家层的模型（如 Qwen3.8-Flash-Next / DeepSeek）。\n' +
          'Inkling 2 Mini 的速度主要受 expert-cache 影响，可在「高级设置」里微调；\n' +
          '本机 16GB 卡 + 128K 上下文实测：1200≈69-88 tok/s，1600≈102-144 tok/s，1800 会超出显存预留。\n';
      } else {
        $('probeTag').textContent = '已完成';
        $('probeTag').className = 'tag ok';
        logEl.textContent += '\n✓ 调优完成。上方如出现建议参数（--pool-workers 等），可在「高级设置」中手动填入。\n';
      }
    } else if (err) {
      $('probeTag').textContent = '失败';
      $('probeTag').className = 'tag warn';
      logEl.textContent += '\n✗ ' + (err.message || err) + '\n' +
        '提示：probe 会独占显卡和大量内存，请先停止所有 Basalt 服务/引擎进程再重试。\n';
    }
  };

  try {
    await invoke('run_probe', { onEvent: channel });
  } catch (e) {
    $('probeTag').textContent = '失败';
    $('probeTag').className = 'tag warn';
    logEl.textContent += '\n✗ 调优失败: ' + e + '\n';
  } finally {
    btn.disabled = false;
    // If we stopped the engine, offer to restart it.
    if (wasRunning) {
      logEl.textContent += '\n> 调优结束。请点「启动引擎」重新启动服务。\n';
      logEl.scrollTop = logEl.scrollHeight;
    }
  }
}

// ---- API key management (Strato-style) ----
async function refreshKeyStatus() {
  try {
    const info = await invoke('get_api_key');
    const el = $('apiKeyStatus');
    if (info.configured) {
      el.textContent = `必需 · Ends in ${info.suffix}` + (info.needsRestart ? '（需重启生效）' : '');
      el.className = 'key-status set';
      try { apiKeyValue = await invoke('reveal_api_key'); } catch (_) { apiKeyValue = ''; }
      $('btnRemoveKey').style.display = '';
    } else {
      el.textContent = '未设置（本地无需鉴权）';
      el.className = 'key-status';
      apiKeyValue = '';
      $('btnRemoveKey').style.display = 'none';
    }
  } catch (_) { /* ignore */ }
}

function openKeyModal() {
  $('keyModal').classList.add('show');
  // Start from the current key, or generate a fresh one if none exists.
  invoke('get_api_key').then(async info => {
    let key = '';
    if (info.configured) {
      try { key = await invoke('reveal_api_key'); } catch (_) {}
    } else {
      try { key = await invoke('generate_api_key'); } catch (_) {}
    }
    $('keyInput').value = key;
    $('keyInput').classList.add('masked');
    $('btnKeyToggle').textContent = '显示';
  }).catch(e => toast('读取密钥失败: ' + e));
}

function closeKeyModal() { $('keyModal').classList.remove('show'); }

async function regenerateKey() {
  try {
    $('keyInput').value = await invoke('generate_api_key');
    $('keyInput').classList.add('masked');
    $('btnKeyToggle').textContent = '显示';
    toast('已生成新密钥，点「使用此密钥」生效');
  } catch (e) { toast('生成失败: ' + e); }
}

function useCustomKey() {
  $('keyInput').value = '';
  $('keyInput').classList.remove('masked');
  $('btnKeyToggle').textContent = '隐藏';
  $('keyInput').focus();
  toast('请输入你自己的密钥');
}

async function applyKey() {
  const key = $('keyInput').value.trim();
  if (!key) return toast('密钥不能为空');
  try {
    await invoke('set_api_key', { key });
    closeKeyModal();
    await refreshKeyStatus();
    if (apiState) updateCurl(apiState);
    toast('密钥已保存。若引擎正在运行，请重启引擎后生效');
  } catch (e) { toast('保存失败: ' + e); }
}

async function removeKey() {
  if (!confirm('确定移除 API 密钥？移除后 /v1/* 将不再要求鉴权。')) return;
  try {
    await invoke('remove_api_key');
    await refreshKeyStatus();
    if (apiState) updateCurl(apiState);
    toast('已移除密钥，请重启引擎后生效');
  } catch (e) { toast('移除失败: ' + e); }
}

// ---- Request list: reads Basalt's native stats snapshot ----
let reqFilter = 'all';
let reqSnapshot = { running: 0, queued: 0, done: 0, rows: [] };

function fmtReqTime(epoch) {
  if (!epoch) return '—';
  const d = new Date(epoch * 1000);
  return d.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', hour12: false });
}
function fmtDuration(sec) {
  if (!sec || sec <= 0) return '—';
  if (sec < 60) return sec.toFixed(1) + 's';
  const m = Math.floor(sec / 60);
  return `${m}m ${(sec % 60).toFixed(0)}s`;
}
function finishLabel(row) {
  if (row.active) return 'active';
  const f = (row.finish || '').toLowerCase();
  if (f === 'stop' || f === 'length') return 'done';
  if (f === 'error' || f === 'cancelled') return 'error';
  return 'done';
}
function renderRequests() {
  const q = $('reqSearch').value.trim().toLowerCase();
  const rows = reqSnapshot.rows.filter(r => {
    const st = finishLabel(r);
    if (reqFilter === 'active' && !r.active) return false;
    if (reqFilter === 'done' && (r.active || st !== 'done')) return false;
    if (reqFilter === 'error' && st !== 'error') return false;
    if (q && !(`${r.id} ${r.endpoint} ${r.finish}`.toLowerCase().includes(q))) return false;
    return true;
  });
  $('reqSummary').textContent =
    `${reqSnapshot.running} 进行中 · ${reqSnapshot.queued} 排队中 · ${reqSnapshot.done} 已完成` +
    (apiState && apiState.modelId ? ` · 模型 ${apiState.modelId}` : '');
  if (!rows.length) {
    $('reqBody').innerHTML = '<tr><td colspan="5" class="req-empty">暂无符合条件的请求</td></tr>';
    return;
  }
  $('reqBody').innerHTML = rows.map(r => {
    const st = finishLabel(r);
    const stText = r.active ? '进行中' : (st === 'done' ? '完成' : '错误');
    const rate = r.decodeTokS ? `<div class="req-rate">${r.decodeTokS.toFixed(1)} tok/s</div>` : '';
    const client = (r.endpoint || '').includes('chat') ? 'API 客户端' : 'Basalt';
    return `<tr>
      <td>${fmtReqTime(r.atEpoch)}</td>
      <td><div class="req-client">${client}</div><div class="req-endpoint">${r.endpoint || '—'}</div></td>
      <td><span class="req-status ${st}">${stText}</span></td>
      <td><div class="req-tokens">${r.promptTokens} / ${r.outputTokens}</div>${rate}</td>
      <td>${fmtDuration(r.durationS)}</td>
    </tr>`;
  }).join('');
}

async function refreshRequests(silent = true) {
  try {
    reqSnapshot = await invoke('fetch_requests');
    renderRequests();
  } catch (e) {
    if (!silent) toast('读取请求失败: ' + e);
    $('reqSummary').textContent = '无法读取请求统计（引擎可能未运行）';
  }
}

async function refreshLog() {
  try {
    const text = await invoke('read_log', { lines: 300 });
    $('logContent').textContent = text || '暂无日志';
  } catch (e) { $('logContent').textContent = '读取失败: ' + e; }
}

async function refreshPaths() {
  try {
    const info = await invoke('get_paths');
    $('storageEnginePath').value = info.enginesDir || '';
    $('storageModelPath').value = info.modelsDir || '';
    if ($('storageHfToken')) $('storageHfToken').value = info.hfToken || '';
    if ($('storageMaxConn')) $('storageMaxConn').value = info.maxConnections || 8;
    $('enginePathInfo').innerHTML = `当前生效目录：<span class="effective">${info.effectiveEnginesDir}</span>` +
      (info.enginesCustom ? '<span class="badge">自定义</span>' : '<span class="badge">默认</span>');
    $('modelPathInfo').innerHTML = `当前生效目录：<span class="effective">${info.effectiveModelsDir}</span>` +
      (info.modelsCustom ? '<span class="badge">自定义</span>' : '<span class="badge">默认</span>');
  } catch (e) { toast('读取路径设置失败: ' + e); }
}

async function pickFolderFor(inputId) {
  try {
    const result = await invoke('pick_folder', { title: '选择文件夹' });
    if (result) {
      $(inputId).value = result;
      await invoke('ensure_dir', { path: result });
    }
  } catch (e) { toast('选择文件夹失败: ' + e); }
}

async function savePaths() {
  try {
    const enginesDir = $('storageEnginePath').value.trim();
    const modelsDir = $('storageModelPath').value.trim();
    if (enginesDir) await invoke('ensure_dir', { path: enginesDir });
    if (modelsDir) await invoke('ensure_dir', { path: modelsDir });
    const hfToken = $('storageHfToken') ? $('storageHfToken').value.trim() : '';
    const maxConn = $('storageMaxConn') ? parseInt($('storageMaxConn').value, 10) : 8;
    await invoke('set_paths', { enginesDir, modelsDir, hfToken, maxConnections: isNaN(maxConn) ? 8 : maxConn });
    toast('存储设置已保存');
    refreshPaths();
    refreshEngines();
    refreshModels();
    refreshGguf();
  } catch (e) { toast('保存失败: ' + e); }
}

async function resetPaths() {
  try {
    // Keep download settings (token / connections) — reset only the paths.
    await invoke('set_paths', {
      enginesDir: '',
      modelsDir: '',
      hfToken: $('storageHfToken') ? $('storageHfToken').value.trim() : '',
      maxConnections: $('storageMaxConn') ? (parseInt($('storageMaxConn').value, 10) || 8) : 8,
    });
    toast('已恢复默认目录');
    refreshPaths();
    refreshEngines();
    refreshModels();
    refreshGguf();
  } catch (e) { toast('重置失败: ' + e); }
}

$('btnRecheck').addEventListener('click', checkEnv);
$('btnRescan').addEventListener('click', () => { refreshModels(); toast('已重新扫描模型目录'); });
$('btnRescanGguf').addEventListener('click', () => { refreshGguf(); toast('已重新扫描 GGUF 文件'); });
$('btnPickEngine').addEventListener('click', () => pickFolderFor('storageEnginePath'));
$('btnPickModel').addEventListener('click', () => pickFolderFor('storageModelPath'));
$('btnSavePaths').addEventListener('click', savePaths);
$('btnResetPaths').addEventListener('click', resetPaths);
$('btnDownloadEngine').addEventListener('click', downloadEngine);
$('btnRefreshEngines').addEventListener('click', refreshEngines);
$('btnRefreshRuntime').addEventListener('click', refreshRuntime);
$('btnPrepareRuntime').addEventListener('click', prepareRuntime);
$('btnSaveConfig').addEventListener('click', saveConfig);
$('cfgContextMode').addEventListener('change', syncContextMode);
$('btnRunProbe').addEventListener('click', runProbe);
$('btnLowVram').addEventListener('click', applyLowVramPreset);
$('btnStart').addEventListener('click', startEngine);
$('btnStop').addEventListener('click', stopEngine);
$('btnRefreshLog').addEventListener('click', refreshLog);
$('btnOpenWeb').addEventListener('click', openWeb);
$('btnApiCheck').addEventListener('click', () => refreshApi());
$('btnApiTest').addEventListener('click', testApi);
$('apiSessionId').addEventListener('input', () => { if (apiState) updateCurl(apiState); });
$('apiSessionHeader').addEventListener('change', () => { if (apiState) updateCurl(apiState); });
$('btnChangeKey').addEventListener('click', openKeyModal);
$('btnRemoveKey').addEventListener('click', removeKey);
$('btnKeyClose').addEventListener('click', closeKeyModal);
$('btnKeyCancel').addEventListener('click', closeKeyModal);
$('btnKeyRegen').addEventListener('click', regenerateKey);
$('btnKeyCustom').addEventListener('click', useCustomKey);
$('btnKeyApply').addEventListener('click', applyKey);
$('btnKeyToggle').addEventListener('click', () => {
  const input = $('keyInput');
  const masked = input.classList.toggle('masked');
  $('btnKeyToggle').textContent = masked ? '显示' : '隐藏';
});
$('btnKeyCopy').addEventListener('click', async () => {
  const ok = await copyText($('keyInput').value.trim());
  toast(ok ? '密钥已复制' : '复制失败，请手动选择');
});
$('btnRefreshRequests').addEventListener('click', () => refreshRequests(false));
$('reqSearch').addEventListener('input', renderRequests);
document.querySelectorAll('.req-filter').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('.req-filter').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    reqFilter = b.dataset.filter;
    renderRequests();
  });
});
document.querySelectorAll('.copy-btn').forEach(b => {
  b.addEventListener('click', async () => {
    const el = $(b.dataset.copy);
    if (!el) return;
    const ok = await copyText(el.textContent.trim());
    toast(ok ? '已复制' : '复制失败，请手动选择');
  });
});

checkEnv();
refreshEngines();
refreshRuntime();
refreshModels();
refreshStatus();
refreshPaths();
refreshGguf();
refreshApi(true);
refreshRequests();

// Poll engine status so a background crash is reflected in the UI promptly.
setInterval(() => {
  invoke('get_status').then(s => {
    if (!s.running && $('runStatus') && $('runStatus').classList.contains('on')) {
      refreshStatus();
    }
  }).catch(() => {});
}, 5000);

// Refresh the request list while the API page is open.
setInterval(() => {
  const page = $('page-api');
  if (page && page.classList.contains('active')) refreshRequests();
}, 10000);

// ---- Version + update check ----
async function refreshLocalVersion() {
  try {
    const v = await invoke('get_app_version');
    const el = $('appVersionLabel');
    if (el && v) el.textContent = '版本 v' + v;
  } catch (e) { /* ignore; footer stays with placeholder */ }
}

async function checkForUpdate() {
  const btn = $('btnCheckUpdate');
  const status = $('updateStatus');
  if (btn) { btn.disabled = true; btn.textContent = '检查中…'; }
  if (status) {
    status.className = 'update-status';
    status.textContent = '正在检查 GitHub Releases…';
  }
  try {
    const info = await invoke('check_update');
    refreshLocalVersion();
    if (info.hasUpdate && info.releaseUrl) {
      if (status) {
        status.className = 'update-status has-update';
        status.innerHTML = '';
        const link = document.createElement('a');
        link.href = info.releaseUrl;
        link.textContent = '发现新版本 v' + info.latestVersion + '，点击查看';
        link.addEventListener('click', (ev) => { ev.preventDefault(); invoke('open_external_url', { url: info.releaseUrl }); });
        status.appendChild(link);
      }
      toast('发现新版本 v' + info.latestVersion);
    } else if (info.latestVersion) {
      if (status) {
        status.className = 'update-status ok';
        status.textContent = info.status;
      }
    } else {
      if (status) {
        status.className = 'update-status error';
        status.textContent = info.status || '检查失败';
      }
    }
  } catch (e) {
    if (status) {
      status.className = 'update-status error';
      status.textContent = '检查失败: ' + e;
    }
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = '检查更新'; }
  }
}

if ($('btnCheckUpdate')) $('btnCheckUpdate').addEventListener('click', checkForUpdate);
refreshLocalVersion();

// ============================================================================
// Embedding Sidecar UI
// ============================================================================
let embPollTimer = null;

async function refreshEmbStatus() {
  try {
    const s = await invoke('get_embedding_status');
    const tag = $('embStatusTag');
    const info = $('embStatusInfo');
    const healthEl = $('embHealth');

    // Rust serializes EmbeddingStatus with camelCase: openaiBaseUrl / modelId.
    // Accept snake_case too so an older backend build still renders correctly.
    const baseUrl = s.openaiBaseUrl ?? s.openai_base_url ?? '';
    const modelId = s.modelId ?? s.model_id ?? '';
    const modeLabel = s.mode === 'onnx' ? 'ONNX 真实向量'
      : s.mode === 'fallback' ? '哈希降级（非语义）' : '';
    if (s.running) {
      tag.textContent = '运行中';
      tag.className = 'tag ok';
      info.textContent = `PID ${s.pid ?? '—'} · 端口 ${s.port ?? '—'} · ${modelId || '未指定模型'}`;
      if (s.health === 'healthy') {
        healthEl.textContent = '✓ 健康' + (modeLabel ? ` · ${modeLabel}` : '');
        healthEl.style.color = 'var(--green)';
      } else if (s.health) {
        healthEl.textContent = s.health + (modeLabel ? ` · ${modeLabel}` : '');
        healthEl.style.color = 'var(--amber)';
      } else {
        healthEl.textContent = '等待首次响应…';
        healthEl.style.color = '';
      }
    } else {
      tag.textContent = '已停止';
      tag.className = 'tag';
      info.textContent = '侧车未运行';
      healthEl.textContent = '—';
      healthEl.style.color = '';
    }
    // Always show the configured endpoint/model, even when stopped, so the
    // user can see what would be used instead of three mysterious dashes.
    $('embBaseUrl').textContent = baseUrl || '—';
    $('embModelId').textContent = modelId || '—';
  } catch (e) {
    $('embStatusInfo').textContent = '查询失败: ' + e;
  }
}

$('btnEmbStart').addEventListener('click', async () => {
  const model = $('embModelInput').value.trim() || 'embeddinggemma-300m-q4';
  const btn = $('btnEmbStart');
  btn.disabled = true;
  btn.textContent = '启动中…';
  try {
    await invoke('start_embedding_sidecar', { modelId: model, download: true });
    toast('Embedding 服务已启动（首次下载时健康状态稍后刷新）');
    refreshEmbStatus();
  } catch (e) {
    toast('启动失败: ' + e);
  } finally {
    btn.disabled = false;
    btn.textContent = '启动';
  }
});

// One-click model install/switch from the recommended list. Missing models
// are downloaded from the official HF ONNX repo by the sidecar itself.
document.querySelectorAll('[data-emb-model]').forEach(btn => {
  btn.addEventListener('click', async () => {
    const model = btn.dataset.embModel;
    $('embModelInput').value = model;
    toast('正在切换到 ' + model + '…');
    try {
      await invoke('stop_embedding_sidecar');
    } catch (_) { /* not running is fine */ }
    try {
      await invoke('start_embedding_sidecar', { modelId: model, download: true });
      toast('已切换并启动: ' + model);
    } catch (e) {
      toast('切换失败: ' + e);
    }
    refreshEmbStatus();
  });
});

$('btnEmbStop').addEventListener('click', async () => {
  try {
    await invoke('stop_embedding_sidecar');
    toast('Embedding 服务已停止');
    refreshEmbStatus();
  } catch (e) {
    toast('停止失败: ' + e);
  }
});

$('btnEmbRefresh').addEventListener('click', refreshEmbStatus);

$('btnEmbSwitch').addEventListener('click', async () => {
  const model = $('embModelInput').value.trim();
  if (!model) return toast('请输入模型 ID 或路径');
  try {
    await invoke('reload_embedding_model', { modelId: model });
    toast('已切换到: ' + model);
    refreshEmbStatus();
  } catch (e) {
    toast('切换失败: ' + e);
  }
});

async function testEmb() {
  const text = $('embTestText').value.trim();
  if (!text) return toast('请输入测试文本');
  const resultEl = $('embTestResult');
  const vecEl = $('embTestVector');
  resultEl.textContent = '正在请求…';
  resultEl.className = 'api-result';
  vecEl.classList.add('hidden');
  try {
    // Go through Tauri: WebView fetch to loopback is restricted by the app
    // capabilities and can fail with "TypeError: Failed to fetch" even when
    // the sidecar is healthy. Rust uses reqwest + no_proxy (see api.rs).
    const data = await invoke('test_embedding', {
      input: text,
      model: $('embModelInput').value.trim() || undefined,
    });
    resultEl.textContent = JSON.stringify({
      object: data.object,
      model: data.model,
      count: data.count,
      usage: data.usage,
    }, null, 2);
    vecEl.textContent = '向量维度: ' + data.dimension
      + '\n前 20 个值: ' + JSON.stringify(data.first20);
    vecEl.classList.remove('hidden');
  } catch (e) {
    resultEl.textContent = '请求失败（请确认侧车已启动）: ' + e;
  }
}

$('btnEmbTest').addEventListener('click', testEmb);

// Watch nav clicks to start/stop polling
document.querySelectorAll('.nav[data-page="embedding"]').forEach(btn => {
  btn.addEventListener('click', () => {
    if (embPollTimer) clearInterval(embPollTimer);
    embPollTimer = setInterval(refreshEmbStatus, 3000);
    refreshEmbStatus();
  });
});

refreshEmbStatus();
