const $ = (id) => document.getElementById(id);
const audio = $("audio");
const referenceAudio = $("reference-audio");
let previewName = null;
const terminal = new Set(["succeeded", "failed", "cancelled"]);
const tracked = new Map();
const dismissedJobs = new Set();
let dockPrimaryId = null;
const captions = {episode: "Gerar episódio", voice: "Cadastrar voz", transcribe: "Transcrever amostra", script: "Preparar roteiro", ollama_models: "Buscar modelos do Ollama", models: "Baixar modelos", import: "Importar biblioteca"};
let engines = [];
let setup = {};
let episodes = [];
let selected = null;
let playbackRate = 1;
let metricTimer;
let jobTimer;
let draftTimer;
let draftEdited = false;
let pendingState = {};
let savingState = false;
const positions = new Map();
let loadedEpisode = null;
let lastPositionSave = 0;

function readTheme() {
  try {
    const stored = localStorage.getItem("ninecast-theme");
    if (stored === "light" || stored === "dark") return stored;
  } catch { /* O WebView pode bloquear armazenamento local. */ }
  try {
    if (document.cookie.split("; ").includes("ninecast-theme=light")) return "light";
  } catch { /* Alguns contextos do WebView também bloqueiam cookies. */ }
  return "dark";
}

function applyTheme(theme) {
  const light = theme === "light";
  document.documentElement.dataset.theme = theme;
  $("theme-toggle").setAttribute("aria-pressed", String(light));
  $("theme-name").textContent = light ? "Pérola & Espuma" : "Mar Profundo";
}

applyTheme(readTheme());
$("theme-toggle").addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(theme);
  try { localStorage.setItem("ninecast-theme", theme); } catch { /* A escolha vale nesta janela. */ }
  // A porta local do desktop pode mudar entre aberturas. A preferência no cookie acompanha o host.
  try { document.cookie = `ninecast-theme=${theme}; Path=/; Max-Age=31536000; SameSite=Strict`; } catch { /* Preferência local. */ }
});

function notify(message, error = false) {
  $("notice").textContent = message;
  $("notice-banner").dataset.error = String(error);
  $("notice-banner").hidden = !message;
}

async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, options);
  if (response.status === 204) return null;
  const value = await response.json();
  if (!response.ok) {
    const detail = Array.isArray(value.detail) ? "Revise os campos informados." : value.detail;
    throw new Error(detail || `A operação falhou (HTTP ${response.status}).`);
  }
  return value;
}

function json(method, value) {
  return {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(value)};
}

async function act(operation) {
  try { await operation(); } catch (error) { notify(error.message, true); }
}

function show(section) {
  if (section !== "voices") stopPreview();
  for (const [id, button] of [["studio", "show-editor"], ["voices", "show-voices"], ["library", "show-library"]]) {
    $(id).hidden = id !== section;
    if (id === section) $(button).setAttribute("aria-current", "page");
    else $(button).removeAttribute("aria-current");
  }
  document.querySelector(`#${section} h1`).focus({preventScroll: true});
  window.scrollTo(0, 0);
}

function updateGenerate() {
  const engine = engines.find((option) => option.id === $("engine").value);
  const max = setup.max_text_chars || 50000;
  let reason = "";
  if (!engine?.available) reason = "Motor de voz indisponível.";
  else if (setup.desktop && !setup.installed) reason = "Baixe os modelos de voz para gerar o episódio.";
  else if (!$("voice").value) reason = "Selecione uma voz cadastrada.";
  else if (!$("script").value.trim()) reason = "Escreva ou importe o texto do episódio.";
  else if ($("script").value.length > max) reason = `Reduza o roteiro para até ${max.toLocaleString("pt-BR")} caracteres.`;
  else if (engine.requires_cpml && !$("license").checked) reason = "Confirme a licença do XTTS-v2.";
  $("generate").disabled = Boolean(reason);
  if ($("generate-hint").textContent !== reason) $("generate-hint").textContent = reason;
}

async function loadVoices(preferred = $("voice").value) {
  const engine = $("engine").value;
  if (!engine) return;
  const voices = await api(`/tts/engines/${engine}/voices`);
  if ($("engine").value !== engine) return;
  $("voice").replaceChildren(...voices.map((name) => new Option(name, name)));
  if (!voices.length) $("voice").add(new Option("Nenhuma voz cadastrada", ""));
  if (voices.includes(preferred)) $("voice").value = preferred;
  renderVoices(voices);
  updateGenerate();
}

function stopPreview() {
  if (previewName === null) return;
  previewName = null;
  referenceAudio.pause();
  referenceAudio.removeAttribute("src");
  referenceAudio.load();
  $("voice-preview").hidden = true;
}

async function playReference(name) {
  if (previewName !== name) {
    stopPreview();
    previewName = name;
    referenceAudio.src = `/api/tts/engines/qwen3_06b/voices/${encodeURIComponent(name)}/reference`;
    $("preview-name").textContent = `Referência de ${name}`;
    $("voice-preview").hidden = false;
  }
  try {
    await referenceAudio.play();
  } catch (error) {
    if (previewName === name && error.name !== "AbortError") {
      stopPreview();
      notify("Não foi possível reproduzir a referência desta voz.", true);
    }
  }
}

function renderVoices(voices) {
  if (!voices.includes(previewName)) stopPreview();
  const engine = $("engine").value;
  $("studio-voice-empty").hidden = voices.length > 0;
  $("empty-voices").hidden = voices.length > 0;
  $("voice-list").replaceChildren(...voices.map((name) => {
    const row = document.createElement("li");
    row.className = "voice-record";
    const label = document.createElement("strong");
    label.textContent = name;
    const use = document.createElement("button");
    use.type = "button";
    use.className = "secondary";
    use.textContent = "Usar no episódio";
    use.setAttribute("aria-label", `Usar ${name} no episódio`);
    use.addEventListener("click", () => {
      $("voice").value = name;
      updateGenerate();
      show("studio");
    });
    const actions = document.createElement("div");
    actions.className = "actions";
    actions.append(use);
    if (engine === "qwen3_06b") {
      const preview = document.createElement("button");
      preview.type = "button";
      preview.className = "secondary";
      preview.textContent = "Ouvir referência";
      preview.setAttribute("aria-label", `Ouvir referência de ${name}`);
      preview.setAttribute("aria-controls", "voice-preview");
      preview.addEventListener("click", () => playReference(name));
      actions.append(preview);
    }
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "danger";
    remove.textContent = "Excluir";
    remove.setAttribute("aria-label", `Excluir voz ${name}`);
    remove.addEventListener("click", () => {
      const dialog = $("delete-voice-dialog");
      dialog.dataset.engine = engine;
      $("delete-voice-name").textContent = name;
      dialog.returnValue = "";
      dialog.showModal();
    });
    actions.append(remove);
    row.append(label, actions);
    return row;
  }));
}

function renderSamples() {
  const files = Array.from($("samples").files);
  const reference = engines.find((engine) => engine.id === $("engine").value)?.requires_transcript;
  const limit = reference ? 3 : 5;
  $("samples").setCustomValidity(files.length > limit ? `Selecione até ${limit} amostras de áudio.` : "");
  $("sample-list").hidden = files.length === 0;
  $("sample-list").replaceChildren(...files.map((file, index) => {
    const item = document.createElement("li");
    item.textContent = file.name;
    if (reference && index === 0) {
      const label = document.createElement("strong");
      label.textContent = "Referência principal";
      item.append(label);
    }
    return item;
  }));
}

async function changeEngine() {
  const engine = engines.find((option) => option.id === $("engine").value);
  if (!engine) return;
  const single = engines.length <= 1;
  const preferred = $("voice").value;
  $("voice").replaceChildren();
  renderVoices([]);
  $("voice-engine").value = engine.id;
  $("engine-info").classList.toggle("engine-badge", single);
  $("engine-info").textContent = single ? `${engine.label} · Offline` : `${engine.perfil} · ${engine.ram_estimada}`;
  $("license-field").hidden = !engine.requires_cpml;
  $("voice-license-field").hidden = !engine.requires_cpml;
  $("transcript-field").hidden = !engine.requires_transcript;
  const limit = engine.requires_transcript ? 3 : 5;
  $("samples-label").textContent = `Amostras de áudio (WAV, MP3, M4A, OGG, OPUS) · até ${limit}`;
  $("empty-voices-help").textContent = `Comece com 1 a ${limit} amostras de voz limpas.`;
  renderSamples();
  changeText();
  await loadVoices(preferred);
}

function changeText() {
  clearTimeout(metricTimer);
  const text = $("script").value;
  const words = text.trim() ? text.trim().split(/\s+/u).length : 0;
  const max = setup.max_text_chars || 50000;
  $("words").textContent = `${words} ${words === 1 ? "palavra" : "palavras"}`;
  $("minutes").textContent = `${(words / 150).toLocaleString("pt-BR", {maximumFractionDigits: 1})} min estimados`;
  $("chunks").textContent = words ? "Calculando blocos" : "0 blocos";
  updateGenerate();
  if (text.length > max) {
    $("chunks").textContent = `Limite de ${max.toLocaleString("pt-BR")} caracteres excedido`;
    return;
  }
  const engine = $("engine").value;
  if (words && engine) metricTimer = setTimeout(async () => {
    try {
      const result = await api(`/scripts/metrics?engine=${encodeURIComponent(engine)}`, json("POST", {text}));
      if (text === $("script").value && engine === $("engine").value) $("chunks").textContent = `${result.chunks} ${result.chunks === 1 ? "bloco" : "blocos"}`;
    } catch {
      if (text === $("script").value) $("chunks").textContent = "Estimativa indisponível";
    }
  }, 250);
}

async function saveState() {
  if (savingState || !Object.keys(pendingState).length) return;
  const patch = pendingState;
  pendingState = {};
  savingState = true;
  try {
    const options = json("PUT", patch);
    options.keepalive = new Blob([options.body]).size < 60000;
    await api("/state", options);
  } catch (error) {
    // Uma edição mais recente tem prioridade ao repetir uma gravação.
    pendingState = {...patch, ...pendingState, positions: {...patch.positions, ...pendingState.positions}};
    notify(`Não foi possível salvar a continuidade. ${error.message}`, true);
    return;
  } finally {
    savingState = false;
  }
  await saveState();
}

function queueDraft() {
  draftEdited = true;
  clearTimeout(draftTimer);
  draftTimer = setTimeout(flushDraft, 800);
}

function flushDraft() {
  if (draftTimer === undefined) return;
  clearTimeout(draftTimer);
  draftTimer = undefined;
  const text = $("script").value;
  const limit = setup.max_text_chars || 50000;
  if (Array.from(text).length > limit) {
    notify(`O rascunho ultrapassa ${limit.toLocaleString("pt-BR")} caracteres. Reduza o texto para salvar as alterações.`, true);
    return;
  }
  pendingState.draft = {title: $("title").value, text};
  saveState();
}

function editScript() {
  changeText();
  queueDraft();
}

async function restoreState() {
  const state = await api("/state");
  for (const [name, seconds] of Object.entries(state.positions)) positions.set(name, seconds);
  if (!draftEdited && !$("title").value && !$("script").value) {
    $("title").value = state.draft.title;
    $("script").value = state.draft.text;
    changeText();
  }
}

function recordPosition() {
  if (!loadedEpisode || loadedEpisode !== selected || audio.seeking || !Number.isFinite(audio.duration)) return;
  const seconds = audio.ended || audio.currentTime >= audio.duration ? 0 : audio.currentTime;
  if ((positions.get(selected) || 0) === seconds) return;
  if (seconds) positions.set(selected, seconds);
  else positions.delete(selected);
  (pendingState.positions ??= {})[selected] = seconds || null;
  lastPositionSave = performance.now();
  saveState();
}

function flushContinuity() {
  flushDraft();
  recordPosition();
  saveState();
}

async function setupStatus() {
  setup = await api("/setup");
  $("setup").hidden = !setup.engine_available || setup.installed;
  $("setup-text").textContent = `O download inicial usa cerca de ${setup.download_size_gb} GB. Depois disso, a geração pode funcionar offline.`;
  updateGenerate();
}

function jobItem(job) {
  const item = document.createElement("li");
  item.dataset.jobId = job.id;
  const name = document.createElement("strong");
  name.textContent = captions[job.kind] || "Tarefa";
  const message = document.createElement("p");
  message.setAttribute("aria-live", "polite");
  item.append(name, message);
  if (!terminal.has(job.status)) {
    const progress = document.createElement("progress");
    progress.setAttribute("aria-label", captions[job.kind] || "Progresso");
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "secondary";
    cancel.dataset.job = job.id;
    cancel.textContent = "Cancelar";
    cancel.addEventListener("click", () => act(async () => {
      const updated = await api(`/jobs/${job.id}/cancel`, {method: "POST"});
      tracked.set(job.id, updated);
      renderJobs();
    }));
    item.append(progress, cancel);
  }
  return item;
}

function updateProgressBar(progress, job) {
  if (job.total > 0) {
    if (progress.max !== job.total) progress.max = job.total;
    if (!progress.hasAttribute("value") || progress.value !== job.current) progress.value = job.current;
  } else progress.removeAttribute("value");
}

function updateJobItem(item, job) {
  const message = item.querySelector("p");
  const text = job.error || job.message;
  if (message.textContent !== text) message.textContent = text;
  const progress = item.querySelector("progress");
  if (terminal.has(job.status)) {
    progress?.remove();
    item.querySelector("button")?.remove();
  } else updateProgressBar(progress, job);
}

function setDrawerOpen(open) {
  $("jobs-drawer").hidden = !open;
  $("dock-toggle").setAttribute("aria-expanded", String(open));
}

function clearFinishedJobs() {
  for (const [id, job] of [...tracked.entries()]) {
    if (terminal.has(job.status)) {
      dismissedJobs.add(id);
      tracked.delete(id);
    }
  }
  if (!tracked.size) setDrawerOpen(false);
  renderJobs();
}

function renderJobs() {
  const priority = {running: 0, queued: 1};
  const all = [...tracked.values()].reverse().sort((a, b) => (priority[a.status] ?? 2) - (priority[b.status] ?? 2));
  const visible = all.filter((job, index) => index < 6 || !terminal.has(job.status));
  const list = $("job-list");
  const focused = list.contains(document.activeElement) ? document.activeElement : null;
  const items = new Map([...list.children].map((item) => [item.dataset.jobId, item]));
  visible.forEach((job, index) => {
    const item = items.get(job.id) || jobItem(job);
    items.delete(job.id);
    if (list.children[index] !== item) list.insertBefore(item, list.children[index] || null);
    updateJobItem(item, job);
  });
  for (const item of items.values()) item.remove();
  const hasVisible = visible.length > 0;
  $("jobs").hidden = !hasVisible;
  document.body.classList.toggle("has-dock", hasVisible);
  if (!hasVisible) {
    dockPrimaryId = null;
    setDrawerOpen(false);
  } else {
    const primary = visible[0];
    const active = !terminal.has(primary.status);
    const activeCount = visible.filter((job) => !terminal.has(job.status)).length;
    const finishedCount = visible.length - activeCount;
    dockPrimaryId = active ? primary.id : null;
    const baseTitle = captions[primary.kind] || "Tarefa";
    const titleText = activeCount > 1 ? `${baseTitle} · +${activeCount - 1} na fila` : baseTitle;
    const messageText = primary.error || primary.message;
    if ($("dock-title").textContent !== titleText) $("dock-title").textContent = titleText;
    if ($("dock-message").textContent !== messageText) $("dock-message").textContent = messageText;
    $("dock-bar").dataset.state = active ? "active" : "terminal";
    $("dock-dot").dataset.state = active ? "active" : primary.status === "failed" ? "error" : primary.status === "cancelled" ? "cancelled" : "done";
    const progress = $("dock-progress");
    progress.hidden = !active;
    if (active) {
      progress.setAttribute("aria-label", baseTitle);
      updateProgressBar(progress, primary);
    }
    $("dock-cancel").hidden = !active;
    $("dock-dismiss").hidden = active;
    $("clear-finished").hidden = finishedCount === 0;
    const showToggle = visible.length > 1;
    $("dock-toggle").hidden = !showToggle;
    if (showToggle) {
      const label = activeCount > 1 ? `Fila (${visible.length})` : `Histórico (${visible.length})`;
      if ($("dock-toggle").textContent !== label) $("dock-toggle").textContent = label;
    } else setDrawerOpen(false);
  }
  if (focused?.isConnected && document.activeElement !== focused) focused.focus({preventScroll: true});
  $("install-models").disabled = all.some((job) => job.kind === "models" && !terminal.has(job.status));
}

async function handleResult(job, previous) {
  if (job.error) { notify(job.error, true); return; }
  if (job.status !== "succeeded") return;
  const result = job.result;
  if (job.kind === "episode") {
    await refreshEpisodes();
    notify("Episódio pronto na biblioteca.");
    if ($("library").hidden) {
      const listen = document.createElement("button");
      listen.type = "button";
      listen.className = "secondary";
      listen.textContent = "Ouvir agora";
      listen.addEventListener("click", () => {
        show("library");
        selectEpisode(result.filename);
        notify("");
        if (selected) $("episode-title").focus();
      });
      $("notice").append(" ", listen);
    } else selectEpisode(result.filename);
  } else if (job.kind === "voice") {
    if (!previous.source) {
      await loadVoices();
    } else if (previous.source === $("engine").value) {
      $("voice-upload").reset();
      $("voice-license").checked = $("license").checked;
      renderSamples();
      await loadVoices(result.name);
    }
    notify("Voz cadastrada.");
  } else if (job.kind === "transcribe") {
    $("transcript").value = result.text;
    notify("Transcrição pronta para revisar.");
  } else if (job.kind === "script") {
    if ($("script").value === previous.source) {
      $("script").value = result.script;
      editScript();
      notify(result.truncated ? "Roteiro preparado. Parte do texto atingiu o limite do modelo." : "Roteiro preparado para revisar.");
    } else {
      const apply = document.createElement("button");
      apply.type = "button";
      apply.className = "secondary";
      apply.textContent = "Aplicar roteiro preparado";
      apply.addEventListener("click", () => { $("script").value = result.script; editScript(); notify("Roteiro aplicado."); });
      notify("Você editou o texto durante a preparação. Confira se deseja aplicar o resultado.");
      $("notice").append(" ", apply);
    }
  } else if (job.kind === "ollama_models") {
    $("ollama-list").replaceChildren(...result.models.map(({name}) => new Option(name, name)));
    if (result.models.length && !$("ollama-model").value) $("ollama-model").value = result.models[0].name;
    notify(result.models.length ? "Modelos locais atualizados." : "Nenhum modelo instalado no Ollama.");
  } else if (job.kind === "models") {
    await setupStatus();
    notify("Modelos de voz instalados.");
  } else if (job.kind === "import") {
    await Promise.all([refreshEpisodes(), loadVoices()]);
    notify(`${result.imported} itens importados. ${result.skipped} já estavam na biblioteca.`);
  }
}

function schedulePoll() {
  if (jobTimer || ![...tracked.values()].some((job) => !terminal.has(job.status))) return;
  jobTimer = setTimeout(async () => {
    try {
      for (const previous of [...tracked.values()]) {
        if (terminal.has(previous.status)) continue;
        const job = await api(`/jobs/${previous.id}`);
        if (terminal.has(tracked.get(previous.id)?.status)) continue;
        tracked.set(job.id, {...job, source: previous.source});
        if (terminal.has(job.status)) await handleResult(job, previous);
      }
      renderJobs();
    } catch (error) { notify(error.message, true); }
    finally { jobTimer = undefined; schedulePoll(); }
  }, 550);
}

async function startJob(path, options, source) {
  const job = await api(path, options);
  dismissedJobs.delete(job.id);
  tracked.set(job.id, {...job, source});
  renderJobs();
  schedulePoll();
}

async function restoreJobs() {
  for (const job of await api("/jobs")) {
    if (!tracked.has(job.id) && !dismissedJobs.has(job.id)) tracked.set(job.id, job);
  }
  renderJobs();
  schedulePoll();
}

function episodeTitle(episode) {
  return episode.title || episode.filename.replace(/\.mp3$/i, "");
}

function renderEpisodes() {
  $("empty-library").hidden = episodes.length > 0;
  $("search-field").hidden = episodes.length === 0;
  $("library-count").hidden = episodes.length === 0;
  $("library-count").textContent = episodes.length;
  $("player-empty").hidden = episodes.length === 0 || Boolean(selected);
  const normalize = (name) => name.normalize("NFD").replace(/\p{M}/gu, "").toLocaleLowerCase("pt-BR");
  const query = normalize($("search-episodes").value.trim());
  const matched = episodes.filter((episode) => {
    const byTitle = normalize(episodeTitle(episode)).includes(query);
    const byFile = normalize(episode.filename.replace(/\.mp3$/i, "")).includes(query);
    return byTitle || byFile;
  });
  $("empty-search").hidden = episodes.length === 0 || matched.length > 0;
  const visible = episodes.filter((episode) => episode.filename === selected || matched.includes(episode));
  $("episode-list").replaceChildren(...visible.map((episode) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(selected === episode.filename));
    const name = document.createElement("span");
    name.className = "episode-name";
    if (selected === episode.filename) {
      const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      icon.classList.add("icon");
      icon.setAttribute("aria-hidden", "true");
      const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
      use.setAttribute("href", "#i-wave");
      icon.append(use);
      name.append(icon);
    }
    const label = document.createElement("span");
    label.textContent = episodeTitle(episode);
    name.append(label);
    const duration = document.createElement("span");
    duration.className = "duration";
    duration.textContent = episode.duration;
    const date = document.createElement("span");
    date.className = "episode-date";
    date.textContent = episode.voice ? `${episode.voice} · ${episode.created_at}` : episode.created_at;
    button.append(name, duration, date);
    button.addEventListener("click", () => {
      selectEpisode(episode.filename);
      $("episode-title").focus();
    });
    item.append(button);
    return item;
  }));
}

function selectEpisode(filename) {
  const episode = episodes.find((entry) => entry.filename === filename);
  if (!episode || selected !== filename) {
    recordPosition();
    loadedEpisode = null;
  }
  if (!episode) { selected = null; audio.removeAttribute("src"); audio.load(); $("player-panel").hidden = true; renderEpisodes(); return; }
  const url = `/api/episodes/${encodeURIComponent(filename)}/audio`;
  if (selected !== filename) { audio.src = url; audio.playbackRate = playbackRate; }
  selected = filename;
  $("episode-title").textContent = episodeTitle(episode);
  const details = [episode.voice, episode.duration, `${episode.size_mb.toLocaleString("pt-BR")} MB`].filter(Boolean);
  $("episode-info").textContent = details.join(" · ");
  $("download").href = `${url}?download=true`;
  $("player-panel").hidden = false;
  renderEpisodes();
}

async function refreshEpisodes() {
  episodes = await api("/episodes");
  if (selected && !episodes.some((episode) => episode.filename === selected)) selectEpisode(null);
  else renderEpisodes();
}

function seek(offset) {
  if (Number.isFinite(audio.duration)) audio.currentTime = Math.max(0, Math.min(audio.duration, audio.currentTime + offset));
}

$("show-editor").addEventListener("click", () => show("studio"));
$("show-voices").addEventListener("click", () => show("voices"));
$("manage-voices").addEventListener("click", () => show("voices"));
$("create-first").addEventListener("click", () => show("studio"));
$("show-library").addEventListener("click", () => { show("library"); act(refreshEpisodes); });
$("search-episodes").addEventListener("input", renderEpisodes);
$("close-notice").addEventListener("click", () => notify(""));
$("dock-cancel").addEventListener("click", () => act(async () => {
  if (!dockPrimaryId) return;
  const updated = await api(`/jobs/${dockPrimaryId}/cancel`, {method: "POST"});
  tracked.set(updated.id, updated);
  renderJobs();
}));
$("dock-toggle").addEventListener("click", () => setDrawerOpen($("jobs-drawer").hidden));
$("close-drawer").addEventListener("click", () => setDrawerOpen(false));
$("clear-finished").addEventListener("click", clearFinishedJobs);
$("dock-dismiss").addEventListener("click", clearFinishedJobs);
$("refresh-library").addEventListener("click", () => act(refreshEpisodes));
$("engine").addEventListener("change", () => act(changeEngine));
$("voice-engine").addEventListener("change", () => {
  $("engine").value = $("voice-engine").value;
  act(changeEngine);
});
$("samples").addEventListener("change", renderSamples);
$("voice").addEventListener("change", updateGenerate);
for (const [source, target] of [["license", "voice-license"], ["voice-license", "license"]]) {
  $(source).addEventListener("change", () => {
    $(target).checked = $(source).checked;
    updateGenerate();
  });
}
$("script").addEventListener("input", editScript);
$("title").addEventListener("input", queueDraft);
$("pdf").addEventListener("change", (event) => act(async () => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) {
    event.target.value = "";
    throw new Error("O PDF excede o limite de 25 MiB.");
  }
  const draft = $("script").value;
  if (draft.trim() && !confirm("Substituir o texto atual pelo conteúdo do PDF?")) {
    event.target.value = "";
    return;
  }
  notify("Extraindo texto do PDF…");
  const bytes = await file.arrayBuffer();
  event.target.value = "";
  const result = await api("/scripts/extract-pdf", {method: "POST", headers: {"Content-Type": "application/pdf"}, body: bytes});
  if ($("script").value !== draft && !confirm("O roteiro mudou durante a extração. Substituí-lo pelo PDF?")) {
    notify("Roteiro atual preservado.");
    return;
  }
  $("script").value = result.text;
  editScript();
  notify("Texto extraído. Revise o roteiro antes de gerar.");
}));
$("voice-upload").addEventListener("submit", (event) => { event.preventDefault(); act(async () => {
  const body = new FormData();
  body.set("name", $("voice-name").value);
  body.set("authorized", String($("authorized").checked));
  body.set("transcript", $("transcript").value);
  body.set("accept_license", String($("license").checked));
  for (const file of $("samples").files) body.append("files", file);
  const engine = $("engine").value;
  await startJob(`/tts/engines/${engine}/voices`, {method: "POST", body}, engine);
}); });
$("transcribe").addEventListener("click", () => act(async () => {
  if (!$("samples").files.length || !$("authorized").checked) throw new Error("Selecione uma amostra de áudio e confirme a autorização de uso da voz.");
  const body = new FormData();
  body.set("file", $("samples").files[0]);
  body.set("authorized", "true");
  await startJob("/tts/engines/qwen3_06b/transcribe", {method: "POST", body});
}));
$("generate").addEventListener("click", () => act(() => startJob("/jobs", json("POST", {
  text: $("script").value, title: $("title").value, name: $("voice").value, engine: $("engine").value, accept_license: $("license").checked,
}))));
$("install-models").addEventListener("click", () => act(() => startJob("/setup/models", {method: "POST"})));
$("ollama-refresh").addEventListener("click", () => act(() => startJob("/ollama/models", {method: "POST"})));
$("prepare-script").addEventListener("click", () => act(() => startJob("/scripts/prepare", json("POST", {
  text: $("script").value, mode: $("script-mode").value, model: $("ollama-model").value || null,
}), $("script").value)));
$("import-library").addEventListener("submit", (event) => { event.preventDefault(); act(async () => {
  await startJob("/library/import", json("POST", {source: $("source").value}));
}); });
for (const button of $("speed").querySelectorAll("button")) {
  button.addEventListener("click", () => {
    const rate = Number(button.dataset.rate);
    audio.defaultPlaybackRate = rate;
    audio.playbackRate = rate;
  });
}
audio.addEventListener("ratechange", () => {
  playbackRate = audio.playbackRate;
  for (const button of $("speed").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.rate) === playbackRate));
  }
});
audio.addEventListener("loadedmetadata", () => {
  if (!selected || audio.currentSrc !== audio.src) return;
  loadedEpisode = selected;
  lastPositionSave = performance.now();
  const seconds = positions.get(selected);
  if (seconds > 0 && seconds < audio.duration) audio.currentTime = seconds;
});
audio.addEventListener("timeupdate", () => {
  if (performance.now() - lastPositionSave >= 4000) recordPosition();
});
for (const event of ["pause", "ended", "seeked"]) audio.addEventListener(event, recordPosition);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") flushContinuity();
});
window.addEventListener("pagehide", flushContinuity);
$("back").addEventListener("click", () => seek(-15));
$("delete-voice-dialog").addEventListener("close", () => act(async () => {
  const dialog = $("delete-voice-dialog");
  if (dialog.returnValue !== "delete") return;
  const engine = dialog.dataset.engine;
  const name = $("delete-voice-name").textContent;
  if (engine === "qwen3_06b" && previewName === name) stopPreview();
  await api(`/tts/engines/${engine}/voices/${encodeURIComponent(name)}`, {method: "DELETE"});
  await loadVoices();
  notify("Voz excluída.");
}));
$("forward").addEventListener("click", () => seek(15));
$("delete").addEventListener("click", () => {
  const episode = episodes.find((entry) => entry.filename === selected);
  $("delete-name").textContent = episode ? episodeTitle(episode) : selected;
  $("delete-dialog").returnValue = "";
  $("delete-dialog").showModal();
});
$("delete-dialog").addEventListener("close", () => act(async () => {
  if ($("delete-dialog").returnValue !== "delete" || !selected) return;
  const filename = selected;
  selectEpisode(null);
  await api(`/episodes/${encodeURIComponent(filename)}`, {method: "DELETE"});
  positions.delete(filename);
  await refreshEpisodes();
  notify("Episódio excluído.");
}));

act(async () => {
  await api("/health");
  $("connection").textContent = "Servidor local";
  $("connection").dataset.ready = "true";
  const catalog = await api("/tts/engines");
  engines = catalog.engines;
  for (const id of ["engine", "voice-engine"]) {
    $(id).replaceChildren(...engines.map((engine) => new Option(engine.label, engine.id)));
  }
  $("engine-field").hidden = engines.length <= 1;
  $("voice-engine-field").hidden = engines.length <= 1;
  $("engine").value = catalog.default_engine;
  await Promise.all([setupStatus(), changeEngine(), restoreJobs(), restoreState().finally(refreshEpisodes)]);
});
