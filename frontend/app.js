const $ = (id) => document.getElementById(id);
const audio = $("audio");
const terminal = new Set(["succeeded", "failed", "cancelled"]);
const tracked = new Map();
const captions = {episode: "Gerar episódio", voice: "Cadastrar voz", transcribe: "Transcrever amostra", script: "Preparar roteiro", ollama_models: "Buscar modelos do Ollama", models: "Baixar modelos", import: "Importar biblioteca"};
let engines = [];
let setup = {};
let episodes = [];
let selected = null;
let metricTimer;
let jobTimer;

function notify(message, error = false) {
  $("notice").textContent = message;
  $("notice").dataset.error = String(error);
  $("notice").hidden = !message;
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
  for (const [id, button] of [["studio", "show-editor"], ["library", "show-library"]]) {
    $(id).hidden = id !== section;
    if (id === section) $(button).setAttribute("aria-current", "page");
    else $(button).removeAttribute("aria-current");
  }
}

function updateGenerate() {
  const engine = engines.find((option) => option.id === $("engine").value);
  $("generate").disabled = !engine?.available || !$("voice").value || !$("script").value.trim()
      || $("script").value.length > (setup.max_text_chars || 50000)
      || (setup.desktop && !setup.installed) || (engine.requires_cpml && !$("license").checked);
}

async function loadVoices(preferred = $("voice").value) {
  const engine = $("engine").value;
  if (!engine) return;
  const voices = await api(`/tts/engines/${engine}/voices`);
  if ($("engine").value !== engine) return;
  $("voice").replaceChildren(...voices.map((name) => new Option(name, name)));
  if (!voices.length) $("voice").add(new Option("Nenhuma voz cadastrada", ""));
  if (voices.includes(preferred)) $("voice").value = preferred;
  updateGenerate();
}

async function changeEngine() {
  const engine = engines.find((option) => option.id === $("engine").value);
  if (!engine) return;
  $("engine-info").textContent = `${engine.perfil} · ${engine.ram_estimada}`;
  $("license-field").hidden = !engine.requires_cpml;
  $("transcript-field").hidden = !engine.requires_transcript;
  $("samples-label").textContent = `Amostras WAV · até ${engine.requires_transcript ? 3 : 5}`;
  await loadVoices();
  changeText();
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

async function setupStatus() {
  setup = await api("/setup");
  $("setup").hidden = !setup.engine_available || setup.installed;
  $("setup-text").textContent = `O download inicial usa cerca de ${setup.download_size_gb} GB. Depois disso, a geração pode funcionar offline.`;
  updateGenerate();
}

function jobItem(job) {
  const item = document.createElement("li");
  const name = document.createElement("strong");
  name.textContent = captions[job.kind] || "Tarefa";
  const message = document.createElement("p");
  message.textContent = job.error || job.message;
  item.append(name, message);
  if (!terminal.has(job.status)) {
    const progress = document.createElement("progress");
    progress.setAttribute("aria-label", captions[job.kind] || "Progresso");
    if (job.total) { progress.max = job.total; progress.value = job.current; }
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

function renderJobs() {
  const focusedJob = document.activeElement?.dataset.job;
  const all = [...tracked.values()].reverse();
  const visible = all.filter((job, index) => index < 6 || !terminal.has(job.status));
  $("jobs").hidden = !visible.length;
  $("job-list").replaceChildren(...visible.map(jobItem));
  if (focusedJob) $("job-list").querySelector(`[data-job="${focusedJob}"]`)?.focus({preventScroll: true});
  $("install-models").disabled = all.some((job) => job.kind === "models" && !terminal.has(job.status));
}

async function handleResult(job, previous) {
  if (job.error) { notify(job.error, true); return; }
  if (job.status !== "succeeded") return;
  const result = job.result;
  if (job.kind === "episode") {
    notify("Episódio pronto na biblioteca.");
    await refreshEpisodes();
    if (!$("library").hidden) selectEpisode(result.filename);
  } else if (job.kind === "voice") {
    $("voice-upload").reset();
    $("voice-form").open = false;
    await loadVoices(result.name);
    notify("Voz cadastrada.");
  } else if (job.kind === "transcribe") {
    $("transcript").value = result.text;
    notify("Transcrição pronta para revisar.");
  } else if (job.kind === "script") {
    if ($("script").value === previous.source) {
      $("script").value = result.script;
      changeText();
      notify(result.truncated ? "Roteiro preparado. Parte do texto atingiu o limite do modelo." : "Roteiro preparado para revisar.");
    } else {
      const apply = document.createElement("button");
      apply.type = "button";
      apply.className = "secondary";
      apply.textContent = "Aplicar roteiro preparado";
      apply.addEventListener("click", () => { $("script").value = result.script; changeText(); notify("Roteiro aplicado."); });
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
  tracked.set(job.id, {...job, source});
  renderJobs();
  schedulePoll();
}

function renderEpisodes() {
  $("empty-library").hidden = episodes.length > 0;
  $("episode-list").replaceChildren(...episodes.map((episode) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = episode.filename.replace(/\.mp3$/i, "");
    button.setAttribute("aria-pressed", String(selected === episode.filename));
    const details = document.createElement("span");
    details.textContent = `${episode.duration} · ${episode.created_at}`;
    button.append(details);
    button.addEventListener("click", () => selectEpisode(episode.filename));
    item.append(button);
    return item;
  }));
}

function selectEpisode(filename) {
  const episode = episodes.find((entry) => entry.filename === filename);
  if (!episode) { selected = null; audio.removeAttribute("src"); audio.load(); $("player-panel").hidden = true; renderEpisodes(); return; }
  const url = `/api/episodes/${encodeURIComponent(filename)}/audio`;
  if (selected !== filename) { audio.src = url; audio.playbackRate = Number($("speed").value); }
  selected = filename;
  $("episode-title").textContent = filename.replace(/\.mp3$/i, "");
  $("episode-info").textContent = `${episode.duration} · ${episode.size_mb.toLocaleString("pt-BR")} MB`;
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
$("show-library").addEventListener("click", () => { show("library"); act(refreshEpisodes); });
$("refresh-library").addEventListener("click", () => act(refreshEpisodes));
$("engine").addEventListener("change", () => act(changeEngine));
$("voice").addEventListener("change", updateGenerate);
$("license").addEventListener("change", updateGenerate);
$("script").addEventListener("input", changeText);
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
  changeText();
  notify("Texto extraído. Revise o roteiro antes de gerar.");
}));
$("voice-upload").addEventListener("submit", (event) => { event.preventDefault(); act(async () => {
  const body = new FormData();
  body.set("name", $("voice-name").value);
  body.set("authorized", String($("authorized").checked));
  body.set("transcript", $("transcript").value);
  body.set("accept_license", String($("license").checked));
  for (const file of $("samples").files) body.append("files", file);
  await startJob(`/tts/engines/${$("engine").value}/voices`, {method: "POST", body});
}); });
$("transcribe").addEventListener("click", () => act(async () => {
  if (!$("samples").files.length || !$("authorized").checked) throw new Error("Selecione um WAV e confirme a autorização de uso da voz.");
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
  show("studio");
}); });
$("speed").addEventListener("change", () => { audio.playbackRate = Number($("speed").value); });
$("back").addEventListener("click", () => seek(-15));
$("forward").addEventListener("click", () => seek(15));
$("delete").addEventListener("click", () => {
  $("delete-name").textContent = selected;
  $("delete-dialog").returnValue = "";
  $("delete-dialog").showModal();
});
$("delete-dialog").addEventListener("close", () => act(async () => {
  if ($("delete-dialog").returnValue !== "delete" || !selected) return;
  const filename = selected;
  selectEpisode(null);
  await api(`/episodes/${encodeURIComponent(filename)}`, {method: "DELETE"});
  await refreshEpisodes();
  notify("Episódio excluído.");
}));

act(async () => {
  await api("/health");
  $("connection").textContent = "Servidor local";
  $("connection").dataset.ready = "true";
  const catalog = await api("/tts/engines");
  engines = catalog.engines;
  $("engine").replaceChildren(...engines.map((engine) => new Option(engine.label, engine.id)));
  $("engine").value = catalog.default_engine;
  await Promise.all([setupStatus(), changeEngine(), refreshEpisodes()]);
});
