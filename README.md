# NineCast

Transforme apostilas, PDFs, anotações e roteiros em episódios de podcast MP3 narrados com clonagem de voz — **100% local em CPU, gratuito e open-source**.

O código-fonte do NineCast é distribuído sob a licença [AGPL-3.0](LICENSE). Os modelos de voz e componentes empacotados possuem [licenças próprias](NOTICE.md).

👉 **Download pronto para usar (Windows e Linux):** [Releases do NineCast](https://github.com/Empty7k/NineCast/releases/latest)

---

## 1. Visão geral e principais recursos (v0.6.0)

Todo o processamento — extração e limpeza de PDF, preparação opcional de roteiro com IA local, normalização de texto em português, clonagem de voz, masterização acústica e biblioteca local — roda **diretamente no seu computador**, sem envio de textos ou gravações para a nuvem e com servidor local restrito a `127.0.0.1`.

- **Aplicativo desktop nativo (Windows x64 e Linux x86_64):** empacotado com Tauri, FastAPI, Python 3.12 e FFmpeg LGPL já incluídos no instalador — não é necessário configurar Python ou dependências manualmente para usar o app.
- **Clonagem de voz local em CPU:**
  - **Qwen3-TTS 0.6B** (Apache-2.0, motor padrão do app desktop) + transcrição automática local com **faster-whisper** (MIT).
  - Aceita de **1 a 3 amostras** nos formatos `.wav`, `.mp3`, `.m4a`, `.ogg` ou `.opus` (com conversão segura para WAV via FFmpeg e prévia de áudio na aba **Vozes**).
  - No modo de desenvolvimento, o motor **XTTS-v2** *(mais rápido em CPU, de 1 a 5 WAVs)* também continua disponível.
- **Interface Mar e Sereias:**
  - Alternância entre os temas **Mar Profundo** (escuro) e **Pérola & Espuma** (claro), 100% offline.
  - Navegação direta em 3 abas: **Criar episódio**, **Vozes** e **Biblioteca**.
  - **Dock flutuante de atividades** no rodapé com barra de progresso, fila expansível (**Atividades**), botão **Cancelar** e **Limpar concluídas**, além de recuperação automática de tarefas ao recarregar.
  - Notificações no topo com atalho **Ouvir agora** e persistência automática de rascunho e ponto de reprodução.
- **Download resiliente de modelos:** retentativas automáticas em falhas de rede, validação TLS com `certifi`, retomada de transferências parciais e progresso em MB e percentual.
- **Preparação opcional de roteiros com IA local (Ollama):** transforma textos densos ou PDFs em **Roteiro didático** ou **Resumo de revisão**. O NineCast inicia e encerra `ollama serve` sob demanda em loopback (`OLLAMA_NO_CLOUD=1`) apenas durante a preparação.
- **Texto e áudio tratados para estudo:** limpeza de PDFs com PyMuPDF (remoção de cabeçalhos, rodapés repetidos, numeração solta e URLs), normalização pré-TTS em PT-BR (`R$`, `%`, datas, ordinais, números e símbolos como `§` e `&`), masterização via FFmpeg (`192 kbps`, mono, `48 kHz`), nomes limpos para os episódios, tags ID3, busca, download MP3 e player com saltos de `±15 s` e velocidades `1×`, `1,25×`, `1,5×` e `2×`.

---

## 2. Instalação rápida (Aplicativo Desktop — Recomendado)

Baixe o instalador mais recente na página de [Releases](https://github.com/Empty7k/NineCast/releases/latest):

### Windows (`NineCast_0.6.0_x64-setup.exe`)
1. Baixe e execute o instalador `NineCast_0.6.0_x64-setup.exe`.
   - **Aviso do Windows SmartScreen:** por ser uma versão beta sem assinatura digital paga, o Windows pode exibir uma tela de proteção; clique em **Mais informações** → **Executar assim mesmo**.
   - **Caminho de instalação curto:** escolha uma pasta com até **100 caracteres** (por exemplo, `%LOCALAPPDATA%\NineCast`) para respeitar o limite de caminhos do Windows com o runtime Python empacotado.
2. Abra o **NineCast** pelo menu Iniciar ou atalho da área de trabalho.

### Linux (`NineCast_0.6.0_amd64.AppImage`)
1. Baixe o arquivo `NineCast_0.6.0_amd64.AppImage`.
2. Conceda permissão de execução e execute:
   ```bash
   chmod +x NineCast_0.6.0_amd64.AppImage
   ./NineCast_0.6.0_amd64.AppImage
   ```
   > **Nota:** na maioria das distribuições Linux, arquivos `.AppImage` exigem FUSE (`libfuse2` / `fuse2`). Em ambientes sem FUSE disponível, execute com `APPIMAGE_EXTRACT_AND_RUN=1 ./NineCast_0.6.0_amd64.AppImage`.

---

## 3. Primeiros passos no aplicativo

1. **Baixar os modelos de voz (primeira abertura):**
   - Ao abrir o aplicativo sem os pesos locais, clique em **Baixar modelos** no banner superior.
   - O app baixa localmente o `Qwen3-TTS-12Hz-0.6B-Base` (~2,3 GB) e o `faster-whisper small` INT8 (~240 MB). Depois disso, a geração funciona offline.
2. **Cadastrar uma voz autorizada (aba `Vozes`):**
   - Utilize apenas gravações de voz que você tenha autorização explícita para clonar.
   - Informe o nome, envie de **1 a 3 amostras limpas** (`.wav`, `.mp3`, `.m4a`, `.ogg` ou `.opus`), marque a autorização e clique em **Transcrever amostra** para revisar o texto da 1ª gravação (ou deixe em branco para transcrever automaticamente ao salvar).
   - Clique em **Salvar voz** e use a prévia integrada na lista para conferir a referência.
3. **Criar e gerar o episódio (aba `Criar episódio`):**
   - *(Opcional)* Informe o **Título do episódio** (usado no nome limpo do `.mp3` e nas tags ID3).
   - Cole seu texto ou clique em **Importar PDF** (PDFs com camada de texto selecionável).
   - *(Opcional)* Expanda **Preparar roteiro com Ollama**, escolha **Roteiro didático** ou **Resumo de revisão** e selecione um modelo local instalado para estruturar o texto antes de narrar.
   - Escolha a voz e clique em **Gerar episódio**. Acompanhe o andamento pelo dock flutuante no rodapé.
4. **Ouvir e gerenciar (aba `Biblioteca`):**
   - Pesquise episódios pelo título ou arquivo, ouça no player com saltos de `−15 s` / `+15 s` e velocidades `1×` a `2×`, baixe o `.mp3` ou exclua com confirmação.
   - **Migrando da v0.5.0?** Abra **Biblioteca → Importar biblioteca anterior**, informe o caminho completo da pasta `data` da versão anterior e importe seus episódios e perfis Qwen existentes.

---

## 4. Requisitos de sistema e IA local opcional (Ollama)

O NineCast foi projetado para rodar em **CPU** (sem necessidade de GPU dedicada):

| Recurso | Mínimo recomendado *(somente TTS)* | Recomendado *(TTS + IA local Ollama)* |
|---|---|---|
| **Sistema operacional** | Windows x64 ou Linux x86_64 | Windows x64 ou Linux x86_64 |
| **Processador (CPU)** | 4 núcleos físicos ou mais | 6 núcleos físicos ou mais |
| **Memória RAM** | 8 GB | 16 GB *(modelos 8B+ exigem RAM livre extra)* |
| **Espaço livre em disco** | ~5 GB *(app + modelos Qwen/Whisper)* | ~10–15 GB *(+ modelos Ollama e episódios)* |

### Preparação opcional de roteiros com Ollama
O aplicativo desktop já funciona sem Ollama. Se quiser usar **Preparar roteiro com Ollama**:

1. Instale o [Ollama](https://ollama.com/) no seu sistema:
   - **Linux:** gerenciador da distro (ex.: `sudo pacman -S ollama`) ou instalador oficial em [ollama.com/download/linux](https://ollama.com/download/linux).
   - **Windows:** `winget install --id Ollama.Ollama -e`.
2. Baixe ao menos um modelo local:
   ```bash
   # Opção leve e rápida (padrão recomendada para a maioria das máquinas)
   ollama pull qwen2.5:3b

   # Opção intermediária (mais lenta e exige mais RAM; útil para textos técnicos)
   ollama pull qwen3:8b
   ```
3. Não é necessário deixar `ollama serve` aberto: o NineCast reutiliza um servidor já ativo em `127.0.0.1:11434` ou inicia um processo temporário (`OLLAMA_NO_CLOUD=1`) apenas enquanto prepara o roteiro.

---

## 5. Execução a partir do código-fonte (Desenvolvimento)

Para rodar ou contribuir diretamente no repositório, você precisará de **[uv](https://docs.astral.sh/uv/)** (que gerencia o Python `3.12`) e **FFmpeg** (com `ffprobe`) no `PATH`.

### Pré-requisitos no sistema
- **Linux:**
  ```bash
  # Ubuntu / Debian / Linux Mint
  sudo apt update && sudo apt install -y ffmpeg

  # Arch Linux / CachyOS / Manjaro
  sudo pacman -S ffmpeg

  # uv
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell):**
  ```powershell
  winget install --id astral-sh.uv -e
  winget install --id Gyan.FFmpeg.Shared -e
  ```
  *(No Windows, a variante `Gyan.FFmpeg.Shared` inclui as DLLs necessárias ao ambiente principal.)*

### Instalar dependências e iniciar a interface web da v0.6.0
```bash
git clone https://github.com/Empty7k/NineCast.git
cd NineCast
uv sync --locked
uv run --locked uvicorn api:app --host 127.0.0.1 --port 8000
```

Acesse [http://127.0.0.1:8000/](http://127.0.0.1:8000/) para a interface ou [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) para a documentação interativa da API.

Você também pode usar os lançadores prontos:
- **Linux:** `./ninecast.sh` (ou `./ninecast.sh --install-desktop` para criar atalho em `~/.local/share/applications/NineCast.desktop`).
- **Windows:** `powershell -NoProfile -ExecutionPolicy Bypass -File .\ninecast.ps1`.

### Habilitar o motor Qwen3-TTS 0.6B no checkout de desenvolvimento
No modo de código-fonte, o ambiente principal `.venv/` usa o **XTTS-v2** como padrão, e o **Qwen3-TTS 0.6B** roda em um ambiente virtual isolado (`.venv-qwen-tts/`):
- **Linux:**
  ```bash
  ./ninecast.sh --install-qwen-tts
  ```
- **Windows (instale o SoX antes):**
  ```powershell
  winget install --id ChrisBagwell.SoX -e
  powershell -NoProfile -ExecutionPolicy Bypass -File .\ninecast.ps1 -InstallQwenTts
  ```

### Interface legada (v0.5.0 Streamlit)
Caso queira abrir especificamente a interface legada em Streamlit:
```bash
uv run --locked streamlit run app.py
```

### Configurações locais (`.env`)
Copie [`.env.example`](.env.example) para `.env` para personalizar opções lidas por [`config.py`](config.py):
- `CPU_THREADS=6` — quantidade de núcleos físicos da CPU usados na síntese.
- `TTS_ENGINE=xtts` — motor inicial fora do app desktop (`xtts` ou `qwen3_06b`; no app desktop o padrão é `qwen3_06b`).
- `DEFAULT_LANGUAGE=pt` — idioma padrão da síntese e transcrição.
- `MAX_TEXT_CHARS=50000`, `XTTS_MAX_CHARS=220`, `QWEN_TTS_MAX_CHARS=220` — limites por episódio e por bloco.
- `QWEN_TTS_MODEL=Qwen/Qwen3-TTS-12Hz-0.6B-Base` e `WHISPER_MODEL=small` — modelos de fala e transcrição.
- `OLLAMA_BASE_URL=http://127.0.0.1:11434`, `OLLAMA_MODEL=qwen2.5:3b`, `LLM_NUM_CTX=4096`, `LLM_MAX_SECTION_CHARS=3200`, `LLM_TIMEOUT_SECONDS=600` — integração local com Ollama.
- `COQUI_TOS_AGREED=0` — confirmação da licença CPML do XTTS-v2.

---

## 6. Compilação dos instaladores desktop

### Automático no GitHub Actions
O workflow [`.github/workflows/installers.yml`](.github/workflows/installers.yml) compila automaticamente o instalador Windows (`.exe` NSIS) e Linux (`.AppImage`), verifica a inicialização do AppImage e anexa os arquivos diretamente na Release do GitHub sempre que uma nova Release é publicada (`release: types: [published]`, ou sob demanda via `workflow_dispatch` informando `release_tag`).

### Compilação local
Requer `uv`, Rust e os [pré-requisitos do Tauri v2](https://v2.tauri.app/start/prerequisites/). Instale a CLI do Tauri (`cargo install tauri-cli --version '^2' --locked`, ou via `@tauri-apps/cli@2.13.0`) e prepare o runtime empacotado:

```bash
uv run --no-project --python 3.12.16 desktop/stage.py
```

- **Windows:**
  ```powershell
  cargo tauri build --ci --bundles nsis
  ```
- **Linux** *(requer também `libtbb12` instalada)*:
  ```bash
  site="$PWD/src-tauri/runtime/python/lib/python3.12/site-packages"
  LD_LIBRARY_PATH="$site/torch/lib:$site/torchaudio/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    APPIMAGE_EXTRACT_AND_RUN=1 cargo tauri build --ci --bundles appimage
  ```

Os critérios de aceite de instalação, geração, reprodução e atualização estão documentados em [`docs/v0.6.0.md`](docs/v0.6.0.md).

---

## 7. Estrutura e arquitetura do projeto

```text
NineCast/
├── .github/workflows/
│   ├── installers.yml           # Build de .exe/.AppImage e upload automático nas Releases
│   └── tests.yml                # CI de testes unitários e de API em Linux e Windows
├── desktop/
│   ├── pyproject.toml           # Dependências enxutas do runtime desktop empacotado
│   ├── stage.py                 # Prepara Python 3.12, FFmpeg LGPL e valida caminhos no Windows
│   └── uv.lock                  # Lockfile do runtime desktop
├── docs/
│   └── v0.6.0.md                # Plano e critérios de aceite da versão 0.6.0
├── frontend/                    # Interface web local "Mar e Sereias" (HTML/CSS/JS offline)
│   ├── index.html               # Abas Criar episódio, Vozes, Biblioteca e dock de atividades
│   ├── app.js                   # Cliente da API, fila de tarefas, player, busca e tema
│   ├── style.css                # Temas Mar Profundo e Pérola & Espuma
│   ├── loading.html             # Splash de inicialização da janela desktop
│   ├── startup-error.html       # Tela de diagnóstico caso o backend local falhe ao iniciar
│   └── ocean.svg                # Ilustração vetorial offline
├── services/
│   ├── audio.py                 # Fatiamento, montagem WAV, micro-fades e masterização MP3
│   ├── content.py               # Extração e limpeza de ruído de PDFs (PyMuPDF)
│   ├── data_import.py           # Importação segura de biblioteca e vozes da v0.5.0
│   ├── job_worker.py            # Worker isolado em subprocesso para tarefas em segundo plano
│   ├── jobs.py                  # Fila e estado das tarefas (geração, download de modelos, voz)
│   ├── library.py               # Listagem com duração/tags ID3 (ffprobe), busca e exclusão segura
│   ├── llm.py                   # Integração local com Ollama (127.0.0.1) sob demanda e RAM
│   ├── model_setup.py           # Download resiliente dos modelos Qwen3-TTS e Whisper (TLS/retentativas)
│   ├── process_tree.py          # Encerramento limpo de árvores de subprocessos
│   ├── qwen_tts.py              # Perfis Qwen 1–3 amostras, transcrição e cliente do worker
│   ├── qwen_tts_worker.py       # Subprocesso isolado de síntese Qwen3-TTS 0.6B e faster-whisper
│   ├── reference_audio.py       # Conversão segura de .mp3/.m4a/.ogg/.opus para WAV via FFmpeg
│   ├── tts_catalog.py           # Metadados e catálogo dos motores de voz
│   ├── tts_text.py              # Normalização pré-TTS em PT-BR (R$, %, datas, ordinais, números)
│   ├── ui_state.py              # Persistência atômica de rascunho, aba e ponto de reprodução
│   ├── voice.py                 # Motor XTTS-v2, preparo de latentes (.pt) e descarregamento
│   └── voice_profiles.py        # Listagem e exclusão protegida de perfis de voz
├── src-tauri/                   # Shell desktop Tauri v2 (Rust) + hooks NSIS de caminho curto
├── tests/                       # Suíte automatizada (API, serviços, staging, UI state) e benchmarks
├── api.py                       # Servidor FastAPI, rotas REST, CSP e proteção por token de sessão
├── api_work.py                  # Orquestração de tarefas assíncronas expostas pela API
├── app.py                       # Interface legada Streamlit (v0.5.0)
├── config.py                    # Configurações, caminhos de dados/modelos e leitura do .env
├── desktop_server.py            # Inicialização do servidor Uvicorn acoplada ao processo Tauri
├── ninecast.sh                  # Lançador Linux e instaladores auxiliares (--install-desktop / --install-qwen-tts)
├── ninecast.ps1                 # Lançador Windows (-InstallQwenTts)
├── LICENSE                      # Licença GNU AGPL-3.0
├── NOTICE.md                    # Avisos de licenças e fontes de componentes distribuídos
├── pyproject.toml               # Metadados e dependências do ambiente de desenvolvimento (v0.6.0)
└── uv.lock                      # Lockfile do ambiente de desenvolvimento
```

---

## 8. Testes e validações

Para executar a suíte automatizada sem carregar os pesos pesados de XTTS, Qwen ou Ollama:

```bash
# Linux
uv run --locked python -m unittest discover -s tests -p "test_*.py" -v
```

```powershell
# Windows
$env:PYTHONUTF8 = "1"
uv run --locked python -m unittest discover -s tests -p "test_*.py" -v
```

### Testes opcionais de integração e benchmarks em CPU
Se houver amostras `.wav` em `data/voices/` e os pesos do XTTS-v2 em `data/models/`:

```bash
COQUI_TOS_AGREED=1 .venv/bin/python tests/test_voice_service.py --integration
COQUI_TOS_AGREED=1 .venv/bin/python tests/test_audio_service.py --integration
.venv/bin/python tests/benchmark_xtts.py --speaker-wav /caminho/para/referencia.wav --agree-license
.venv/bin/python tests/benchmark_llm.py --with-xttsCycle
```

---

## 9. Observações, limitações e licenças

- **Desempenho em CPU:** a síntese neural local em CPU é mais lenta que o tempo real — o **Qwen3-TTS 0.6B** prioriza naturalidade e fidelidade de timbre, enquanto o **XTTS-v2** *(disponível em modo desenvolvimento)* costuma ser ~2× mais rápido.
- **Modelos de IA local:** modelos compactos (`3B`) são rápidos no dia a dia; modelos maiores (`8B`–`14B`) exigem significativamente mais RAM livre. Sempre revise o roteiro gerado antes de narrar.
- **PDFs digitalizados:** apenas PDFs com camada de texto selecionável são suportados no momento (suporte opcional a OCR local está previsto como melhoria futura).
- **Ética:** clone apenas a sua própria voz ou vozes para as quais você possua autorização explícita.
- **Licenças dos componentes principais** *(detalhes completos em [`NOTICE.md`](NOTICE.md))*:
  - **NineCast:** [GNU AGPL-3.0](LICENSE).
  - **Qwen3-TTS 0.6B:** Apache-2.0.
  - **faster-whisper / Whisper:** MIT.
  - **FFmpeg empacotado:** LGPL (`8.1.4`).
  - **PyMuPDF:** AGPL.
  - **XTTS-v2 *(modo desenvolvimento)*:** [Coqui Public Model License (CPML)](https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt) — uso **não comercial**.
  - **Modelos Ollama:** seguem a licença de cada modelo baixado (ex.: Apache-2.0 para `qwen2.5:3b` e `qwen3:8b`).
