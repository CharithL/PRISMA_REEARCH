# Windows quick start

Install Git for Windows, Python 3.12 x64 with the Python launcher, and Ollama for Windows. Start Ollama. In PowerShell run

```powershell
cd $HOME
git clone --branch codex/evidence-director --single-branch https://github.com/CharithL/PRISMA_REEARCH.git PRISMA-Studio
cd .\PRISMA-Studio
.\Prisma.cmd
```

On later launches, double-click Prisma.cmd in File Explorer. It creates a local .venv, installs dependencies and checks for llama3.1. Open http://127.0.0.1:8765 and keep the terminal open. For updates run `git pull --ff-only` from this repository folder. The pip version notice is optional.

If you already created a virtual environment in your home directory, you can reuse it instead of the launcher. From the folder containing requirements-studio.txt run

```powershell
& "$HOME\.venv\Scripts\python.exe" -m pip install -r .\requirements-studio.txt
$env:RESEARCH_MODEL = "llama3.1"
& "$HOME\.venv\Scripts\python.exe" -m investigation.studio
```

## Separate scale test

Double-click Study1001.cmd for the preconfigured remote-work benchmark. This downloads about 180 MB of additional model files and searches Europe PMC. It can take a long time on CPU. Keep the terminal open. Resume with the same command after an interruption. Do not start two copies. The launcher uses Python 3.12 in the repository's own .venv. You can set RESEARCH_MODEL in PowerShell before starting to use another installed Ollama model.

The run requires 1,001 unique title/abstract records. It applies SmolLM2 to the whole title and abstract for each paper using constrained next-token class scores. MiniLM retrieves passages and ranks papers. The default budget gives four papers to the chat model for detailed assessment, including one with full text. Screening predictions are experimental and can be highly biased. The review is a scale test, not an exhaustive systematic review. Missing model outputs fail the run. Inspect .cache\study\report.txt and .cache\study\review.zip or open Research library in Studio. Model calls and full-text downloads need appropriate service access.

Windows launchers are intended for native Windows. The optional experiment sandbox requires Linux with bubblewrap and prlimit. Use WSL with those tools installed for that feature. Never run arbitrary downloaded code on your host.
