import os
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.table import Table

from .core.config import Config, load_config
from .model.engine import detect_environment

_PROJECT_ROOT = Path(__file__).parent.parent
_DEFAULT_DB = str(_PROJECT_ROOT / "data" / "fball_dl.db")
_DEFAULT_MODEL_DIR = str(_PROJECT_ROOT / "models")

console = Console()


def _ask_with_default(prompt_text: str, default: str) -> str:
    result = Prompt.ask(prompt_text, default=default)
    return result if result else default


def run_setup(env_path: Optional[str] = None) -> Config:
    console.clear()
    console.print(
        Panel.fit(
            "[bold cyan]fball-dl Setup Wizard[/bold cyan]\n"
            "[dim]Deep Learning Intelligence Layer for Fball-bot[/dim]",
            border_style="cyan",
        )
    )

    env = detect_environment()
    _print_environment(env)

    if env_path and Path(env_path).exists():
        use_existing = Confirm.ask(
            f"\nExisting config found at {env_path}. Use it?",
            default=True,
        )
        if use_existing:
            return load_config(env_path)

    console.print("\n[bold]=== Inference Engine Selection ===[/bold]")
    console.print("Choose how the LSTM model runs on your device:")
    console.print("  [1] NumPy forward pass (lightest — always works)")
    console.print("  [2] ONNX Runtime (fastest — 30MB dep)")
    console.print("  [3] PyTorch native (if installed)")
    console.print("  [4] Auto-detect (picks best) [default]")
    engine_choice = _ask_with_default("Engine mode", "4")
    engine_map = {"1": "numpy", "2": "onnx", "3": "pytorch", "4": "auto"}
    engine_mode = engine_map.get(engine_choice, "auto")

    console.print("\n[bold]=== Training Backend ===[/bold]")
    console.print("  [A] Google Colab (free cloud GPU, manual)")
    console.print("  [B] Local PyTorch (auto daily fine-tune)")
    console.print("  [C] Pre-trained only (no fine-tune) [default]")
    train_choice = _ask_with_default("Training backend", "C").upper()
    train_map = {"A": "colab", "B": "local", "C": "pretrained"}
    training_backend = train_map.get(train_choice, "pretrained")

    console.print("\n[bold]=== API Configuration (press Enter to skip) ===[/bold]")
    console.print("[dim]API keys are optional. Without them, some features degrade.[/dim]")
    football_key = _ask_with_default("API-Football key", "skip")
    if football_key == "skip":
        football_key = ""
    gemini_key = _ask_with_default("Gemini API key", "skip")
    if gemini_key == "skip":
        gemini_key = ""

    console.print("\n[bold]=== Trading Configuration ===[/bold]")
    paper = Confirm.ask("Paper trading mode?", default=True)
    initial_capital = _ask_with_default("Initial capital (USD)", "10.0")
    max_per_trade = _ask_with_default("Max per trade (USD)", "3.0")

    db_path = _ask_with_default("Database path", _DEFAULT_DB)
    model_dir = _ask_with_default("Model directory", _DEFAULT_MODEL_DIR)

    env_path = env_path or str(_PROJECT_ROOT / ".env")
    _write_env(
        env_path,
        engine_mode=engine_mode,
        training_backend=training_backend,
        football_api_key=football_key,
        gemini_api_key=gemini_key,
        paper_trading=str(paper).lower(),
        initial_capital=initial_capital,
        max_per_trade_usd=max_per_trade,
        db_path=db_path,
        model_dir=model_dir,
    )

    _generate_dummy_weights(model_dir)

    config = load_config(env_path)
    _check_config_warnings(config)

    console.print(
        Panel.fit(
            "[green]Setup complete![/green]\n"
            f"Engine: {engine_mode} | Training: {training_backend}\n"
            f"Config: {env_path}\n"
            "Run [bold]python main.py[/bold] to start",
            border_style="green",
        )
    )
    return config


def _check_config_warnings(config: Config):
    warnings = []
    if not config.football_api_key:
        warnings.append("No Football API key — live match events disabled")
    if not config.gemini_api_key:
        warnings.append("No Gemini API key — strategy selection degraded to rule-based")
    if not Path(config.model_dir, "weights.npy").exists():
        warnings.append("No weights found — run setup or train in Colab")
    if warnings:
        console.print("\n[bold yellow]Warnings:[/bold yellow]")
        for w in warnings:
            console.print(f"  [yellow]⚠ {w}[/yellow]")


def _print_environment(env: dict):
    table = Table(title="Environment Detection")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Note", style="dim")

    for name, available in [
        ("NumPy", env.get("numpy", False)),
        ("PyTorch", env.get("pytorch", False)),
        ("ONNX Runtime", env.get("onnxruntime", False)),
        ("Google Colab", env.get("colab", False)),
        ("GPU", env.get("gpu", False)),
    ]:
        status = "[green]Available[/green]" if available else "[dim]Not found[/dim]"
        table.add_row(
            name, status,
            "Always available" if name == "NumPy" and available else "",
        )
    console.print(table)


def _write_env(path: str, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    template = f"""# fball-dl Configuration
ENGINE_MODE={kwargs.get("engine_mode", "auto")}
TRAINING_BACKEND={kwargs.get("training_backend", "pretrained")}

FOOTBALL_API_KEY={kwargs.get("football_api_key", "")}
FOOTBALL_LEAGUE_ID=1
FOOTBALL_SEASON=2026

GEMINI_API_KEY={kwargs.get("gemini_api_key", "")}

WALLET_PRIVATE_KEY=
POLYMARKET_CLOB_URL=https://clob.polymarket.com
POLYMARKET_GAMMA_URL=https://gamma-api.polymarket.com
POLYMARKET_WS_URL=wss://sports-api.polymarket.com/ws

TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

PAPER_TRADING={kwargs.get("paper_trading", "true")}
INFERENCE_INTERVAL_S=1.5
MAX_CONCURRENT_MATCHES=3
INITIAL_CAPITAL={kwargs.get("initial_capital", "10.0")}
RISK_MAX_PER_TRADE_USD={kwargs.get("max_per_trade_usd", "3.0")}
RISK_DAILY_MAX_LOSS_PCT=0.05

DB_PATH={kwargs.get("db_path", _DEFAULT_DB)}
MODEL_DIR={kwargs.get("model_dir", _DEFAULT_MODEL_DIR)}

MISTAKE_OVERSAMPLE_WEIGHT=3.0
RETRAIN_MIN_SAMPLES=50
RETRAIN_INTERVAL_DAYS=1
"""
    path.write_text(template)
    console.print(f"[dim]Config written to {path}[/dim]")


def _generate_dummy_weights(model_dir: str):
    import numpy as np
    weights_path = Path(model_dir) / "weights.npy"

    if weights_path.exists():
        console.print("[dim]Weights file already exists, skipping[/dim]")
        return

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    h, inp = 128, 24
    w = {
        "lstm.weight_ih_l0": np.random.randn(4 * h, inp).astype(np.float32) * 0.01,
        "lstm.weight_hh_l0": np.random.randn(4 * h, h).astype(np.float32) * 0.01,
        "lstm.bias_ih_l0": np.zeros((4 * h,), dtype=np.float32),
        "lstm.bias_hh_l0": np.zeros((4 * h,), dtype=np.float32),
        "lstm.weight_ih_l1": np.random.randn(4 * h, h).astype(np.float32) * 0.01,
        "lstm.weight_hh_l1": np.random.randn(4 * h, h).astype(np.float32) * 0.01,
        "lstm.bias_ih_l1": np.zeros((4 * h,), dtype=np.float32),
        "lstm.bias_hh_l1": np.zeros((4 * h,), dtype=np.float32),
        "head_price_delta.weight": np.random.randn(1, h).astype(np.float32) * 0.01,
        "head_price_delta.bias": np.zeros((1,), dtype=np.float32),
        "head_reversion.weight": np.random.randn(1, h).astype(np.float32) * 0.01,
        "head_reversion.bias": np.zeros((1,), dtype=np.float32),
        "head_outcome.weight": np.random.randn(3, h).astype(np.float32) * 0.01,
        "head_outcome.bias": np.zeros((3,), dtype=np.float32),
        "head_inefficiency.weight": np.random.randn(1, h).astype(np.float32) * 0.01,
        "head_inefficiency.bias": np.zeros((1,), dtype=np.float32),
    }
    np.save(str(weights_path), w)
    console.print(f"[dim]Dummy weights generated at {weights_path}[/dim]")
