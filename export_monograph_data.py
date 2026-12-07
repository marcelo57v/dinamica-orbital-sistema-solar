"""
export_monograph_data.py
------------------------
Ferramenta unificada (sem interface gráfica principal) para execução em lote da
simulação orbital de N-corpos (RKF45 próprio no referencial heliocêntrico),
gerenciamento controlado de arquivos CSV e geração completa das figuras e
métricas quantitativas do TCC.

Recursos (versão completa, sem dependência de pandas):
  - Menu principal interativo: simular/exportar CSV, carregar CSV existente ou
    executar o fluxo completo.
  - Exportação controlada para 'saidas_csv/' com definição de duração (anos),
    número de amostras, nome personalizado e proteção contra sobrescrita.
  - Importação cronológica segura listando CSVs de 'saidas_csv/' e da raiz
    (mais recente primeiro), com leitura e validação via csv + NumPy.
  - Conjunto completo de figuras em 450 DPI em 'figuras/<nome_do_csv>/',
    com dados 100% reais, espessura de linha adaptativa e grades 2x2 separadas
    para Planetas Internos e Externos:
      [1] Precessão do Periélio — Individual com eixo duplo (estilo Código 3)
      [2] Precessão do Periélio — Grades 2x2 (Internos e Externos)
      [3] Validação Numérica — Conservação de Energia (E) e Momento Angular (Hz)
      [4] Desvio Radial Delta_r(t) em km (grades 2x2 Internos/Externos e/ou individual)
      [5] Desvio Angular Delta_phi(t) em arcsec (grades 2x2 Internos/Externos e/ou individual)
      [6] Trajetórias Orbitais 2D Estáticas (Sistema Interno e Completo)
      [7] Pacote completo do TCC (todas as figuras + destaque de Mercúrio + TXT)
      [8] Exportação isolada do relatório 'resumo_metricas.txt'
"""

from __future__ import annotations

import csv
import os
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Optional

# Oculta a mensagem inicial do pygame (importado indiretamente via graphics_engine)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "hide"

import numpy as np

from graphics_engine import EngineConfig
from physics_engine import PhysicsEngine, _G, _PLANET_DATA, _SUN_MASS


# ---------------------------------------------------------------------------
# Constantes de conversão, diretórios e parâmetros padrão
# ---------------------------------------------------------------------------
AU_KM: float = 149597870.7                 # 1 UA em km
RAD_TO_ARCSEC: float = 206264.80624709636  # 1 radiano em segundos de arco
DAYS_PER_YEAR: float = 365.25              # Ano juliano em dias
FIGURE_DPI: int = 450                      # Alta nitidez para linhas finas no TCC

DEFAULT_YEARS: float = 20.0
DEFAULT_SAMPLES: int = 2000

CSV_OUTPUT_DIR = Path("saidas_csv")
FIGURES_BASE_DIR = Path("figuras")

# Mapeamento dos rótulos internos do motor para os nomes de coluna do CSV
LABEL_TO_CSV_NAME: dict[str, str] = {
    "Mercury": "Mercurio",
    "Venus":   "Venus",
    "Earth":   "Terra",
    "Mars":    "Marte",
    "Jupiter": "Jupiter",
    "Saturn":  "Saturno",
    "Uranus":  "Urano",
    "Neptune": "Netuno",
}

# Rótulos com acentuação correta para exibição nos títulos dos gráficos e tabelas
CSV_NAME_TO_DISPLAY: dict[str, str] = {
    "Mercurio": "Mercúrio",
    "Venus":    "Vênus",
    "Terra":    "Terra",
    "Marte":    "Marte",
    "Jupiter":  "Júpiter",
    "Saturno":  "Saturno",
    "Urano":    "Urano",
    "Netuno":   "Netuno",
}

# Períodos orbitais siderais (anos julianos) usados apenas para calibrar a
# espessura visual da linha conforme a densidade de ciclos na janela plotada
PLANET_ORBITAL_PERIODS_YEARS: dict[str, float] = {
    "Mercurio": 0.2408467,
    "Venus":    0.61519726,
    "Terra":    1.0000174,
    "Marte":    1.8808476,
    "Jupiter":  11.862615,
    "Saturno":  29.447498,
    "Urano":    84.016846,
    "Netuno":   164.79132,
}

PLANET_CSV_NAMES: tuple[str, ...] = tuple(LABEL_TO_CSV_NAME.values())
INNER_PLANET_NAMES: tuple[str, ...] = ("Mercurio", "Venus", "Terra", "Marte")
OUTER_PLANET_NAMES: tuple[str, ...] = ("Jupiter", "Saturno", "Urano", "Netuno")

# Massas planetárias sincronizadas diretamente com physics_engine._PLANET_DATA
PLANET_MASSES: dict[str, float] = {
    LABEL_TO_CSV_NAME[entry[0]]: float(entry[8])
    for entry in _PLANET_DATA
}


# ---------------------------------------------------------------------------
# Utilitários de entrada interativa no terminal
# ---------------------------------------------------------------------------
def _normalize_text(text: str) -> str:
    """Remove acentos e converte para minúsculas para facilitar comparações."""
    decomposed = unicodedata.normalize("NFD", text.strip().lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def prompt_float(message: str, default: float, min_value: float = 1e-6) -> float:
    """Solicita um número real positivo com valor padrão ao pressionar Enter."""
    while True:
        raw = input(f"{message} [{default:g}]: ").strip().replace(",", ".")
        if not raw:
            return default
        try:
            value = float(raw)
            if value < min_value:
                print(f"  Valor inválido: informe um número >= {min_value:g}.")
                continue
            return value
        except ValueError:
            print("  Entrada inválida: digite um número válido.")


def prompt_int(message: str, default: int, min_value: int = 2) -> int:
    """Solicita um número inteiro com valor padrão ao pressionar Enter."""
    while True:
        raw = input(f"{message} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
            if value < min_value:
                print(f"  Valor inválido: informe um inteiro >= {min_value}.")
                continue
            return value
        except ValueError:
            print("  Entrada inválida: digite um número inteiro.")


def prompt_yes_no(message: str, default: bool = False) -> bool:
    """Solicita confirmação sim/não no terminal."""
    suffix = "[S/n]" if default else "[s/N]"
    while True:
        raw = input(f"{message} {suffix}: ").strip().lower()
        if not raw:
            return default
        if raw in ("s", "sim", "y", "yes"):
            return True
        if raw in ("n", "nao", "não", "no"):
            return False
        print("  Responda com 's' ou 'n'.")


def prompt_export_csv_path(years: float) -> Path:
    """
    Solicita o nome do arquivo CSV de saída dentro de 'saidas_csv/',
    garantindo extensão '.csv' e protegendo contra sobrescrita acidental.
    """
    CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    years_tag = f"{years:g}".replace(".", "p")
    default_stem = f"sim_{years_tag}a_{timestamp}"

    while True:
        raw = input(
            f"Nome do arquivo CSV (salvo em '{CSV_OUTPUT_DIR}/') [{default_stem}]: "
        ).strip()
        name = raw if raw else default_stem

        # Remove barras acidentais para manter o arquivo dentro de saidas_csv/
        clean_name = Path(name).name
        if not clean_name.lower().endswith(".csv"):
            clean_name += ".csv"

        target_path = CSV_OUTPUT_DIR / clean_name

        if target_path.exists():
            print(f"  Aviso: o arquivo '{target_path}' já existe.")
            if prompt_yes_no("  Deseja sobrescrever esse arquivo?", default=False):
                return target_path
            print("  Escolha outro nome para preservar o arquivo anterior.")
            continue

        return target_path


def prompt_figures_dir(csv_path: Path) -> Path:
    """
    Solicita a pasta onde os gráficos PNG e o resumo serão salvos, sugerindo
    por padrão 'figuras/<nome_do_csv>/'.
    """
    default_dir = FIGURES_BASE_DIR / csv_path.stem
    raw = input(f"Pasta de saída das figuras [{default_dir}]: ").strip().strip('"')
    target_dir = Path(raw) if raw else default_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def prompt_planet_selection(available_planets: list[str]) -> Optional[list[str]]:
    """
    Permite selecionar um planeta por nome (com ou sem acento), por número
    ou escolher 'todos' para gerar todos os gráficos individuais.
    """
    print("\nPlanetas disponíveis:")
    for idx, p in enumerate(available_planets, start=1):
        print(f"  [{idx}] {CSV_NAME_TO_DISPLAY.get(p, p)}")
    print("  [todos] Gerar um gráfico individual para cada planeta")
    print("  [0]     Cancelar")

    lookup = {_normalize_text(p): p for p in available_planets}
    for p in available_planets:
        lookup[_normalize_text(CSV_NAME_TO_DISPLAY.get(p, p))] = p

    while True:
        raw = input("Digite o nome/número do planeta (ou 'todos'): ").strip()
        if not raw or raw == "0":
            return None

        norm = _normalize_text(raw)
        if norm in ("todos", "all"):
            return list(available_planets)

        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(available_planets):
                return [available_planets[idx - 1]]

        if norm in lookup:
            return [lookup[norm]]

        print("  Planeta inválido. Tente novamente (ex: Mercurio, 1 ou todos).")


def prompt_grid_or_individual(title: str) -> str:
    """
    Submenu reutilizável para escolher entre grades 2x2 separadas (Internos e
    Externos), gráfico individual ou ambos.
    """
    print(f"\n--- {title} ---")
    print("  [1] Grades 2x2 separadas (Planetas Internos + Planetas Externos)")
    print("  [2] Planeta individual (ou todos em arquivos separados)")
    print("  [3] Ambos (grades 2x2 + escolha individual)")
    print("  [0] Cancelar")

    while True:
        raw = input("Escolha o formato: ").strip()
        if raw in ("0", "1", "2", "3"):
            return raw
        print("  Opção inválida. Digite 0, 1, 2 ou 3.")


# ---------------------------------------------------------------------------
# Simulação em lote e exportação para CSV
# ---------------------------------------------------------------------------
def run_batch_export(
    years: float,
    num_samples: int,
    output_path: Path,
) -> dict[str, np.ndarray]:
    """
    Executa a simulação heliocêntrica com o integrador RKF45 próprio e
    exporta a série temporal completa para o caminho `output_path`.
    """
    engine = PhysicsEngine(EngineConfig())
    t_end_days = years * DAYS_PER_YEAR
    t_eval = np.linspace(0.0, t_end_days, num_samples)

    planet_names = [LABEL_TO_CSV_NAME[body.label] for body in engine.bodies]
    n_planets = len(planet_names)

    # Pré-alocação das séries temporais
    err_e_arr = np.zeros(num_samples, dtype=np.float64)
    err_hz_arr = np.zeros(num_samples, dtype=np.float64)

    x_nb = np.zeros((n_planets, num_samples), dtype=np.float64)
    y_nb = np.zeros((n_planets, num_samples), dtype=np.float64)
    vx_nb = np.zeros((n_planets, num_samples), dtype=np.float64)
    vy_nb = np.zeros((n_planets, num_samples), dtype=np.float64)

    x_an = np.zeros((n_planets, num_samples), dtype=np.float64)
    y_an = np.zeros((n_planets, num_samples), dtype=np.float64)

    total_substeps = 0
    total_rejections = 0

    print(
        f"\nExecutando simulação RKF45 própria ({years:g} anos = {t_end_days:.2f} dias, "
        f"{num_samples} amostras, rtol={engine.rtol:.0e}, atol={engine.atol:.0e})..."
    )
    t_wall_start = time.perf_counter()

    for idx, t_target in enumerate(t_eval):
        if idx > 0:
            # Usa a diferença exata até t_target para evitar deriva acumulada em sim_time
            dt = float(t_target - engine.sim_time)
            engine.step(dt)
            total_substeps += engine.last_substeps
            total_rejections += engine.last_rejections

        err_e, err_hz = engine.compute_conservation_errors()
        err_e_arr[idx] = err_e
        err_hz_arr[idx] = err_hz

        for p_idx, body in enumerate(engine.bodies):
            px, py = body.position
            vx, vy = body.velocity
            ux, uy = body.unperturbed_position

            x_nb[p_idx, idx] = px
            y_nb[p_idx, idx] = py
            vx_nb[p_idx, idx] = vx
            vy_nb[p_idx, idx] = vy
            x_an[p_idx, idx] = ux
            y_an[p_idx, idx] = uy

    elapsed = time.perf_counter() - t_wall_start

    # Montagem do dicionário de colunas (mesmo esquema do script de referência)
    zeros = np.zeros(num_samples, dtype=np.float64)
    data: dict[str, np.ndarray] = {
        "tempo_dias": t_eval,
        "tempo_anos": t_eval / DAYS_PER_YEAR,
        "erro_rel_energia": err_e_arr,
        "erro_rel_momento_angular": err_hz_arr,
        # No referencial heliocêntrico, o Sol permanece fixo na origem (0, 0)
        "x_Nbody_Sol": zeros,
        "y_Nbody_Sol": zeros,
        "vx_Nbody_Sol": zeros,
        "vy_Nbody_Sol": zeros,
        "r_Nbody_Sol": zeros,
        "phi_Nbody_Sol": zeros,
    }

    print(f"\nSimulação concluída em {elapsed:.2f} s.")
    print(f"Sub-passos aceitos: {total_substeps} | Rejeições: {total_rejections}")
    print(f"Erro relativo máx. da Energia:         {np.max(err_e_arr):.3e}")
    print(f"Erro relativo máx. do Momento Angular: {np.max(err_hz_arr):.3e}")
    print(f"\nDesvios máximos (N-corpos vs. 2-corpos) em {years:g} anos:")

    for p_idx, name in enumerate(planet_names):
        r_nb_arr = np.hypot(x_nb[p_idx], y_nb[p_idx])
        phi_nb_arr = np.arctan2(y_nb[p_idx], x_nb[p_idx])

        r_an_arr = np.hypot(x_an[p_idx], y_an[p_idx])
        phi_an_arr = np.arctan2(y_an[p_idx], x_an[p_idx])

        # Diferença angular contínua iniciando em 0.0 (imune ao corte +-pi)
        dphi_wrapped = np.arctan2(
            np.sin(phi_nb_arr - phi_an_arr),
            np.cos(phi_nb_arr - phi_an_arr),
        )
        dphi_arr = np.unwrap(dphi_wrapped)

        delta_r_km = (r_nb_arr - r_an_arr) * AU_KM
        delta_phi_arcsec = dphi_arr * RAD_TO_ARCSEC

        data[f"x_Nbody_{name}"] = x_nb[p_idx]
        data[f"y_Nbody_{name}"] = y_nb[p_idx]
        data[f"vx_Nbody_{name}"] = vx_nb[p_idx]
        data[f"vy_Nbody_{name}"] = vy_nb[p_idx]
        data[f"r_Nbody_{name}"] = r_nb_arr
        data[f"phi_Nbody_{name}"] = phi_nb_arr

        data[f"x_Analitico_{name}"] = x_an[p_idx]
        data[f"y_Analitico_{name}"] = y_an[p_idx]
        data[f"r_Analitico_{name}"] = r_an_arr
        data[f"phi_Analitico_{name}"] = phi_an_arr

        data[f"delta_r_{name}_km"] = delta_r_km
        data[f"delta_phi_{name}_arcsec"] = delta_phi_arcsec

        print(
            f"  {name:<9s} | máx |delta_r| = {np.max(np.abs(delta_r_km)):12,.1f} km "
            f"| máx |delta_phi| = {np.max(np.abs(delta_phi_arcsec)):10,.2f} arcsec"
        )

    # Gravação direta em CSV usando apenas a biblioteca padrão do Python
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = list(data.keys())
    columns = [data[h] for h in headers]

    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        for row_idx in range(num_samples):
            writer.writerow([col[row_idx] for col in columns])

    print(
        f"\nArquivo '{output_path}' salvo com sucesso "
        f"({num_samples} linhas, {len(headers)} colunas)."
    )
    return data


# ---------------------------------------------------------------------------
# Descoberta, seleção e leitura validada de CSVs existentes (sem pandas)
# ---------------------------------------------------------------------------
def discover_csv_files() -> list[Path]:
    """
    Lista arquivos .csv encontrados em 'saidas_csv/' e na raiz do projeto,
    ordenados do mais recente para o mais antigo pela data de modificação.
    """
    candidates: list[Path] = []
    seen: set[Path] = set()

    for directory in (CSV_OUTPUT_DIR, Path(".")):
        if not directory.exists():
            continue
        for path in directory.glob("*.csv"):
            resolved = path.resolve()
            if path.is_file() and resolved not in seen:
                seen.add(resolved)
                candidates.append(path)

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates


def select_csv_file() -> Optional[Path]:
    """
    Exibe lista numerada cronológica dos CSVs disponíveis e permite ao
    usuário escolher um deles ou informar um caminho manualmente.
    """
    files = discover_csv_files()

    print("\n--- Seleção de arquivo CSV ---")
    if files:
        print("Arquivos encontrados (mais recente primeiro):")
        for idx, path in enumerate(files, start=1):
            stat = path.stat()
            mod_time = datetime.fromtimestamp(stat.st_mtime).strftime("%d/%m/%Y %H:%M:%S")
            size_kb = stat.st_size / 1024.0
            print(f"  [{idx}] {str(path):<45s} ({mod_time} | {size_kb:7.1f} KB)")
    else:
        print("Nenhum arquivo .csv encontrado em 'saidas_csv/' ou na pasta atual.")

    manual_opt = len(files) + 1
    print(f"  [{manual_opt}] Informar outro caminho manualmente")
    print("  [0] Voltar ao menu principal")

    while True:
        raw = input("\nEscolha o arquivo desejado: ").strip()
        if raw == "0":
            return None

        if raw.isdigit():
            choice = int(raw)
            if 1 <= choice <= len(files):
                return files[choice - 1]
            if choice == manual_opt:
                manual_raw = input("Digite o caminho do arquivo CSV: ").strip().strip('"')
                if not manual_raw:
                    continue
                manual_path = Path(manual_raw)
                if manual_path.is_file():
                    return manual_path
                print(f"  Erro: arquivo não encontrado em '{manual_path}'.")
                continue

        print(f"  Opção inválida. Digite um número entre 0 e {manual_opt}.")


def load_simulation_csv(csv_path: Path) -> dict[str, np.ndarray]:
    """
    Lê um arquivo CSV de simulação usando apenas csv + NumPy e valida a
    presença das colunas mínimas necessárias para análise e gráficos.
    """
    with open(csv_path, "r", newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        headers = next(reader, None)
        if not headers:
            raise ValueError(f"O arquivo '{csv_path}' está vazio ou sem cabeçalho.")

        columns_raw: list[list[float]] = [[] for _ in headers]
        for row_num, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(
                    f"Linha {row_num} de '{csv_path}' possui {len(row)} colunas "
                    f"(esperado: {len(headers)})."
                )
            for col_idx, cell in enumerate(row):
                columns_raw[col_idx].append(float(cell))

    if not columns_raw[0]:
        raise ValueError(f"O arquivo '{csv_path}' não contém linhas de dados.")

    data = {
        header: np.array(values, dtype=np.float64)
        for header, values in zip(headers, columns_raw)
    }

    required_base = ("tempo_dias", "tempo_anos")
    missing_base = [col for col in required_base if col not in data]
    if missing_base:
        raise ValueError(f"Colunas obrigatórias ausentes no CSV: {', '.join(missing_base)}")

    return data


def get_available_planets(data: dict[str, np.ndarray]) -> list[str]:
    """Retorna os nomes dos planetas com posições N-corpos presentes no CSV."""
    return [
        p for p in PLANET_CSV_NAMES
        if f"x_Nbody_{p}" in data and f"y_Nbody_{p}" in data
    ]


def get_planet_groups(planets: list[str]) -> list[tuple[str, str, list[str]]]:
    """
    Divide os planetas disponíveis nos dois grupos padronizados para grades 2x2:
      - Planetas Internos (Rochosos): Mercúrio, Vênus, Terra, Marte
      - Planetas Externos (Gigantes): Júpiter, Saturno, Urano, Netuno
    """
    groups: list[tuple[str, str, list[str]]] = []
    inner = [p for p in INNER_PLANET_NAMES if p in planets]
    outer = [p for p in OUTER_PLANET_NAMES if p in planets]
    if inner:
        groups.append(("internos", "Planetas Internos (Rochosos)", inner))
    if outer:
        groups.append(("externos", "Planetas Externos (Gigantes)", outer))
    return groups


def print_csv_summary(csv_path: Path, data: dict[str, np.ndarray]) -> None:
    """Imprime um resumo de validação dos dados carregados do CSV."""
    n_rows = len(data["tempo_dias"])
    n_cols = len(data)
    t_start_yr = float(data["tempo_anos"][0])
    t_end_yr = float(data["tempo_anos"][-1])

    detected_planets = get_available_planets(data)
    has_velocities = all(
        f"vx_Nbody_{p}" in data and f"vy_Nbody_{p}" in data
        for p in detected_planets
    )
    has_analytical = all(
        f"x_Analitico_{p}" in data and f"y_Analitico_{p}" in data
        for p in detected_planets
    )
    has_conservation = (
        "erro_rel_energia" in data and "erro_rel_momento_angular" in data
    )

    print("\n" + "=" * 68)
    print(f"CSV CARREGADO E VALIDADO: {csv_path}")
    print("=" * 68)
    print(f"Amostras / Colunas : {n_rows} linhas x {n_cols} colunas")
    print(f"Intervalo simulado : {t_start_yr:.2f} a {t_end_yr:.2f} anos ({data['tempo_dias'][-1]:.2f} dias)")
    print(f"Planetas presentes : {', '.join(detected_planets)} ({len(detected_planets)}/8)")
    print(f"Velocidades (vx,vy): {'Sim (pronto para precessão)' if has_velocities else 'Não'}")
    print(f"Dados analíticos   : {'Sim' if has_analytical else 'Não'}")
    if has_conservation:
        print(f"Erro máx. Energia  : {np.max(data['erro_rel_energia']):.3e}")
        print(f"Erro máx. Mom. Ang.: {np.max(data['erro_rel_momento_angular']):.3e}")
    print("=" * 68)


# ---------------------------------------------------------------------------
# Utilitários de análise física e formatação de gráficos (matplotlib)
# ---------------------------------------------------------------------------
def _import_matplotlib():
    """Importa matplotlib.pyplot e ticker sob demanda para manter a exportação leve."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker
        return plt, ticker
    except Exception as exc:
        print(f"\nErro ao importar matplotlib: {exc}")
        return None, None


def _apply_clean_scientific_yaxis(ax, ticker) -> None:
    """
    Aplica notação científica limpa (ex.: x10^4, x10^6) no eixo Y quando os
    valores são muito grandes ou muito pequenos, evitando sobreposição de rótulos.
    """
    formatter = ticker.ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-3, 4))
    ax.yaxis.set_major_formatter(formatter)


def _finalize_figure(plt, fig, output_path: Path, show_plots: bool) -> None:
    """Salva a figura em alta resolução (450 DPI) e exibe na tela se solicitado."""
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  [PNG salvo] {output_path}")
    if show_plots:
        plt.show()
    plt.close(fig)


def get_adaptive_linewidth(
    t_anos: np.ndarray,
    planet_name: str,
    base_lw: float = 1.5,
    min_lw: float = 0.35,
    is_individual: bool = False,
) -> float:
    """
    Retorna a espessura visual da linha (em pontos) adaptada à quantidade de
    órbitas completas do planeta na janela simulada, preservando nitidez sem
    fundir ciclos adjacentes nos planetas internos em janelas longas.
    """
    duration = float(t_anos[-1] - t_anos[0])
    period = PLANET_ORBITAL_PERIODS_YEARS.get(planet_name)
    if duration <= 0.0 or not period:
        return base_lw

    cycles = duration / period
    if cycles >= 250.0:
        lw = 0.35
    elif cycles >= 120.0:
        lw = 0.45
    elif cycles >= 60.0:
        lw = 0.55
    elif cycles >= 25.0:
        lw = 0.75
    elif cycles >= 12.0:
        lw = 1.05
    else:
        lw = base_lw

    if is_individual:
        lw = min(base_lw, lw * 1.25)

    return max(min_lw, lw)


def get_radial_deviation_km(data: dict[str, np.ndarray], planet_name: str) -> np.ndarray:
    """
    Obtém a série temporal do desvio radial Delta_r(t) = r_Nbody - r_Analitico (km).
    Caso a coluna pré-calculada não exista, reconstrói a partir das posições.
    """
    col = f"delta_r_{planet_name}_km"
    if col in data:
        return data[col]

    required = (
        f"x_Nbody_{planet_name}",
        f"y_Nbody_{planet_name}",
        f"x_Analitico_{planet_name}",
        f"y_Analitico_{planet_name}",
    )
    missing = [c for c in required if c not in data]
    if missing:
        raise KeyError(
            f"Colunas ausentes para calcular Delta_r de {planet_name}: {', '.join(missing)}"
        )

    r_nb = np.hypot(data[f"x_Nbody_{planet_name}"], data[f"y_Nbody_{planet_name}"])
    r_an = np.hypot(data[f"x_Analitico_{planet_name}"], data[f"y_Analitico_{planet_name}"])
    return (r_nb - r_an) * AU_KM


def get_angular_deviation_arcsec(data: dict[str, np.ndarray], planet_name: str) -> np.ndarray:
    """
    Obtém a série temporal do desvio angular contínuo Delta_phi(t) em arcsegundos.
    Caso a coluna pré-calculada não exista, reconstrói a partir das posições.
    """
    col = f"delta_phi_{planet_name}_arcsec"
    if col in data:
        return data[col]

    required = (
        f"x_Nbody_{planet_name}",
        f"y_Nbody_{planet_name}",
        f"x_Analitico_{planet_name}",
        f"y_Analitico_{planet_name}",
    )
    missing = [c for c in required if c not in data]
    if missing:
        raise KeyError(
            f"Colunas ausentes para calcular Delta_phi de {planet_name}: {', '.join(missing)}"
        )

    phi_nb = np.arctan2(data[f"y_Nbody_{planet_name}"], data[f"x_Nbody_{planet_name}"])
    phi_an = np.arctan2(data[f"y_Analitico_{planet_name}"], data[f"x_Analitico_{planet_name}"])
    dphi_wrapped = np.arctan2(np.sin(phi_nb - phi_an), np.cos(phi_nb - phi_an))
    return np.unwrap(dphi_wrapped) * RAD_TO_ARCSEC


def compute_perihelion_precession(
    data: dict[str, np.ndarray],
    planet_name: str,
) -> dict[str, object]:
    """
    Calcula o vetor de excentricidade osculador e(t) (Eq. 2.44 do TCC) e a
    precessão acumulada da linha de abside Delta_varpi(t) = varpi(t) - varpi(0)
    a partir das posições e velocidades heliocêntricas N-corpos do CSV:

        e(t) = ( (v^2 - mu/r) * r - (r . v) * v ) / mu
    """
    required_cols = (
        f"x_Nbody_{planet_name}",
        f"y_Nbody_{planet_name}",
        f"vx_Nbody_{planet_name}",
        f"vy_Nbody_{planet_name}",
    )
    missing = [col for col in required_cols if col not in data]
    if missing:
        raise KeyError(
            f"Colunas ausentes para precessão de {planet_name}: {', '.join(missing)}"
        )

    t_anos = data["tempo_anos"]
    x = data[f"x_Nbody_{planet_name}"]
    y = data[f"y_Nbody_{planet_name}"]
    vx = data[f"vx_Nbody_{planet_name}"]
    vy = data[f"vy_Nbody_{planet_name}"]

    mu_p = _G * (_SUN_MASS + PLANET_MASSES[planet_name])

    r_mag = np.sqrt(x**2 + y**2)
    v_sq = vx**2 + vy**2
    r_dot_v = x * vx + y * vy

    ex = ((v_sq - mu_p / r_mag) * x - r_dot_v * vx) / mu_p
    ey = ((v_sq - mu_p / r_mag) * y - r_dot_v * vy) / mu_p

    # Longitude do periélio contínua varpi(t)
    varpi = np.unwrap(np.arctan2(ey, ex))
    delta_varpi_arcsec = (varpi - varpi[0]) * RAD_TO_ARCSEC
    delta_varpi_deg = delta_varpi_arcsec / 3600.0

    duration_years = float(t_anos[-1] - t_anos[0])
    prec_total_arcsec = float(delta_varpi_arcsec[-1])
    prec_total_deg = float(delta_varpi_deg[-1])
    rate_per_century_arcsec = (
        prec_total_arcsec * (100.0 / duration_years) if duration_years > 0.0 else 0.0
    )

    return {
        "planet": planet_name,
        "display_name": CSV_NAME_TO_DISPLAY.get(planet_name, planet_name),
        "t_anos": t_anos,
        "duration_years": duration_years,
        "delta_varpi_arcsec": delta_varpi_arcsec,
        "delta_varpi_deg": delta_varpi_deg,
        "prec_total_arcsec": prec_total_arcsec,
        "prec_total_deg": prec_total_deg,
        "rate_per_century_arcsec": rate_per_century_arcsec,
        "rate_per_century_deg": rate_per_century_arcsec / 3600.0,
    }


# ---------------------------------------------------------------------------
# Gráficos 1 e 2: Precessão do Periélio (Individual e Grades 2x2)
# ---------------------------------------------------------------------------
def plot_precession_individual(
    data: dict[str, np.ndarray],
    planet_names: list[str],
    output_dir: Path,
    show_plots: bool = False,
) -> None:
    """
    Gráfico 1 (estilo Código 3 do professor):
    Precessão acumulada do periélio Delta_varpi(t) para cada planeta escolhido,
    com eixo Y esquerdo em arcsegundos e eixo Y direito sincronizado em graus.
    """
    plt, _ = _import_matplotlib()
    if plt is None:
        return

    for planet_name in planet_names:
        try:
            res = compute_perihelion_precession(data, planet_name)
        except KeyError as exc:
            print(f"\nErro: {exc}")
            return

        display_name = res["display_name"]
        t_anos = res["t_anos"]
        delta_varpi_arcsec = res["delta_varpi_arcsec"]
        duration_years = res["duration_years"]

        lw = get_adaptive_linewidth(
            t_anos,
            planet_name,
            base_lw=1.8,
            min_lw=0.85,
            is_individual=True,
        )

        fig, ax = plt.subplots(figsize=(10.0, 5.2))
        ax.plot(
            t_anos,
            delta_varpi_arcsec,
            color="darkgreen",
            linewidth=lw,
            alpha=0.95,
            label=r"Precessão Efetiva $\Delta\varpi(t)$",
        )
        ax.set_title(
            rf"Precessão Real do Periélio: {display_name} ($\mathbf{{e}}$ Osculador RKF45)",
            fontweight="bold",
            fontsize=12,
        )
        ax.set_xlabel("Tempo (anos)", fontweight="bold")
        ax.set_ylabel(
            r"Precessão do Periélio $\Delta\varpi$ (arcsegundos)",
            color="darkgreen",
            fontweight="bold",
        )
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best")

        # Eixo secundário em graus exatamente sincronizado aos limites do eixo esquerdo
        ax_deg = ax.twinx()
        y_min, y_max = ax.get_ylim()
        ax_deg.set_ylim(y_min / 3600.0, y_max / 3600.0)
        ax_deg.set_ylabel(r"Precessão $\Delta\varpi$ (graus)", color="forestgreen")

        fig.tight_layout()
        out_path = output_dir / f"precessao_individual_{planet_name.lower()}.png"
        _finalize_figure(plt, fig, out_path, show_plots=show_plots)

        # Resumo numérico no terminal (formato do Código 3 adaptado à duração real)
        print("=" * 64)
        print(f"RESULTADOS DA PRECESSÃO DO PERIÉLIO - {display_name.upper()}")
        print("=" * 64)
        print(
            f"Precessão acumulada em {duration_years:g} anos: "
            f"{res['prec_total_arcsec']:10.2f} arcsegundos ({res['prec_total_deg']:.4f}°)"
        )
        print(
            f"Taxa estimada por século:         "
            f"{res['rate_per_century_arcsec']:10.1f} arcsec/século "
            f"({res['rate_per_century_deg']:.4f}°/século)"
        )
        print("=" * 64)


def plot_precession_grid_all(
    data: dict[str, np.ndarray],
    output_dir: Path,
    show_plots: bool = False,
) -> None:
    """
    Gráfico 2 (padronizado em duas figuras 2x2):
    Precessão da linha de abside Delta_varpi(t) separada em Planetas Internos
    (2x2) e Planetas Externos (2x2), com tabela comparativa completa no terminal.
    """
    plt, ticker = _import_matplotlib()
    if plt is None:
        return

    planets = get_available_planets(data)
    if not planets:
        print("\nErro: nenhum planeta encontrado no CSV.")
        return

    summary_rows: list[dict[str, object]] = []
    duration_years = float(data["tempo_anos"][-1] - data["tempo_anos"][0])

    for group_key, group_label, group_planets in get_planet_groups(planets):
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
        axes_flat = axes.flatten()

        for idx, planet_name in enumerate(group_planets[:4]):
            try:
                res = compute_perihelion_precession(data, planet_name)
            except KeyError as exc:
                plt.close(fig)
                print(f"\nErro: {exc}")
                return

            summary_rows.append(res)

            # Na precessão, piso de 0.70 pt mantém Mercúrio nítido e desafoga Vênus/Terra/Marte
            lw = get_adaptive_linewidth(
                res["t_anos"],
                planet_name,
                base_lw=1.5,
                min_lw=0.70,
                is_individual=False,
            )

            ax = axes_flat[idx]
            ax.plot(
                res["t_anos"],
                res["delta_varpi_arcsec"],
                color="darkgreen",
                linewidth=lw,
                alpha=0.95,
            )
            ax.set_title(f"{res['display_name']}", fontweight="bold", fontsize=12)
            ax.set_xlabel("Tempo (anos)", fontsize=10)
            ax.set_ylabel(r"$\Delta\varpi$ (arcsec)", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.35)
            _apply_clean_scientific_yaxis(ax, ticker)

        for idx in range(len(group_planets), len(axes_flat)):
            axes_flat[idx].set_visible(False)

        fig.suptitle(
            rf"Precessão da Linha de Abside $\Delta\varpi(t)$ — {group_label} (Vetor $\mathbf{{e}}$)",
            fontweight="bold",
            fontsize=14,
        )
        fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.95])

        out_path = output_dir / f"precessao_{group_key}_2x2.png"
        _finalize_figure(plt, fig, out_path, show_plots=show_plots)

    col_period = f"PRECESSÃO {duration_years:g} ANOS (arcsec)"
    print("\n" + "=" * 74)
    print(f"{'PLANETA':<12} | {col_period:<27} | {'TAXA POR SÉCULO (arcsec/século)':<30}")
    print("=" * 74)
    for row in summary_rows:
        print(
            f"{row['display_name']:<12} | "
            f"{row['prec_total_arcsec']:>27.2f} | "
            f"{row['rate_per_century_arcsec']:>30.1f}"
        )
    print("=" * 74)


# ---------------------------------------------------------------------------
# Gráfico 3: Validação Numérica — Conservação de E e Hz
# ---------------------------------------------------------------------------
def plot_conservation(
    data: dict[str, np.ndarray],
    output_dir: Path,
    show_plots: bool = False,
) -> None:
    """
    Gráfico 3:
    Dois painéis lado a lado em escala logarítmica exibindo o erro relativo da
    Energia Mecânica Total e do Momento Angular Total ao longo da simulação.
    """
    required = ("erro_rel_energia", "erro_rel_momento_angular")
    missing = [col for col in required if col not in data]
    if missing:
        print(f"\nErro: colunas de conservação ausentes no CSV: {', '.join(missing)}")
        return

    plt, _ = _import_matplotlib()
    if plt is None:
        return

    t_anos = data["tempo_anos"]
    err_e = data["erro_rel_energia"]
    err_hz = data["erro_rel_momento_angular"]

    max_e = float(np.max(err_e))
    max_hz = float(np.max(err_hz))
    final_e = float(err_e[-1])
    final_hz = float(err_hz[-1])

    # Mascara zeros exatos (como t = 0) para plotagem limpa em escala logarítmica
    err_e_pos = np.where(err_e > 0.0, err_e, np.nan)
    err_hz_pos = np.where(err_hz > 0.0, err_hz, np.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Painel esquerdo: Energia Mecânica Total
    if np.any(np.isfinite(err_e_pos)):
        ax1.semilogy(
            t_anos,
            err_e_pos,
            color="navy",
            linewidth=1.5,
            label=rf"Erro relativo (máx.: ${max_e:.2e}$)",
        )
    else:
        ax1.plot(t_anos, err_e, color="navy", linewidth=1.5, label="Erro identicamente nulo")
    ax1.set_title("Conservação da Energia Mecânica Total", fontweight="bold", fontsize=12)
    ax1.set_xlabel("Tempo (anos)", fontweight="bold")
    ax1.set_ylabel(r"$\left|\frac{E(t) - E_0}{E_0}\right|$", fontweight="bold", fontsize=12)
    ax1.grid(True, which="major", linestyle="--", alpha=0.4)
    ax1.grid(True, which="minor", linestyle=":", alpha=0.2)
    ax1.legend(loc="lower right")

    # Painel direito: Momento Angular Total
    if np.any(np.isfinite(err_hz_pos)):
        ax2.semilogy(
            t_anos,
            err_hz_pos,
            color="darkorange",
            linewidth=1.5,
            label=rf"Erro relativo (máx.: ${max_hz:.2e}$)",
        )
    else:
        ax2.plot(t_anos, err_hz, color="darkorange", linewidth=1.5, label="Erro identicamente nulo")
    ax2.set_title("Conservação do Momento Angular Total", fontweight="bold", fontsize=12)
    ax2.set_xlabel("Tempo (anos)", fontweight="bold")
    ax2.set_ylabel(r"$\left|\frac{H_z(t) - H_{z,0}}{H_{z,0}}\right|$", fontweight="bold", fontsize=12)
    ax2.grid(True, which="major", linestyle="--", alpha=0.4)
    ax2.grid(True, which="minor", linestyle=":", alpha=0.2)
    ax2.legend(loc="lower right")

    fig.suptitle(
        "Validação Numérica do Integrador RKF45 — Invariantes Físicas no Referencial Baricêntrico",
        fontweight="bold",
        fontsize=13,
    )
    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.94])

    out_path = output_dir / "validacao_conservacao_energia_momento.png"
    _finalize_figure(plt, fig, out_path, show_plots=show_plots)

    print("=" * 68)
    print("VALIDAÇÃO NUMÉRICA — CONSERVAÇÃO DAS INVARIANTES FÍSICAS")
    print("=" * 68)
    print(f"Energia Mecânica (E)    -> Máximo: {max_e:.3e} | Final: {final_e:.3e}")
    print(f"Momento Angular (Hz)    -> Máximo: {max_hz:.3e} | Final: {final_hz:.3e}")
    print("=" * 68)


# ---------------------------------------------------------------------------
# Gráfico 4: Desvio Radial Delta_r(t) em km (Grades 2x2 + Individual)
# ---------------------------------------------------------------------------
def plot_radial_deviation_grid(
    data: dict[str, np.ndarray],
    output_dir: Path,
    show_plots: bool = False,
) -> None:
    """
    Gráfico 4A (padronizado em duas figuras 2x2):
    Desvio radial Delta_r(t) = r_Nbody - r_Analitico (km) separado em Planetas
    Internos (2x2) e Planetas Externos (2x2), com 100% dos dados reais e linha
    fina adaptativa para máxima nitidez.
    """
    plt, ticker = _import_matplotlib()
    if plt is None:
        return

    planets = get_available_planets(data)
    if not planets:
        print("\nErro: nenhum planeta encontrado no CSV.")
        return

    t_anos = data["tempo_anos"]
    summary_rows: list[tuple[str, float, float]] = []

    for group_key, group_label, group_planets in get_planet_groups(planets):
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
        axes_flat = axes.flatten()

        for idx, planet_name in enumerate(group_planets[:4]):
            try:
                dr_km = get_radial_deviation_km(data, planet_name)
            except KeyError as exc:
                plt.close(fig)
                print(f"\nErro: {exc}")
                return

            display_name = CSV_NAME_TO_DISPLAY.get(planet_name, planet_name)
            max_abs = float(np.max(np.abs(dr_km)))
            final_val = float(dr_km[-1])
            summary_rows.append((display_name, max_abs, final_val))

            lw = get_adaptive_linewidth(
                t_anos,
                planet_name,
                base_lw=1.5,
                min_lw=0.35,
                is_individual=False,
            )

            ax = axes_flat[idx]
            ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9, alpha=0.8)
            ax.plot(t_anos, dr_km, color="royalblue", linewidth=lw, alpha=0.95)
            ax.set_title(display_name, fontweight="bold", fontsize=12)
            ax.set_xlabel("Tempo (anos)", fontsize=10)
            ax.set_ylabel(r"$\Delta r$ (km)", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.35)
            _apply_clean_scientific_yaxis(ax, ticker)

        for idx in range(len(group_planets), len(axes_flat)):
            axes_flat[idx].set_visible(False)

        fig.suptitle(
            rf"Desvio Radial $\Delta r(t) = r_{{\mathrm{{N\text{{-}}corpos}}}} - r_{{\mathrm{{2\text{{-}}corpos}}}}$ — {group_label}",
            fontweight="bold",
            fontsize=14,
        )
        fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.95])

        out_path = output_dir / f"desvio_radial_{group_key}_2x2.png"
        _finalize_figure(plt, fig, out_path, show_plots=show_plots)

    print("\n" + "=" * 72)
    print(f"{'PLANETA':<12} | {'MÁXIMO |Delta r| (km)':>25} | {'FINAL Delta r (km)':>25}")
    print("=" * 72)
    for display_name, max_abs, final_val in summary_rows:
        print(f"{display_name:<12} | {max_abs:>25,.1f} | {final_val:>+25,.1f}")
    print("=" * 72)


def plot_radial_deviation_individual(
    data: dict[str, np.ndarray],
    planet_names: list[str],
    output_dir: Path,
    show_plots: bool = False,
) -> None:
    """
    Gráfico 4B:
    Desvio radial Delta_r(t) em km para cada planeta escolhido, com dados
    reais e espessura adaptativa nítida.
    """
    plt, ticker = _import_matplotlib()
    if plt is None:
        return

    t_anos = data["tempo_anos"]

    for planet_name in planet_names:
        try:
            dr_km = get_radial_deviation_km(data, planet_name)
        except KeyError as exc:
            print(f"\nErro: {exc}")
            return

        display_name = CSV_NAME_TO_DISPLAY.get(planet_name, planet_name)
        max_abs = float(np.max(np.abs(dr_km)))
        lw = get_adaptive_linewidth(
            t_anos,
            planet_name,
            base_lw=1.8,
            min_lw=0.45,
            is_individual=True,
        )

        fig, ax = plt.subplots(figsize=(10.0, 5.2))
        ax.axhline(
            0.0,
            color="crimson",
            linestyle="--",
            linewidth=1.1,
            alpha=0.7,
            label="Modelo 2-corpos (referência)",
        )
        ax.plot(
            t_anos,
            dr_km,
            color="royalblue",
            linewidth=lw,
            alpha=0.95,
            label=rf"$\Delta r(t)$ (máx. $|\Delta r|$: {max_abs:,.1f} km)",
        )
        ax.set_title(
            rf"Desvio Radial $\Delta r(t)$: {display_name} (N-corpos vs. 2-corpos)",
            fontweight="bold",
            fontsize=12,
        )
        ax.set_xlabel("Tempo (anos)", fontweight="bold")
        ax.set_ylabel(r"Desvio Radial $\Delta r$ (km)", color="royalblue", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best")
        _apply_clean_scientific_yaxis(ax, ticker)

        fig.tight_layout()
        out_path = output_dir / f"desvio_radial_individual_{planet_name.lower()}.png"
        _finalize_figure(plt, fig, out_path, show_plots=show_plots)


# ---------------------------------------------------------------------------
# Gráfico 5: Desvio Angular Delta_phi(t) em arcsec (Grades 2x2 + Individual)
# ---------------------------------------------------------------------------
def plot_angular_deviation_grid(
    data: dict[str, np.ndarray],
    output_dir: Path,
    show_plots: bool = False,
) -> None:
    """
    Gráfico 5A (padronizado em duas figuras 2x2):
    Desvio angular contínuo Delta_phi(t) em arcsegundos separado em Planetas
    Internos (2x2) e Planetas Externos (2x2), com 100% dos dados reais e linha
    fina adaptativa para máxima nitidez.
    """
    plt, ticker = _import_matplotlib()
    if plt is None:
        return

    planets = get_available_planets(data)
    if not planets:
        print("\nErro: nenhum planeta encontrado no CSV.")
        return

    t_anos = data["tempo_anos"]
    summary_rows: list[tuple[str, float, float]] = []

    for group_key, group_label, group_planets in get_planet_groups(planets):
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
        axes_flat = axes.flatten()

        for idx, planet_name in enumerate(group_planets[:4]):
            try:
                dphi_arcsec = get_angular_deviation_arcsec(data, planet_name)
            except KeyError as exc:
                plt.close(fig)
                print(f"\nErro: {exc}")
                return

            display_name = CSV_NAME_TO_DISPLAY.get(planet_name, planet_name)
            max_abs = float(np.max(np.abs(dphi_arcsec)))
            final_val = float(dphi_arcsec[-1])
            summary_rows.append((display_name, max_abs, final_val))

            lw = get_adaptive_linewidth(
                t_anos,
                planet_name,
                base_lw=1.5,
                min_lw=0.35,
                is_individual=False,
            )

            ax = axes_flat[idx]
            ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9, alpha=0.8)
            ax.plot(t_anos, dphi_arcsec, color="purple", linewidth=lw, alpha=0.95)
            ax.set_title(display_name, fontweight="bold", fontsize=12)
            ax.set_xlabel("Tempo (anos)", fontsize=10)
            ax.set_ylabel(r"$\Delta\phi$ (arcsec)", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.35)
            _apply_clean_scientific_yaxis(ax, ticker)

        for idx in range(len(group_planets), len(axes_flat)):
            axes_flat[idx].set_visible(False)

        fig.suptitle(
            rf"Desvio Angular $\Delta\phi(t) = \phi_{{\mathrm{{N\text{{-}}corpos}}}} - \phi_{{\mathrm{{2\text{{-}}corpos}}}}$ — {group_label}",
            fontweight="bold",
            fontsize=14,
        )
        fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.95])

        out_path = output_dir / f"desvio_angular_{group_key}_2x2.png"
        _finalize_figure(plt, fig, out_path, show_plots=show_plots)

    print("\n" + "=" * 76)
    print(f"{'PLANETA':<12} | {'MÁXIMO |Delta phi| (arcsec)':>27} | {'FINAL Delta phi (arcsec)':>27}")
    print("=" * 76)
    for display_name, max_abs, final_val in summary_rows:
        print(f"{display_name:<12} | {max_abs:>27,.2f} | {final_val:>+27,.2f}")
    print("=" * 76)


def plot_angular_deviation_individual(
    data: dict[str, np.ndarray],
    planet_names: list[str],
    output_dir: Path,
    show_plots: bool = False,
) -> None:
    """
    Gráfico 5B:
    Desvio angular Delta_phi(t) em arcsegundos para cada planeta escolhido,
    com dados reais e espessura adaptativa nítida.
    """
    plt, ticker = _import_matplotlib()
    if plt is None:
        return

    t_anos = data["tempo_anos"]

    for planet_name in planet_names:
        try:
            dphi_arcsec = get_angular_deviation_arcsec(data, planet_name)
        except KeyError as exc:
            print(f"\nErro: {exc}")
            return

        display_name = CSV_NAME_TO_DISPLAY.get(planet_name, planet_name)
        max_abs = float(np.max(np.abs(dphi_arcsec)))
        lw = get_adaptive_linewidth(
            t_anos,
            planet_name,
            base_lw=1.8,
            min_lw=0.45,
            is_individual=True,
        )

        fig, ax = plt.subplots(figsize=(10.0, 5.2))
        ax.axhline(
            0.0,
            color="crimson",
            linestyle="--",
            linewidth=1.1,
            alpha=0.7,
            label="Modelo 2-corpos (referência)",
        )
        ax.plot(
            t_anos,
            dphi_arcsec,
            color="purple",
            linewidth=lw,
            alpha=0.95,
            label=rf"$\Delta\phi(t)$ (máx. $|\Delta\phi|$: {max_abs:,.2f} arcsec)",
        )
        ax.set_title(
            rf"Desvio Angular $\Delta\phi(t)$: {display_name} (N-corpos vs. 2-corpos)",
            fontweight="bold",
            fontsize=12,
        )
        ax.set_xlabel("Tempo (anos)", fontweight="bold")
        ax.set_ylabel(r"$\Delta\phi$ (arcsegundos)", color="purple", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best")
        _apply_clean_scientific_yaxis(ax, ticker)

        fig.tight_layout()
        out_path = output_dir / f"desvio_angular_individual_{planet_name.lower()}.png"
        _finalize_figure(plt, fig, out_path, show_plots=show_plots)


# ---------------------------------------------------------------------------
# Gráfico 6: Trajetórias Orbitais 2D Estáticas (Interno e Completo)
# ---------------------------------------------------------------------------
def _draw_orbit_panel(
    ax,
    data: dict[str, np.ndarray],
    planet_names: list[str],
    r_limit_min: float,
    title: str,
) -> None:
    """Desenha um painel 2D proporcional (1:1) comparando órbitas N-corpos e 2-corpos."""
    max_r = r_limit_min

    for p in planet_names:
        x_nb = data[f"x_Nbody_{p}"]
        y_nb = data[f"y_Nbody_{p}"]
        max_r = max(max_r, float(np.max(np.hypot(x_nb, y_nb))) * 1.08)

        ax.plot(x_nb, y_nb, color="royalblue", linewidth=1.1, alpha=0.85)
        ax.plot(x_nb[-1], y_nb[-1], "o", color="royalblue", markersize=5.0, zorder=4)

        if f"x_Analitico_{p}" in data and f"y_Analitico_{p}" in data:
            x_an = data[f"x_Analitico_{p}"]
            y_an = data[f"y_Analitico_{p}"]
            max_r = max(max_r, float(np.max(np.hypot(x_an, y_an))) * 1.08)
            ax.plot(x_an, y_an, "--", color="crimson", linewidth=0.95, alpha=0.70)
            ax.plot(x_an[-1], y_an[-1], "o", color="crimson", markersize=3.8, zorder=4)

    # Sol fixo na origem do referencial heliocêntrico
    ax.plot(
        0.0,
        0.0,
        "o",
        color="gold",
        markeredgecolor="darkorange",
        markersize=9.5,
        zorder=5,
        label="Sol",
    )
    # Entradas únicas de legenda para os dois modelos
    ax.plot([], [], color="royalblue", linewidth=1.6, label="N-corpos Perturbado (RKF45)")
    ax.plot([], [], "--", color="crimson", linewidth=1.3, label="2-corpos Analítico (Eq. do Centro)")

    ax.set_xlim(-max_r, max_r)
    ax.set_ylim(-max_r, max_r)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.set_xlabel("x (UA)", fontweight="bold")
    ax.set_ylabel("y (UA)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)


def plot_orbits_2d_static(
    data: dict[str, np.ndarray],
    output_dir: Path,
    show_plots: bool = False,
) -> None:
    """
    Gráfico 6 (equivalente estático do Código 2 do professor):
    Dois painéis lado a lado (Sistema Solar Interno até ~1,8 UA e Sistema Solar
    Completo até ~32 UA) sobrepondo trajetórias N-corpos e 2-corpos em escala 1:1.
    """
    plt, _ = _import_matplotlib()
    if plt is None:
        return

    planets = get_available_planets(data)
    if not planets:
        print("\nErro: nenhum planeta encontrado no CSV.")
        return

    inner_planets = [p for p in INNER_PLANET_NAMES if p in planets]
    duration_years = float(data["tempo_anos"][-1] - data["tempo_anos"][0])

    fig, (ax_int, ax_full) = plt.subplots(1, 2, figsize=(15.0, 7.2))

    _draw_orbit_panel(
        ax_int,
        data,
        inner_planets if inner_planets else planets[:4],
        r_limit_min=1.8,
        title="Sistema Solar Interno (Mercúrio a Marte)",
    )
    _draw_orbit_panel(
        ax_full,
        data,
        planets,
        r_limit_min=32.0,
        title="Sistema Solar Completo (8 Planetas)",
    )

    fig.suptitle(
        f"Comparação de Trajetórias Orbitais 2D ({duration_years:g} anos — N-corpos vs. 2-corpos)",
        fontweight="bold",
        fontsize=14,
    )
    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.94])

    out_path = output_dir / "orbitas_2d_comparacao_interno_completo.png"
    _finalize_figure(plt, fig, out_path, show_plots=show_plots)


# ---------------------------------------------------------------------------
# Relatório consolidado em texto e pacote completo do TCC
# ---------------------------------------------------------------------------
def export_metrics_summary_txt(
    csv_path: Path,
    data: dict[str, np.ndarray],
    output_dir: Path,
) -> Path:
    """
    Gera o arquivo 'resumo_metricas.txt' dentro da pasta de figuras, registrando
    a procedência do CSV, os erros de conservação e a tabela completa de desvios
    e precessão do periélio para consulta direta na escrita do TCC.
    """
    t_anos = data["tempo_anos"]
    t_dias = data["tempo_dias"]
    duration_years = float(t_anos[-1] - t_anos[0])
    planets = get_available_planets(data)

    lines: list[str] = [
        "=" * 98,
        "RELATÓRIO CONSOLIDADO DE MÉTRICAS DA SIMULAÇÃO — TCC (RKF45 HELIOCÊNTRICO)",
        "=" * 98,
        f"Gerado em          : {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}",
        f"CSV de origem      : {csv_path.resolve()}",
        f"Amostras           : {len(t_dias)} pontos",
        f"Intervalo simulado : {float(t_anos[0]):.2f} a {float(t_anos[-1]):.2f} anos "
        f"({float(t_dias[0]):.2f} a {float(t_dias[-1]):.2f} dias)",
        "",
    ]

    if "erro_rel_energia" in data and "erro_rel_momento_angular" in data:
        err_e = data["erro_rel_energia"]
        err_hz = data["erro_rel_momento_angular"]
        lines.extend([
            "--- VALIDAÇÃO NUMÉRICA (CONSERVAÇÃO NO REFERENCIAL BARICÊNTRICO) ---",
            f"Erro relativo da Energia Total (E)   -> Máximo: {float(np.max(err_e)):.3e} | Final: {float(err_e[-1]):.3e}",
            f"Erro relativo do Momento Angular (Hz)-> Máximo: {float(np.max(err_hz)):.3e} | Final: {float(err_hz[-1]):.3e}",
            "",
        ])

    lines.extend([
        f"--- DESVIOS ORBITAIS (N-CORPOS vs. 2-CORPOS) E PRECESSÃO EM {duration_years:g} ANOS ---",
        "-" * 98,
        (
            f"{'Planeta':<10} | {'Máx |Dr| (km)':>15} | {'Final Dr (km)':>15} | "
            f"{'Máx |Dphi| (\")':>14} | {'Prec. (\")':>11} | {'Taxa (\"/séc)':>13}"
        ),
        "-" * 98,
    ])

    for p in planets:
        display_name = CSV_NAME_TO_DISPLAY.get(p, p)

        try:
            dr_km = get_radial_deviation_km(data, p)
            dr_max_str = f"{float(np.max(np.abs(dr_km))):15,.1f}"
            dr_fin_str = f"{float(dr_km[-1]):+15,.1f}"
        except KeyError:
            dr_max_str = f"{'N/A':>15}"
            dr_fin_str = f"{'N/A':>15}"

        try:
            dphi_arc = get_angular_deviation_arcsec(data, p)
            dphi_max_str = f"{float(np.max(np.abs(dphi_arc))):14,.2f}"
        except KeyError:
            dphi_max_str = f"{'N/A':>14}"

        try:
            prec = compute_perihelion_precession(data, p)
            prec_str = f"{prec['prec_total_arcsec']:11.2f}"
            rate_str = f"{prec['rate_per_century_arcsec']:13.1f}"
        except KeyError:
            prec_str = f"{'N/A':>11}"
            rate_str = f"{'N/A':>13}"

        lines.append(
            f"{display_name:<10} | {dr_max_str} | {dr_fin_str} | "
            f"{dphi_max_str} | {prec_str} | {rate_str}"
        )

    lines.append("-" * 98)
    lines.append(
        "Obs.: Valores em \" representam segundos de arco (arcsec). "
        "A taxa secular é escalonada proporcionalmente a 100 anos."
    )
    lines.append("=" * 98)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "resumo_metricas.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [TXT salvo] {summary_path}")
    return summary_path


def generate_full_tcc_package(
    csv_path: Path,
    data: dict[str, np.ndarray],
    output_dir: Path,
    show_plots: bool = False,
) -> None:
    """
    Executa a geração completa de todas as figuras padrão do TCC (grades 2x2
    separadas para Internos e Externos) e do arquivo 'resumo_metricas.txt'.
    """
    print(f"\nGerando pacote completo de figuras do TCC em '{output_dir}/'...")

    if "erro_rel_energia" in data and "erro_rel_momento_angular" in data:
        plot_conservation(data, output_dir, show_plots=show_plots)
    else:
        print("  [Aviso] Colunas de conservação ausentes — gráfico de conservação ignorado.")

    plot_orbits_2d_static(data, output_dir, show_plots=show_plots)
    plot_radial_deviation_grid(data, output_dir, show_plots=show_plots)
    plot_angular_deviation_grid(data, output_dir, show_plots=show_plots)

    planets = get_available_planets(data)
    has_vel = all(f"vx_Nbody_{p}" in data and f"vy_Nbody_{p}" in data for p in planets)
    if has_vel:
        plot_precession_grid_all(data, output_dir, show_plots=show_plots)
        if "Mercurio" in planets:
            plot_precession_individual(data, ["Mercurio"], output_dir, show_plots=show_plots)
    else:
        print("  [Aviso] Velocidades ausentes — gráficos de precessão ignorados.")

    export_metrics_summary_txt(csv_path, data, output_dir)
    print(f"\nPacote completo concluído em '{output_dir}/'!")


# ---------------------------------------------------------------------------
# Menu interativo de geração de gráficos
# ---------------------------------------------------------------------------
def run_charts_menu(csv_path: Path, data: dict[str, np.ndarray]) -> None:
    """Menu interativo para geração dos gráficos a partir do CSV carregado."""
    print_csv_summary(csv_path, data)

    output_dir = prompt_figures_dir(csv_path)
    show_plots = prompt_yes_no(
        "Abrir janelas dos gráficos na tela além de salvar os PNGs?",
        default=False,
    )

    available_planets = get_available_planets(data)

    while True:
        print("\n" + "-" * 74)
        print(f"  MENU DE GRÁFICOS | CSV: {csv_path.name}")
        print(f"  Saída: {output_dir}/ | Exibir na tela: {'Sim' if show_plots else 'Não'}")
        print("-" * 74)
        print("  [1] Precessão do Periélio — Individual (estilo Código 3)")
        print("  [2] Precessão do Periélio — Grades 2x2 (Internos e Externos)")
        print("  [3] Validação Numérica — Conservação de Energia e Momento Angular")
        print("  [4] Desvio Radial Delta_r(t) em km (grades 2x2 e/ou individual)")
        print("  [5] Desvio Angular Delta_phi(t) em arcsec (grades 2x2 e/ou individual)")
        print("  [6] Trajetórias Orbitais 2D Estáticas (Sistema Interno e Completo)")
        print("  [7] Gerar PACOTE COMPLETO do TCC (todos os gráficos + resumo TXT)")
        print("  [8] Exportar apenas resumo_metricas.txt")
        print("  [9] Alterar pasta de saída / exibição na tela")
        print("  [0] Voltar ao menu principal")
        print("-" * 74)

        choice = input("Escolha uma opção: ").strip()

        if choice == "1":
            selected = prompt_planet_selection(available_planets)
            if selected:
                plot_precession_individual(
                    data=data,
                    planet_names=selected,
                    output_dir=output_dir,
                    show_plots=show_plots,
                )
        elif choice == "2":
            plot_precession_grid_all(
                data=data,
                output_dir=output_dir,
                show_plots=show_plots,
            )
        elif choice == "3":
            plot_conservation(
                data=data,
                output_dir=output_dir,
                show_plots=show_plots,
            )
        elif choice == "4":
            mode = prompt_grid_or_individual("Desvio Radial Delta_r(t) em km")
            if mode in ("1", "3"):
                plot_radial_deviation_grid(
                    data=data,
                    output_dir=output_dir,
                    show_plots=show_plots,
                )
            if mode in ("2", "3"):
                selected = prompt_planet_selection(available_planets)
                if selected:
                    plot_radial_deviation_individual(
                        data=data,
                        planet_names=selected,
                        output_dir=output_dir,
                        show_plots=show_plots,
                    )
        elif choice == "5":
            mode = prompt_grid_or_individual("Desvio Angular Delta_phi(t) em arcsec")
            if mode in ("1", "3"):
                plot_angular_deviation_grid(
                    data=data,
                    output_dir=output_dir,
                    show_plots=show_plots,
                )
            if mode in ("2", "3"):
                selected = prompt_planet_selection(available_planets)
                if selected:
                    plot_angular_deviation_individual(
                        data=data,
                        planet_names=selected,
                        output_dir=output_dir,
                        show_plots=show_plots,
                    )
        elif choice == "6":
            plot_orbits_2d_static(
                data=data,
                output_dir=output_dir,
                show_plots=show_plots,
            )
        elif choice == "7":
            generate_full_tcc_package(
                csv_path=csv_path,
                data=data,
                output_dir=output_dir,
                show_plots=show_plots,
            )
        elif choice == "8":
            export_metrics_summary_txt(
                csv_path=csv_path,
                data=data,
                output_dir=output_dir,
            )
        elif choice == "9":
            output_dir = prompt_figures_dir(csv_path)
            show_plots = prompt_yes_no(
                "Abrir janelas dos gráficos na tela além de salvar os PNGs?",
                default=show_plots,
            )
        elif choice == "0":
            break
        else:
            print("Opção inválida. Escolha um número entre 0 e 9.")


# ---------------------------------------------------------------------------
# Fluxos interativos e menu principal
# ---------------------------------------------------------------------------
def handle_export_flow() -> tuple[Path, dict[str, np.ndarray]]:
    """Solicita parâmetros ao usuário, executa a simulação e salva o CSV."""
    print("\n--- Nova Simulação RKF45 e Exportação de CSV ---")
    years = prompt_float("Duração da simulação em anos", default=DEFAULT_YEARS, min_value=0.01)
    num_samples = prompt_int("Número de amostras no CSV", default=DEFAULT_SAMPLES, min_value=2)
    output_path = prompt_export_csv_path(years)
    data = run_batch_export(years=years, num_samples=num_samples, output_path=output_path)
    return output_path, data


def handle_import_flow() -> Optional[tuple[Path, dict[str, np.ndarray]]]:
    """Permite escolher um CSV existente e carrega seus dados validados."""
    csv_path = select_csv_file()
    if csv_path is None:
        return None
    try:
        data = load_simulation_csv(csv_path)
    except Exception as exc:
        print(f"\nErro ao carregar '{csv_path}': {exc}")
        return None
    return csv_path, data


def main() -> None:
    """Menu principal da ferramenta de exportação e análise do TCC."""
    while True:
        print("\n" + "=" * 68)
        print("  FERRAMENTA DE DADOS E GRÁFICOS DO TCC (RKF45 Heliocêntrico)")
        print("=" * 68)
        print("  [1] Rodar nova simulação RKF45 e exportar CSV")
        print("  [2] Carregar CSV existente (para gerar gráficos)")
        print("  [3] Fluxo completo (simular, exportar CSV e abrir gráficos)")
        print("  [0] Sair")
        print("=" * 68)

        choice = input("Escolha uma opção: ").strip()

        if choice == "1":
            handle_export_flow()
        elif choice == "2":
            loaded = handle_import_flow()
            if loaded is not None:
                csv_path, data = loaded
                run_charts_menu(csv_path, data)
        elif choice == "3":
            csv_path, data = handle_export_flow()
            run_charts_menu(csv_path, data)
        elif choice == "0":
            print("Encerrando ferramenta.")
            break
        else:
            print("Opção inválida. Escolha 0, 1, 2 ou 3.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOperação cancelada pelo usuário.")