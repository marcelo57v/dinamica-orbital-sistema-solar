"""
main.py
-------
Orquestrador principal da simulação orbital planar (2D) do Sistema Solar em
ModernGL, comparando a evolução numérica perturbada de N-corpos (RKF45 próprio
no referencial heliocêntrico) com a solução analítica não-perturbada de dois
corpos (Equação do Centro, Época J2000.0).
"""

from __future__ import annotations

# Deve ser definido antes que o pygame seja importado em qualquer módulo.
import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "hide"

import sys
from pathlib import Path
from typing import Optional

from graphics_engine import (
    EngineConfig,
    GraphicsEngine,
    SimulationState,
    ViewBounds,
)
from physics_engine import PhysicsEngine

_CONTROLS = (
    "\n"
    "====================================================================\n"
    "  Simulação do Sistema Solar (N-corpos RKF45 vs. 2-corpos) — Ativa  \n"
    "====================================================================\n"
    "  SCROLL / +−     -> Zoom da câmera\n"
    "  Arrastar MMB    -> Mover câmera (pan)\n"
    "  Arrastar LMB    -> Lançar sondas interativas (estilingue)\n"
    "  < / >           -> Desacelerar / Acelerar o tempo da simulação\n"
    "  O               -> Alternar referências e rastros (4 modos)\n"
    "  G               -> Ligar / Desligar grade espacial\n"
    "  S / Shift+S     -> Alternar modo de escala visual (4 modos)\n"
    "  SPACE           -> Pausar / Retomar simulação\n"
    "  R               -> Reiniciar simulação (t = 0, Época J2000.0)\n"
    "  <- / ->         -> Avançar / Voltar passo a passo (quando pausado)\n"
    "  ESC / Q         -> Sair\n"
    "====================================================================\n"
)


def main() -> None:
    # ── Configuração ──────────────────────────────────────────────────────────
    json_path: Optional[Path] = None
    if len(sys.argv) > 1:
        json_path = Path(sys.argv[1])
        if not json_path.exists():
            print(f"[main] Erro: arquivo de configuração não encontrado: {json_path}")
            sys.exit(1)

    config = EngineConfig.from_json(json_path) if json_path else EngineConfig()

    # ── Inicialização dos motores gráfico e físico ────────────────────────────
    renderer = GraphicsEngine(config)
    physics  = PhysicsEngine(config)

    print(_CONTROLS)

    state:   Optional[SimulationState] = None
    step_dt: float = 1.0 / config.fps  # dt fixo utilizado no avanço manual passo a passo

    # ── Laço principal da simulação ───────────────────────────────────────────
    try:
        while True:
            # 1. Processamento de entradas (teclado e mouse)
            result = renderer.process_events()
            if result.quit:
                break
            if result.restart:
                physics.reset()
                state = None

            # Sincroniza o multiplicador de velocidade diretamente do motor gráfico
            time_scale = result.speed_change

            # 2. Consulta os limites visíveis atuais do mundo
            view_bounds: ViewBounds = renderer.get_view_bounds()

            # 3. Avança a física escalada pelo multiplicador de tempo
            if not renderer.paused:
                dt = renderer.tick() * time_scale
                state = physics.step(dt, view_bounds)
            else:
                renderer.tick()  # Mantém o relógio ativo para leitura correta de FPS no HUD
                if result.step != 0:
                    # Avanço ou retrocesso manual quadro a quadro (setas)
                    state = physics.step(step_dt * result.step, view_bounds)
                elif state is not None:
                    # Câmera movida enquanto pausado — redesenha o quadro congelado
                    state = physics.step(0.0, view_bounds)

            # 4. Envia o estado físico e a escala de tempo ao pipeline da GPU
            if state is not None:
                renderer.push_state(state, time_scale=time_scale)

            # 5. Chamada de renderização
            renderer.render()

    # ── Encerramento e limpeza ────────────────────────────────────────────────
    finally:
        print("[main] Liberando recursos da GPU e encerrando...")
        renderer.shutdown()
        print("[main] Simulação encerrada com segurança.")


if __name__ == "__main__":
    main()