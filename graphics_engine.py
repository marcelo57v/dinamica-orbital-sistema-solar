"""
graphics_engine.py
------------------
Motor gráfico em ModernGL (OpenGL 3.3 Core Profile) para a simulação orbital 2D.

Recursos incluídos (Etapa 3):
  - Renderização de órbita dupla: sobrepõe a elipse analítica não-perturbada
    (rotacionada por varpi - M0), o rastro analítico e o marcador de posição
    analítica (anel branco) à trajetória numérica perturbada (RKF45).
  - Ciclo de visualização na tecla 'O' com 4 estados:
      1) Tudo ON      : elipses, anéis analíticos e rastros ligados
      2) Tudo OFF     : apenas o Sol e os discos planetários
      3) Sem Rastros  : elipses e anéis analíticos ligados, rastros desligados
      4) Só Rastros   : rastros (perturbado e analítico) ligados, sem elipses/anéis
  - Grade procedural do espaço-tempo desligável pela tecla 'G'.
  - 4 modos de escala visual somente leitura (teclas 'S' / 'Shift+S'), desde
    escala física real 1:1 até modo apresentação, sem afetar a física.
  - HUD em unidades astronômicas canônicas (dias, anos, UA) com leitura em
    tempo real da magnitude do desvio |delta r|.

Três pipelines de shaders independentes:
  grid_prog   — Grade procedural infinita do espaço-tempo (quad em tela cheia)
  planet_prog — Discos planetários, órbitas elípticas, anéis e rastros com fade
  ui_prog     — Sobreposição do HUD baseada em textura (pygame.Surface -> OpenGL)

Gerenciamento de janela via pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE.
"""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import moderngl
import numpy as np
import pygame


# ═════════════════════════════════════════════════════════════════════════════
# ESTRUTURAS DE DADOS COMPARTILHADAS
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class CentralMassState:
    """Descrição do corpo central (Sol) entregue a cada quadro."""
    x_m:      float
    y_m:      float
    radius_m: float
    color:    tuple[int, int, int] = (255, 220, 50)

    @property
    def position(self) -> tuple[float, float]:
        return (self.x_m, self.y_m)


@dataclass
class GridState:
    """Parâmetros da grade do espaço-tempo."""
    horizontal_lines: list[list[tuple[float, float]]]
    vertical_lines:   list[list[tuple[float, float]]]
    color:            tuple[int, int, int] = (40, 100, 80)
    line_width:       int = 1


@dataclass
class BodyState:
    """Estado de um planeta/partícula para um quadro renderizado."""
    label:      str
    color:      tuple[int, int, int]
    radius_m:   float
    position:   tuple[float, float]
    trail:      list[tuple[float, float]]
    line_width: int = 2
    mass:       float = 1.0


@dataclass
class SimulationState:
    """Instantâneo completo enviado pelo motor físico ao renderizador."""
    central_mass: CentralMassState
    grid:         GridState
    bodies:       list[BodyState]
    sim_time:     float = 0.0


@dataclass
class ViewBounds:
    """Retângulo visível em coordenadas de mundo, retornado por get_view_bounds()."""
    min_x: float
    max_x: float
    min_y: float
    max_y: float


# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class EngineConfig:
    """Parâmetros de janela, câmera e renderização."""
    screen_width:     int   = 900
    screen_height:    int   = 900
    fps:              int   = 60
    title:            str   = "Simulação do Sistema Solar — Órbitas Perturbadas vs. Não-Perturbadas"
    bg_color:         tuple[int, int, int] = (5, 5, 18)

    pixels_per_meter: float = 40.0

    zoom_min:         float = 3.0
    zoom_max:         float = 250_000.0
    zoom_step_key:    float = 1.10
    zoom_step_scroll: float = 1.12

    trail_max_length: int = 600

    @classmethod
    def from_json(cls, path: Path) -> "EngineConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        s = data.get("settings", {})
        cfg = cls()
        cfg.title            = s.get("title",            cfg.title)
        cfg.pixels_per_meter = float(s.get("pixels_per_meter", cfg.pixels_per_meter))
        cfg.fps              = int(s.get("fps",           cfg.fps))
        bg                   = s.get("bg_color",          list(cfg.bg_color))
        cfg.bg_color         = tuple(bg)
        return cfg


# ═════════════════════════════════════════════════════════════════════════════
# RESULTADO DE ENTRADA (TECLADO / MOUSE)
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class InputResult:
    """Resumo retornado por GraphicsEngine.process_events() a cada quadro."""
    quit:         bool  = False
    paused:       bool  = False
    restart:      bool  = False
    step:         int   = 0
    speed_change: float = 1.0


# ═════════════════════════════════════════════════════════════════════════════
# CÓDIGO-FONTE DOS SHADERS GLSL
# ═════════════════════════════════════════════════════════════════════════════

_GRID_VERT = """
#version 330 core
in vec2 in_vert;
out vec2 v_ndc;
void main() {
    v_ndc = in_vert;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_GRID_FRAG = """
#version 330 core
#extension GL_OES_standard_derivatives : enable

in  vec2 v_ndc;
out vec4 fragColor;

uniform vec2  u_pan;
uniform float u_zoom;
uniform vec2  u_resolution;
uniform vec3  u_grid_color;
uniform int   u_body_count;
uniform vec2  u_body_positions[32];
uniform float u_body_warps[32];

const float GRID_SPACING = 0.4;
const float WARP_MAX     = 0.85;
const int   MAX_BODIES   = 32;

vec2 ndc_to_world(vec2 ndc) {
    vec2 half_size = u_resolution * 0.5;
    vec2 px_from_center = ndc * half_size;
    return vec2(u_pan.x + px_from_center.x / u_zoom, u_pan.y - px_from_center.y / u_zoom);
}

vec2 warp(vec2 world) {
    vec2 total = vec2(0.0);
    for (int i = 0; i < u_body_count && i < MAX_BODIES; i++) {
        vec2  d   = u_body_positions[i] - world;
        float r2  = dot(d, d) + 1e-6;
        float fac = clamp(u_body_warps[i] / r2, 0.0, WARP_MAX);
        total    += d * fac;
    }
    float disp = length(total);
    if (disp > 1.0) total /= disp;
    return world + total;
}

float grid_line(float val, float spacing) {
    float v        = mod(val, spacing);
    float fw       = fwidth(val);
    float half_lw  = fw * 1.2;
    float d        = min(v, spacing - v);
    return 1.0 - smoothstep(half_lw - fw, half_lw + fw, d);
}

void main() {
    vec2 world_raw = ndc_to_world(v_ndc);
    vec2 world     = warp(world_raw);

    float gx = grid_line(world.x, GRID_SPACING);
    float gy = grid_line(world.y, GRID_SPACING);
    float g  = clamp(gx + gy, 0.0, 1.0);

    float dist_fade = clamp(1.0 - length(world_raw) * 0.03, 0.3, 1.0);
    fragColor = vec4(u_grid_color * g * dist_fade, g * 0.9 * dist_fade);
}
"""

_PLANET_VERT = """
#version 330 core
in  vec2 in_vert;
in  vec4 in_color_alpha;
out vec4 v_color;
uniform vec2  u_pan;
uniform float u_zoom;
uniform vec2  u_resolution;
void main() {
    vec2 ndc_pos = (in_vert - u_pan) * u_zoom / (u_resolution * 0.5);
    ndc_pos.y = -ndc_pos.y;
    gl_Position = vec4(ndc_pos, 0.0, 1.0);
    v_color = in_color_alpha;
}
"""

_PLANET_FRAG = """
#version 330 core
in  vec4 v_color;
out vec4 fragColor;
void main() {
    fragColor = v_color;
}
"""

_UI_VERT = """
#version 330 core
in vec2 in_vert;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_vert, 0.0, 1.0);
    v_uv = in_uv;
}
"""

_UI_FRAG = """
#version 330 core
in  vec2      v_uv;
out vec4      fragColor;
uniform sampler2D u_tex;
void main() {
    fragColor = texture(u_tex, v_uv);
}
"""


# ═════════════════════════════════════════════════════════════════════════════
# AUXILIARES E PREDEFINIÇÕES VISUAIS (somente cosmético — não altera a física)
# ═════════════════════════════════════════════════════════════════════════════

def _rgb_norm(color: tuple[int, int, int]) -> tuple[float, float, float]:
    """Converte uma tripla RGB de 8 bits para floats normalizados em [0, 1]."""
    return color[0] / 255.0, color[1] / 255.0, color[2] / 255.0


def _blend_colors(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    w1: float,
    w2: float,
) -> tuple[int, int, int]:
    """Retorna a média ponderada entre duas cores RGB."""
    total = w1 + w2
    return (
        int((c1[0] * w1 + c2[0] * w2) / total),
        int((c1[1] * w1 + c2[1] * w2) / total),
        int((c1[2] * w1 + c2[2] * w2) / total),
    )


# Modos de escala visual (tecla S / Shift+S)
_SCALE_MODES: tuple[dict, ...] = (
    {
        "label": "1:1 Escala Real",
        "use_physical": True,
        "planet_mult": 1.0,
        "sun_mult": 1.0,
        "planet_min_px": 0.0,
        "sun_min_px": 0.0,
        "ring_min_px": 0.0,
        "glow_layers": 3,
    },
    {
        "label": "Proporcional (50x)",
        "use_physical": True,
        "planet_mult": 50.0,
        "sun_mult": 50.0,
        "planet_min_px": 0.0,
        "sun_min_px": 0.0,
        "ring_min_px": 0.0,
        "glow_layers": 5,
    },
    {
        "label": "Esquemática",
        "use_physical": False,
        "planet_mult": 1.0,
        "sun_mult": 1.0,
        "planet_min_px": 2.5,
        "sun_min_px": 4.0,
        "ring_min_px": 4.5,
        "glow_layers": 8,
    },
    {
        "label": "Apresentação",
        "use_physical": False,
        "planet_mult": 1.8,
        "sun_mult": 1.05,
        "planet_min_px": 5.0,
        "sun_min_px": 7.5,
        "ring_min_px": 7.5,
        "glow_layers": 8,
    },
)

# Modos de exibição de referências e rastros (ciclo da tecla O)
_OVERLAY_MODES: tuple[dict, ...] = (
    {"label": "Tudo ON",     "show_refs": True,  "show_trails": True},
    {"label": "Tudo OFF",    "show_refs": False, "show_trails": False},
    {"label": "Sem Rastros", "show_refs": True,  "show_trails": False},
    {"label": "Só Rastros",  "show_refs": False, "show_trails": True},
)


# ═════════════════════════════════════════════════════════════════════════════
# MOTOR GRÁFICO
# ═════════════════════════════════════════════════════════════════════════════

class GraphicsEngine:
    """Renderizador ModernGL com sobreposição de órbita dupla, modos de escala e sondas."""

    MAX_BODIES: int = 32
    _SUN_MASS:  float = 120.0   # Parâmetro gravitacional usado na integração das sondas

    def __init__(self, config: EngineConfig) -> None:
        self.cfg   = config
        self._zoom = config.pixels_per_meter

        pygame.init()
        self._screen_w = config.screen_width
        self._screen_h = config.screen_height

        pygame.display.set_mode(
            (self._screen_w, self._screen_h),
            pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE,
        )
        pygame.display.set_caption(config.title)

        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        self.clock     = pygame.time.Clock()
        self.font      = pygame.font.SysFont("monospace", 14)
        self.font_bold = pygame.font.SysFont("monospace", 17, bold=True)

        # Estado visual e controles de exibição
        self._state:            Optional[SimulationState] = None
        self._paused:           bool  = False
        self._time_scale:       float = 1.0   # Exibido no HUD
        self._overlay_mode_idx: int   = 0     # Padrão: "Tudo ON" (tecla 'O')
        self._show_grid:        bool  = True  # Grade espacial ligada/desligada (tecla 'G')
        self._scale_mode_idx:   int   = 2     # Padrão: "Esquemática" (tecla 'S')

        # Câmera (pan e zoom)
        self._pan_x:      float = 0.0
        self._pan_y:      float = 0.0
        self._dragging:   bool  = False
        self._drag_start: tuple[int, int] = (0, 0)
        self._pan_start:  tuple[float, float] = (0.0, 0.0)

        # Estilingue / sondas interativas
        self._slingshot_start: Optional[tuple[float, float]] = None
        self._slingshot_end:   Optional[tuple[float, float]] = None
        self._extra_bodies:    list[dict] = []
        self._probe_trails:    dict[int, deque] = {}
        self._next_probe_id:   int = 0

        self._build_shaders()
        self._build_grid_quad()

    # ── Auxiliares de inicialização ───────────────────────────────────────────

    def _build_shaders(self) -> None:
        self.grid_prog   = self.ctx.program(vertex_shader=_GRID_VERT,   fragment_shader=_GRID_FRAG)
        self.planet_prog = self.ctx.program(vertex_shader=_PLANET_VERT, fragment_shader=_PLANET_FRAG)
        self.ui_prog     = self.ctx.program(vertex_shader=_UI_VERT,     fragment_shader=_UI_FRAG)

    def _build_grid_quad(self) -> None:
        """Envia para a GPU o quad em tela cheia utilizado pelo shader da grade."""
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4")
        vbo  = self.ctx.buffer(quad.tobytes())
        self.grid_vao = self.ctx.vertex_array(self.grid_prog, [(vbo, "2f", "in_vert")])

    # ── Interface pública ─────────────────────────────────────────────────────

    def push_state(self, state: SimulationState, time_scale: float = 1.0) -> None:
        """Recebe o instantâneo físico mais recente e o multiplicador de tempo."""
        self._state      = state
        self._time_scale = time_scale

    def get_view_bounds(self) -> ViewBounds:
        """Retorna o retângulo visível em coordenadas de mundo para o pan/zoom atuais."""
        hw = self._screen_w / 2.0 / self._zoom
        hh = self._screen_h / 2.0 / self._zoom
        return ViewBounds(
            min_x=self._pan_x - hw, max_x=self._pan_x + hw,
            min_y=self._pan_y - hh, max_y=self._pan_y + hh,
        )

    def tick(self) -> float:
        """Avança o relógio do pygame e retorna dt em segundos."""
        return self.clock.tick(self.cfg.fps) / 1000.0

    def shutdown(self) -> None:
        """Libera os recursos da GPU e encerra o pygame."""
        self.ctx.release()
        pygame.quit()

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def pixels_per_meter(self) -> float:
        return self._zoom

    # ── Processamento de eventos ──────────────────────────────────────────────

    def process_events(self) -> InputResult:
        """Lê os eventos do pygame e retorna o resumo de comandos para o laço principal."""
        result = InputResult(paused=self._paused, speed_change=self._time_scale)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                result.quit = True
            elif event.type == pygame.VIDEORESIZE:
                self._handle_resize(event.w, event.h)
            elif event.type == pygame.KEYDOWN:
                self._handle_keydown(event, result)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse_down(event)
            elif event.type == pygame.MOUSEBUTTONUP:
                self._handle_mouse_up(event)
            elif event.type == pygame.MOUSEMOTION:
                self._handle_mouse_motion(event)

        result.speed_change = self._time_scale
        return result

    def _handle_keydown(self, event: pygame.event.Event, result: InputResult) -> None:
        key = event.key
        if key in (pygame.K_ESCAPE, pygame.K_q):
            result.quit = True
        elif key == pygame.K_SPACE:
            self._paused  = not self._paused
            result.paused = self._paused
        elif key == pygame.K_o:
            self._overlay_mode_idx = (self._overlay_mode_idx + 1) % len(_OVERLAY_MODES)
        elif key == pygame.K_g:
            self._show_grid = not self._show_grid
        elif key == pygame.K_s:
            step = -1 if (event.mod & pygame.KMOD_SHIFT) else 1
            self._scale_mode_idx = (self._scale_mode_idx + step) % len(_SCALE_MODES)
        elif key == pygame.K_r:
            result.restart    = True
            result.paused     = False
            self._paused      = False
            self._time_scale  = 1.0
            self._pan_x = self._pan_y = 0.0
            self._extra_bodies.clear()
            self._probe_trails.clear()
            self._next_probe_id = 0
        elif key == pygame.K_RIGHT and self._paused:
            result.step = +1
        elif key == pygame.K_LEFT and self._paused:
            result.step = -1
        elif key in (pygame.K_PERIOD, pygame.K_GREATER):
            self._time_scale = min(2000.0, self._time_scale * 1.5)
        elif key in (pygame.K_COMMA, pygame.K_LESS):
            self._time_scale = max(0.1, self._time_scale * 0.667)
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self._apply_zoom(self.cfg.zoom_step_key)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self._apply_zoom(1.0 / self.cfg.zoom_step_key)

    def _handle_mouse_down(self, event: pygame.event.Event) -> None:
        if event.button == 4:
            self._apply_zoom(self.cfg.zoom_step_scroll)
        elif event.button == 5:
            self._apply_zoom(1.0 / self.cfg.zoom_step_scroll)
        elif event.button == 2:   # Botão do meio -> arrastar câmera (pan)
            self._dragging   = True
            self._drag_start = event.pos
            self._pan_start  = (self._pan_x, self._pan_y)
        elif event.button == 1:   # Botão esquerdo -> iniciar estilingue de sonda
            world = self._screen_to_world(*event.pos)
            self._slingshot_start = world
            self._slingshot_end   = world

    def _handle_mouse_up(self, event: pygame.event.Event) -> None:
        if event.button == 2:
            self._dragging = False
        elif event.button == 1 and self._slingshot_start is not None:
            self._launch_probe(event.pos)

    def _handle_mouse_motion(self, event: pygame.event.Event) -> None:
        if self._dragging:
            dx = event.pos[0] - self._drag_start[0]
            dy = event.pos[1] - self._drag_start[1]
            self._pan_x = self._pan_start[0] - dx / self._zoom
            self._pan_y = self._pan_start[1] - dy / self._zoom
        if self._slingshot_start is not None:
            self._slingshot_end = self._screen_to_world(*event.pos)

    def _launch_probe(self, screen_pos: tuple[int, int]) -> None:
        """Finaliza o arraste do estilingue e cria uma nova sonda interativa."""
        wx, wy = self._screen_to_world(*screen_pos)
        sx, sy = self._slingshot_start
        vx = (sx - wx) * 2.0
        vy = (sy - wy) * 2.0
        bid = self._next_probe_id
        self._next_probe_id += 1
        self._extra_bodies.append({
            "id": bid, "x": sx, "y": sy,
            "vx": vx, "vy": vy,
            "radius_m": 0.15,
            "color": (100, 220, 255),
            "label": f"P{bid}",
            "warp": 0.25,
            "mass": 1.0,
        })
        self._probe_trails[bid] = deque(maxlen=300)
        self._slingshot_start = None
        self._slingshot_end   = None

    # ── Ponto de entrada principal da renderização ────────────────────────────

    def render(self) -> None:
        """Executa um quadro completo: física das sondas -> camadas -> troca de buffer."""
        if self._state is None:
            return
        s = self._state

        if not self._paused:
            dt = (1.0 / self.cfg.fps) * self._time_scale
            self._step_probes(dt, s)

        bg = _rgb_norm(self.cfg.bg_color)
        self.ctx.viewport = (0, 0, self._screen_w, self._screen_h)
        self.ctx.clear(*bg, 1.0)

        if self._show_grid:
            self._render_grid(s)
        self._render_planets(s)
        self._render_probes()
        self._render_slingshot()
        self._render_hud(s)

        pygame.display.flip()

    # ── Física das sondas interativas (sandbox visual) ────────────────────────

    def _step_probes(self, dt: float, s: SimulationState) -> None:
        """Integra a cinemática das sondas e resolve colisões."""
        self._integrate_probes(dt)
        dead = self._resolve_probe_planet_collisions(s)
        dead |= self._resolve_probe_probe_collisions()
        self._extra_bodies = [b for i, b in enumerate(self._extra_bodies) if i not in dead]

    def _integrate_probes(self, dt: float) -> None:
        """Aplica a gravidade solar e avança as posições das sondas."""
        GM = self._SUN_MASS
        for b in self._extra_bodies:
            r2 = b["x"] ** 2 + b["y"] ** 2 + 1e-6
            r  = math.sqrt(r2)
            b["vx"] += -GM * b["x"] / (r2 * r) * dt
            b["vy"] += -GM * b["y"] / (r2 * r) * dt
            b["x"]  += b["vx"] * dt
            b["y"]  += b["vy"] * dt
            self._probe_trails[b["id"]].append((b["x"], b["y"]))

    def _resolve_probe_planet_collisions(self, s: SimulationState) -> set[int]:
        """Verifica colisões de cada sonda com o Sol e os planetas."""
        dead: set[int] = set()

        for idx, probe in enumerate(self._extra_bodies):
            if idx in dead:
                continue

            if math.hypot(probe["x"], probe["y"]) <= probe["radius_m"] + s.central_mass.radius_m:
                dead.add(idx)
                continue

            for p_idx, planet in enumerate(s.bodies):
                px, py = planet.position
                dist = math.hypot(probe["x"] - px, probe["y"] - py)
                if dist > probe["radius_m"] + planet.radius_m:
                    continue

                m_planet = planet.mass
                m_probe  = probe["mass"]
                m_total  = m_planet + m_probe

                try:
                    phys = sys.modules["__main__"].physics
                    pv = phys._velocities[p_idx]
                    phys._velocities[p_idx] = [
                        (m_planet * pv[0] + m_probe * probe["vx"]) / m_total,
                        (m_planet * pv[1] + m_probe * probe["vy"]) / m_total,
                    ]
                except (AttributeError, IndexError, KeyError):
                    pass

                planet.radius_m *= (m_total / m_planet) ** (1.0 / 3.0)
                planet.mass      = m_total
                dead.add(idx)
                break

        return dead

    def _resolve_probe_probe_collisions(self) -> set[int]:
        """Verifica colisões par a par entre sondas."""
        dead: set[int] = set()
        bodies = self._extra_bodies

        for i in range(len(bodies)):
            if i in dead:
                continue
            p1 = bodies[i]

            for j in range(i + 1, len(bodies)):
                if j in dead:
                    continue
                p2 = bodies[j]

                dist = math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"])
                if dist > p1["radius_m"] + p2["radius_m"]:
                    continue

                m1, m2 = p1["mass"], p2["mass"]
                m_total = m1 + m2

                p1["x"]  = (m1 * p1["x"]  + m2 * p2["x"])  / m_total
                p1["y"]  = (m1 * p1["y"]  + m2 * p2["y"])  / m_total
                p1["vx"] = (m1 * p1["vx"] + m2 * p2["vx"]) / m_total
                p1["vy"] = (m1 * p1["vy"] + m2 * p2["vy"]) / m_total

                p1["mass"]     = m_total
                p1["warp"]     = m_total * 0.25
                p1["radius_m"] = 0.15 * (m_total ** (1.0 / 3.0))
                p1["color"]    = _blend_colors(p1["color"], p2["color"], m1, m2)
                dead.add(j)

        return dead

    # ── Auxiliares de câmera ──────────────────────────────────────────────────

    def _screen_to_world(self, px: int, py: int) -> tuple[float, float]:
        cx = self._screen_w / 2.0
        cy = self._screen_h / 2.0
        return (
            self._pan_x + (px - cx) / self._zoom,
            self._pan_y + (py - cy) / self._zoom,
        )

    def _world_to_ndc(self, wx: float, wy: float) -> tuple[float, float]:
        nx =  (wx - self._pan_x) * self._zoom / (self._screen_w * 0.5)
        ny = -(wy - self._pan_y) * self._zoom / (self._screen_h * 0.5)
        return nx, ny

    def _apply_zoom(self, factor: float) -> None:
        self._zoom = max(self.cfg.zoom_min, min(self.cfg.zoom_max, self._zoom * factor))

    def _handle_resize(self, w: int, h: int) -> None:
        self._screen_w = w
        self._screen_h = h

    # ── Auxiliares de escala visual e modos de sobreposição ───────────────────

    def _current_scale_mode(self) -> dict:
        return _SCALE_MODES[self._scale_mode_idx]

    def _current_overlay_mode(self) -> dict:
        return _OVERLAY_MODES[self._overlay_mode_idx]

    def _get_planet_draw_radius(self, body: BodyState, mode: dict) -> float:
        base = (
            getattr(body, "physical_radius_au", body.radius_m)
            if mode["use_physical"]
            else body.radius_m
        )
        return base * mode["planet_mult"]

    def _get_sun_draw_radius(self, cm: CentralMassState, mode: dict) -> float:
        base = (
            getattr(cm, "physical_radius_au", 4.6525e-3)
            if mode["use_physical"]
            else cm.radius_m
        )
        return base * mode["sun_mult"]

    # ── Pipeline A: Grade procedural do espaço-tempo ──────────────────────────

    def _render_grid(self, s: SimulationState) -> None:
        prog = self.grid_prog
        prog["u_pan"].value        = (self._pan_x, self._pan_y)
        prog["u_zoom"].value       = self._zoom
        prog["u_resolution"].value = (float(self._screen_w), float(self._screen_h))

        gc = s.grid.color
        prog["u_grid_color"].value = _rgb_norm(gc)

        positions: list[tuple[float, float]] = [(s.central_mass.x_m, s.central_mass.y_m)]
        warps:     list[float]               = [3.0]

        for body in s.bodies:
            positions.append(body.position)
            warps.append(1.0)

        for probe in self._extra_bodies:
            positions.append((probe["x"], probe["y"]))
            warps.append(probe["warp"])

        n_active = len(positions)

        while len(positions) < self.MAX_BODIES:
            positions.append((0.0, 0.0))
            warps.append(0.0)

        prog["u_body_count"].value     = min(n_active, self.MAX_BODIES)
        prog["u_body_positions"].value = positions[:self.MAX_BODIES]
        prog["u_body_warps"].value     = warps[:self.MAX_BODIES]

        self.grid_vao.render(moderngl.TRIANGLE_STRIP)

    # ── Pipeline B: Planetas + órbitas duplas (perturbada e não-perturbada) ───

    def _render_planets(self, s: SimulationState) -> None:
        prog = self.planet_prog
        prog["u_pan"].value        = (self._pan_x, self._pan_y)
        prog["u_zoom"].value       = self._zoom
        prog["u_resolution"].value = (float(self._screen_w), float(self._screen_h))

        mode        = self._current_scale_mode()
        overlay     = self._current_overlay_mode()
        show_refs   = overlay["show_refs"]
        show_trails = overlay["show_trails"]
        p_min_px    = mode["planet_min_px"]
        r_min_px    = mode["ring_min_px"]

        for body in s.bodies:
            draw_r = self._get_planet_draw_radius(body, mode)

            # Referências analíticas: elipse rotacionada e anel branco de posição
            if show_refs:
                a   = getattr(body, "semi_major_axis_au", None)
                e   = getattr(body, "eccentricity", None)
                rot = getattr(body, "orbit_rotation", 0.0)
                if a is not None and e is not None:
                    ref_color = _blend_colors(body.color, (255, 255, 255), 0.5, 0.5)
                    self._draw_kepler_ellipse(a, e, ref_color, rotation=rot, alpha=0.22)

                unpert_pos = getattr(body, "unperturbed_position", None)
                if unpert_pos is not None:
                    self._draw_ring(
                        unpert_pos,
                        draw_r * 1.4,
                        (220, 235, 255),
                        alpha=0.70,
                        min_px=r_min_px,
                    )

            # Rastros: analítico (claro) e numérico perturbado (cor do planeta)
            if show_trails:
                unpert_trail = getattr(body, "unperturbed_trail", None)
                if unpert_trail is not None:
                    self._draw_trail(unpert_trail, (220, 235, 255), prog, max_alpha=0.30)

                self._draw_trail(body.trail, body.color, prog, max_alpha=0.65)

            # Disco sólido do planeta na posição numérica perturbada (RKF45)
            self._draw_disc(
                body.position,
                draw_r,
                body.color,
                prog,
                min_px=p_min_px,
            )

        cm    = s.central_mass
        sun_r = self._get_sun_draw_radius(cm, mode)
        self._draw_disc_glow(
            cm.position,
            sun_r,
            cm.color,
            prog,
            layers=mode["glow_layers"],
            min_px=mode["sun_min_px"],
        )

    def _render_probes(self) -> None:
        prog = self.planet_prog
        show_trails = self._current_overlay_mode()["show_trails"]
        for b in self._extra_bodies:
            if show_trails:
                trail = list(self._probe_trails.get(b["id"], []))
                self._draw_trail(trail, b["color"], prog)
            self._draw_disc((b["x"], b["y"]), b["radius_m"], b["color"], prog)

    def _render_slingshot(self) -> None:
        if self._slingshot_start is None or self._slingshot_end is None:
            return
        sx, sy = self._slingshot_start
        ex, ey = self._slingshot_end
        verts = [
            sx, sy, 1.0, 1.0, 1.0, 0.9,
            ex, ey, 1.0, 1.0, 0.4, 0.5,
        ]
        self._draw_line_strip(np.array(verts, dtype="f4"))

    # ── Primitivas de desenho ─────────────────────────────────────────────────

    def _draw_line_strip(self, data: np.ndarray) -> None:
        """Envia vértices para a GPU e renderiza uma sequência contínua de segmentos."""
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(self.planet_prog, [(vbo, "2f 4f", "in_vert", "in_color_alpha")])
        vao.render(moderngl.LINE_STRIP)
        vao.release()
        vbo.release()

    def _draw_kepler_ellipse(
        self,
        a:        float,
        e:        float,
        color:    tuple[int, int, int],
        rotation: float = 0.0,
        alpha:    float = 0.22,
        segs:     int   = 256,
    ) -> None:
        """
        Renderiza a elipse kepleriana analítica fechada para (a, e),
        rotacionada no plano pelo ângulo `rotation` = (varpi - M0).
        """
        r, g, b = _rgb_norm(color)
        b_semi  = a * math.sqrt(max(0.0, 1.0 - e * e))
        cos_rot = math.cos(rotation)
        sin_rot = math.sin(rotation)
        verts: list[float] = []
        for i in range(segs + 1):
            ecc_anom = 2.0 * math.pi * i / segs
            # Coordenadas no referencial perifocal (periélio sobre o eixo +x)
            ox = a * (math.cos(ecc_anom) - e)
            oy = b_semi * math.sin(ecc_anom)
            # Rotação 2D para alinhar com a orientação orbital da Época J2000.0
            wx = ox * cos_rot - oy * sin_rot
            wy = ox * sin_rot + oy * cos_rot
            verts.extend([wx, wy, r, g, b, alpha])
        self._draw_line_strip(np.array(verts, dtype="f4"))

    def _draw_ring(
        self,
        pos:      tuple[float, float],
        radius_m: float,
        color:    tuple[int, int, int],
        alpha:    float = 0.70,
        segs:     int   = 32,
        min_px:   float = 0.0,
    ) -> None:
        """Renderiza um marcador circular oco (posição analítica não-perturbada)."""
        cx, cy = pos
        draw_r = max(radius_m, min_px / self._zoom) if min_px > 0.0 else radius_m
        r, g, b = _rgb_norm(color)
        verts: list[float] = []
        for i in range(segs + 1):
            angle = 2.0 * math.pi * i / segs
            verts.extend([
                cx + draw_r * math.cos(angle),
                cy + draw_r * math.sin(angle),
                r, g, b, alpha,
            ])
        self._draw_line_strip(np.array(verts, dtype="f4"))

    def _draw_trail(
        self,
        trail:     list[tuple[float, float]],
        color:     tuple[int, int, int],
        prog,
        max_alpha: float = 0.5,
    ) -> None:
        if len(trail) < 2:
            return
        r, g, b = _rgb_norm(color)
        n    = len(trail)
        verts: list[float] = []
        for i, (wx, wy) in enumerate(trail):
            alpha = max_alpha * (i / (n - 1))
            verts.extend([wx, wy, r, g, b, alpha])
        self._draw_line_strip(np.array(verts, dtype="f4"))

    def _draw_disc(
        self,
        pos:      tuple[float, float],
        radius_m: float,
        color:    tuple[int, int, int],
        prog,
        alpha:    float = 1.0,
        segs:     int   = 40,
        min_px:   float = 0.0,
    ) -> None:
        cx, cy = pos
        draw_r = max(radius_m, min_px / self._zoom) if min_px > 0.0 else radius_m
        r, g, b = _rgb_norm(color)
        verts: list[float] = [cx, cy, r, g, b, alpha]
        for i in range(segs + 1):
            angle = 2.0 * math.pi * i / segs
            verts.extend([
                cx + draw_r * math.cos(angle),
                cy + draw_r * math.sin(angle),
                r, g, b, alpha,
            ])
        data = np.array(verts, dtype="f4")
        vbo  = self.ctx.buffer(data.tobytes())
        vao  = self.ctx.vertex_array(prog, [(vbo, "2f 4f", "in_vert", "in_color_alpha")])
        vao.render(moderngl.TRIANGLE_FAN)
        vao.release()
        vbo.release()

    def _draw_disc_glow(
        self,
        pos:      tuple[float, float],
        radius_m: float,
        color:    tuple[int, int, int],
        prog,
        layers:   int   = 6,
        min_px:   float = 0.0,
    ) -> None:
        """Renderiza halo suave ao redor do corpo e o disco sólido por cima."""
        base_r = max(radius_m, min_px / self._zoom) if min_px > 0.0 else radius_m
        for i in range(layers, 0, -1):
            r_extra = base_r * (1 + i * 0.5)
            alpha   = 0.08 * (1 - i / (layers + 1))
            self._draw_disc(pos, r_extra, color, prog, alpha=alpha, min_px=0.0)
        self._draw_disc(pos, base_r, color, prog, alpha=1.0, min_px=0.0)

    # ── Pipeline C: Sobreposição do HUD ───────────────────────────────────────

    def _render_hud(self, state: SimulationState) -> None:
        fps        = self.clock.get_fps()
        zoom_ratio = self._zoom / self.cfg.pixels_per_meter
        sim_years  = state.sim_time / 365.25
        mode       = self._current_scale_mode()
        overlay    = self._current_overlay_mode()

        lines = [
            f"FPS:    {fps:5.1f}",
            f"Tempo:  {state.sim_time:8.2f} d ({sim_years:.2f} anos)",
            f"Vel.:   {self._time_scale:6.2f}x",
            f"Zoom:   {zoom_ratio:5.2f}x",
            f"Pan:    ({self._pan_x:+.2f}, {self._pan_y:+.2f}) UA",
            f"Ref.:   {overlay['label']} (O)",
            f"Grade:  {'ON' if self._show_grid else 'OFF'} (G)",
            f"Escala: {mode['label']} (S)",
        ]

        # Magnitude em tempo real do desvio |r_perturbado - r_analitico|
        pert_lines: list[str] = []
        for body in state.bodies:
            delta = getattr(body, "perturbation_delta", None)
            if delta is not None:
                dr = math.hypot(delta[0], delta[1])
                pert_lines.append(f"  {body.label:<7s} {dr:.2e} UA")

        if pert_lines:
            lines.append("")
            lines.append("|delta r| (N-corpos vs 2-corpos):")
            lines.extend(pert_lines)

        lines.extend([
            "",
            "SCROLL/+−  zoom",
            "MMB drag   mover câmera",
            "LMB drag   lançar sonda",
            "< >        desacel./acelerar",
            "O          refs / rastros",
            "G          grade espacial",
            "S          modo de escala",
            "SPACE      pausar",
            "R          reiniciar",
            "<- ->      avançar/voltar passo",
            "ESC        sair",
        ])

        line_h         = 18
        paused_h       = 24 if self._paused else 0
        slingshot_text = self._slingshot_label()
        sling_h        = 20 if slingshot_text else 0

        hud_h = paused_h + sling_h + len(lines) * line_h + 20
        hud_w = 340

        surf = pygame.Surface((hud_w, hud_h), pygame.SRCALPHA)
        surf.fill((0, 0, 0, 0))

        y = 10
        if self._paused:
            txt = self.font_bold.render("PAUSADO", True, (255, 200, 50))
            surf.blit(txt, (10, y))
            y += paused_h

        if slingshot_text:
            txt = self.font_bold.render(slingshot_text, True, (100, 220, 255))
            surf.blit(txt, (10, y))
            y += sling_h

        for line in lines:
            txt = self.font.render(line, True, (170, 170, 170))
            surf.blit(txt, (10, y))
            y += line_h

        self._draw_scale_bar()
        self._blit_surface_to_hud(surf, hud_w, hud_h)

    def _slingshot_label(self) -> str:
        """Retorna o texto de velocidade de lançamento durante o arraste do estilingue."""
        if self._slingshot_start is None or self._slingshot_end is None:
            return ""
        sx, sy = self._slingshot_start
        ex, ey = self._slingshot_end
        vx = (sx - ex) * 2.0
        vy = (sy - ey) * 2.0
        return f"Vel. lanc.: {math.hypot(vx, vy):.2f} UA/d"

    def _blit_surface_to_hud(self, surf: pygame.Surface, hud_w: int, hud_h: int) -> None:
        """Envia a Surface do pygame como textura OpenGL e renderiza o HUD."""
        raw = pygame.image.tostring(surf, "RGBA", False)
        tex = self.ctx.texture((hud_w, hud_h), 4, data=raw)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        tw = hud_w / self._screen_w * 2.0
        th = hud_h / self._screen_h * 2.0
        x0, y0 = -1.0,      1.0
        x1, y1 =  x0 + tw,  y0 - th

        quad = np.array([
            x0, y0,  0.0, 0.0,
            x1, y0,  1.0, 0.0,
            x0, y1,  0.0, 1.0,
            x1, y1,  1.0, 1.0,
        ], dtype="f4")

        vbo = self.ctx.buffer(quad.tobytes())
        vao = self.ctx.vertex_array(self.ui_prog, [(vbo, "2f 2f", "in_vert", "in_uv")])
        self.ui_prog["u_tex"] = 0
        tex.use(location=0)
        vao.render(moderngl.TRIANGLE_STRIP)

        vao.release()
        vbo.release()
        tex.release()

    def _draw_scale_bar(self) -> None:
        """Desenha uma barra de referência de 1 UA no canto inferior esquerdo do mundo."""
        cx = self._screen_w / 2.0
        cy = self._screen_h / 2.0
        x0 = self._pan_x - cx / self._zoom + 0.3
        y0 = self._pan_y - cy / self._zoom + 0.5
        x1 = x0 + 1.0

        col   = [0.67, 0.67, 0.67, 1.0]
        verts = np.array([x0, y0, *col, x1, y0, *col], dtype="f4")
        self._draw_line_strip(verts)