"""
physics_engine.py
-----------------
Motor físico principal responsável pela dinâmica gravitacional de N-corpos
no plano orbital (2D) utilizando referencial heliocêntrico não-rotativo.

Etapa 4:
  - Condições iniciais realistas da Época J2000.0 (varpi e M0) para todos os
    8 planetas, inicializando posições e velocidades heliocêntricas em t = 0
    a partir das componentes polares v_r e v_theta (Eqs. 2.52 e 2.55 do TCC).
  - Solução analítica não-perturbada exclusivamente pela Equação do Centro
    truncada em terceira ordem na excentricidade, O(e^4), com fase inicial M0
    e rotação orbital (varpi - M0).
  - Integrador RKF45 (Runge-Kutta-Fehlberg 4(5)) próprio com controle
    adaptativo de passo e tolerâncias rtol=1e-10 e atol=1e-12.
  - Monitoramento das invariantes físicas no referencial do centro de massa:
      * compute_conserved_quantities() -> (E_tot, Hz_tot)
      * compute_conservation_errors()  -> (erro_rel_E, erro_rel_Hz)
  - Exposição em cada BodyState de:
      * body.position              : posição numérica perturbada r_pert(t)
      * body.velocity              : velocidade numérica heliocêntrica (vx, vy)
      * body.unperturbed_position  : posição analítica de 2 corpos r_unpert(t)
      * body.perturbation_delta    : desvio vetorial delta_r(t) = r_pert - r_unpert
      * body.unperturbed_trail     : histórico de posições da órbita analítica
      * body.orbit_rotation        : ângulo de rotação orbital (varpi - M0)

SISTEMA DE UNIDADES (Canônico Astrodinâmico)
--------------------------------------------
    distância   : unidades astronômicas (UA)
    tempo       : dias
    massa       : massas solares (Msun), com Sol = 1.0
    velocidade  : UA / dia
    aceleração  : UA / dia^2
    G           : UA^3 * Msun^-1 * dia^-2
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

from graphics_engine import (
    BodyState,
    CentralMassState,
    EngineConfig,
    GridState,
    SimulationState,
    ViewBounds,
)


# ---------------------------------------------------------------------------
# Catálogo planetário (Época J2000.0) — fonte única de parâmetros orbitais.
#
# Cada entrada segue o formato:
#     (
#         label,
#         color,
#         physical_radius_au,   # Raio REAL -> usado apenas na física/colisões
#         visual_radius_au,     # Raio EXAGERADO -> usado apenas na renderização
#         semi_major_axis_au,   # Semieixo maior a (UA)
#         eccentricity,         # Excentricidade e (adimensional, 0 <= e < 1)
#         varpi_deg,            # Longitude do periélio varpi (graus)
#         m0_deg,               # Anomalia média inicial M0 em J2000.0 (graus)
#         mass_solar,           # Massa m (Msun)
#     )
# ---------------------------------------------------------------------------

_PLANET_DATA: list[
    tuple[
        str,
        tuple[int, int, int],
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    ]
] = [
    # label      color              phys_r_au   vis_r  a_au       e         varpi_deg  m0_deg   mass_solar
    ("Mercury", (160, 160, 160), 1.6308e-5, 0.030,  0.387098, 0.205630,  77.456,   174.796, 1.6601368e-7),
    ("Venus",   (210, 180, 140), 4.0454e-5, 0.050,  0.723332, 0.006772, 131.533,    50.116, 2.4478383e-6),
    ("Earth",   (100, 200, 255), 4.2588e-5, 0.055,  1.000000, 0.016709, 102.947,   358.617, 3.0034896e-6),
    ("Mars",    (240, 100,  80), 2.2657e-5, 0.045,  1.523662, 0.093412, 336.041,    19.373, 3.2271514e-7),
    ("Jupiter", (230, 190, 160), 4.6733e-4, 0.130,  5.203363, 0.048393,  14.753,    20.020, 9.5479192e-4),
    ("Saturn",  (225, 200, 145), 3.8926e-4, 0.115,  9.537070, 0.054151,  92.432,   317.020, 2.8588598e-4),
    ("Uranus",  (140, 220, 230), 1.6953e-4, 0.090, 19.19126,  0.047168, 170.964,   142.239, 4.3662440e-5),
    ("Neptune", ( 80, 120, 245), 1.6459e-4, 0.088, 30.06896,  0.008585,  44.971,   256.228, 5.1513890e-5),
]


# ---------------------------------------------------------------------------
# Constantes físicas e numéricas (UA, dia, Msun)
# ---------------------------------------------------------------------------

_G: float = 0.0002959122082855911  # Constante gravitacional em UA^3 / (Msun * dia^2)
_SUN_MASS: float = 1.0             # Massa solar (Msun)

_SUN_PHYSICAL_RADIUS_AU: float = 4.6525e-3
_SUN_VISUAL_RADIUS_AU: float = 0.25

_TRAIL_MAX: int = 500
_TWO_PI: float = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Quadro de Butcher do método RKF45 (Runge-Kutta-Fehlberg 4(5))
# e parâmetros do controle adaptativo de passo (Capítulo 3 do TCC)
# ---------------------------------------------------------------------------

# Coeficientes de acoplamento entre estágios (b_ij)
_A21 = 1.0 / 4.0

_A31 = 3.0 / 32.0
_A32 = 9.0 / 32.0

_A41 = 1932.0 / 2197.0
_A42 = -7200.0 / 2197.0
_A43 = 7296.0 / 2197.0

_A51 = 439.0 / 216.0
_A52 = -8.0
_A53 = 3680.0 / 513.0
_A54 = -845.0 / 4104.0

_A61 = -8.0 / 27.0
_A62 = 2.0
_A63 = -3544.0 / 2565.0
_A64 = 1859.0 / 4104.0
_A65 = -11.0 / 40.0

# Pesos da solução de 5ª ordem (c_i, utilizados na extrapolação local)
_B5_1 = 16.0 / 135.0
_B5_3 = 6656.0 / 12825.0
_B5_4 = 28561.0 / 56430.0
_B5_5 = -9.0 / 50.0
_B5_6 = 2.0 / 55.0

# Pesos da estimativa de erro embutido (c_i - c*_i)
_E1 = 1.0 / 360.0
_E3 = -128.0 / 4275.0
_E4 = -2197.0 / 75240.0
_E5 = 1.0 / 50.0
_E6 = 2.0 / 55.0

# Parâmetros do controlador adaptativo de passo
_RKF_RTOL: float = 1e-10
_RKF_ATOL: float = 1e-12
_RKF_SAFETY: float = 0.85
_RKF_MIN_FACTOR: float = 0.1
_RKF_MAX_FACTOR: float = 5.0
_RKF_H_INIT: float = 0.1      # Magnitude inicial do sub-passo interno (dias)
_RKF_H_MIN: float = 1e-9      # Magnitude mínima permitida para o sub-passo (dias)
_RKF_H_MAX: float = 10.0      # Magnitude máxima permitida para o sub-passo (dias)
_RKF_MAX_SUBSTEPS: int = 10_000


class PhysicsEngine:
    """
    Gerencia a mecânica orbital heliocêntrica de N-corpos utilizando o método
    adaptativo RKF45, em paralelo com a solução analítica não-perturbada de
    dois corpos via Equação do Centro (Época J2000.0).
    """

    def __init__(
        self,
        config: EngineConfig,
        rtol: float = _RKF_RTOL,
        atol: float = _RKF_ATOL,
        perturbations_enabled: bool = True,
    ) -> None:
        self.cfg = config
        self.rtol = rtol
        self.atol = atol
        self.perturbations_enabled = perturbations_enabled

        self.sim_time: float = 0.0
        self._h: float = _RKF_H_INIT

        # Diagnósticos leves atualizados a cada chamada de step()
        self.last_substeps: int = 0
        self.last_rejections: int = 0

        # Invariantes iniciais (definidas em _build_bodies)
        self.initial_energy: float = 0.0
        self.initial_angular_momentum: float = 0.0

        self._build_bodies()

    # ------------------------------------------------------------------
    # Interface pública
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        Reinicia a simulação para as condições iniciais da Época J2000.0 (t = 0).
        """
        self.sim_time = 0.0
        self._h = _RKF_H_INIT
        self.last_substeps = 0
        self.last_rejections = 0
        self._build_bodies()

    def step(
        self,
        dt: float,
        view_bounds: Optional[ViewBounds] = None,
    ) -> SimulationState:
        """
        Avança a simulação física por um intervalo dt (em dias de simulação).

        Suporta integração para frente (dt > 0) e para trás (dt < 0) via RKF45
        adaptativo e, em seguida, atualiza a posição analítica não-perturbada,
        o vetor de desvio e o rastro analítico de cada planeta no novo instante.
        """

        if dt != 0.0:
            actual_dt = self._integrate(dt)
            self.sim_time += actual_dt
            self._update_unperturbed_references(append_trail=True)

        return SimulationState(
            central_mass=self.central_mass,
            grid=self.grid,
            bodies=self.bodies,
            sim_time=self.sim_time,
        )

    def compute_conserved_quantities(self) -> tuple[float, float]:
        """
        Calcula a Energia Mecânica Total (E) e o Momento Angular Total (H_z)
        do sistema de N-corpos no referencial inercial do centro de massa
        (baricêntrico), reconstruído exatamente a partir das coordenadas
        heliocêntricas integradas:

            R_0 = -(1 / M_tot) * sum_{i=1}^{N-1} m_i * r_i
            V_0 = -(1 / M_tot) * sum_{i=1}^{N-1} m_i * v_i
            R_i = r_i + R_0,    V_i = v_i + V_0

        Retorna
        -------
        (E_tot, Hz_tot) nas unidades canônicas:
            E_tot  : Msun * UA^2 / dia^2
            Hz_tot : Msun * UA^2 / dia
        """

        m_sun = self.sun_mass
        n = len(self.bodies)

        total_mass = m_sun
        sum_mx = 0.0
        sum_my = 0.0
        sum_mvx = 0.0
        sum_mvy = 0.0

        for i in range(n):
            mi = self.bodies[i].mass
            xi, yi = self.bodies[i].position
            vxi, vyi = self._velocities[i]

            total_mass += mi
            sum_mx += mi * xi
            sum_my += mi * yi
            sum_mvx += mi * vxi
            sum_mvy += mi * vyi

        # Posição e velocidade do Sol no referencial baricêntrico (CM em repouso)
        x_sun = -sum_mx / total_mass
        y_sun = -sum_my / total_mass
        vx_sun = -sum_mvx / total_mass
        vy_sun = -sum_mvy / total_mass

        # Contribuição do Sol para a energia cinética e momento angular total
        kinetic = 0.5 * m_sun * (vx_sun * vx_sun + vy_sun * vy_sun)
        hz_tot = m_sun * (x_sun * vy_sun - y_sun * vx_sun)
        potential = 0.0

        for i in range(n):
            mi = self.bodies[i].mass
            xi, yi = self.bodies[i].position
            vxi, vyi = self._velocities[i]

            # Posição e velocidade baricêntricas do planeta i
            rx_i = xi + x_sun
            ry_i = yi + y_sun
            vx_i = vxi + vx_sun
            vy_i = vyi + vy_sun

            kinetic += 0.5 * mi * (vx_i * vx_i + vy_i * vy_i)
            hz_tot += mi * (rx_i * vy_i - ry_i * vx_i)

            # Energia potencial Sol <-> planeta i (|R_i - R_0| = |r_i|)
            r_sun_i = math.hypot(xi, yi)
            if r_sun_i > 0.0:
                potential -= _G * m_sun * mi / r_sun_i

            # Energia potencial planeta i <-> planeta j (|R_j - R_i| = |r_j - r_i|)
            if self.perturbations_enabled:
                for j in range(i + 1, n):
                    mj = self.bodies[j].mass
                    xj, yj = self.bodies[j].position
                    r_ij = math.hypot(xj - xi, yj - yi)
                    if r_ij > 0.0:
                        potential -= _G * mi * mj / r_ij

        e_tot = kinetic + potential
        return e_tot, hz_tot

    def compute_conservation_errors(self) -> tuple[float, float]:
        """
        Calcula os erros relativos instantâneos de conservação da Energia
        Mecânica Total e do Momento Angular Total em relação a t = 0:

            erro_rel_E  = |(E(t)  - E(0))  / E(0)|
            erro_rel_Hz = |(Hz(t) - Hz(0)) / Hz(0)|
        """

        e_curr, hz_curr = self.compute_conserved_quantities()

        err_e = (
            abs((e_curr - self.initial_energy) / self.initial_energy)
            if self.initial_energy != 0.0
            else 0.0
        )
        err_hz = (
            abs((hz_curr - self.initial_angular_momentum) / self.initial_angular_momentum)
            if self.initial_angular_momentum != 0.0
            else 0.0
        )
        return err_e, err_hz

    # ------------------------------------------------------------------
    # Inicialização dos corpos (Época J2000.0)
    # ------------------------------------------------------------------

    def _build_bodies(self) -> None:
        """
        Constrói ou reconstrói todos os corpos da simulação a partir de
        _PLANET_DATA usando os elementos orbitais da Época J2000.0:

            theta_0 = M_0 + Equação_do_Centro(M_0)
            r_0     = a * (1 - e^2) / (1 + e * cos(theta_0))
            phi_0   = theta_0 + (varpi - M_0)

            h       = sqrt(mu * a * (1 - e^2))
            v_r0    = (mu / h) * e * sin(theta_0)
            v_th0   = (mu / h) * (1 + e * cos(theta_0))

        em que mu = G * (M_sun + m_i) é o parâmetro gravitacional reduzido.
        """

        self.central_mass = CentralMassState(
            x_m=0.0,
            y_m=0.0,
            radius_m=_SUN_VISUAL_RADIUS_AU,
            color=(255, 210, 30),
        )
        self.central_mass.physical_radius_au = _SUN_PHYSICAL_RADIUS_AU

        self.sun_mass = _SUN_MASS
        self.sun_physical_radius_au = _SUN_PHYSICAL_RADIUS_AU

        self.grid = GridState(
            horizontal_lines=[],
            vertical_lines=[],
            color=(40, 100, 80),
        )

        self.bodies: list[BodyState] = []
        self._velocities: list[list[float]] = []

        for (
            label,
            color,
            physical_r,
            visual_r,
            a,
            e,
            varpi_deg,
            m0_deg,
            mass,
        ) in _PLANET_DATA:
            varpi = math.radians(varpi_deg)
            m0 = math.radians(m0_deg)
            orbit_rotation = varpi - m0

            mu = _G * (_SUN_MASS + mass)
            mean_motion = math.sqrt(mu / (a ** 3))

            # Posição inicial em t = 0 via Equação do Centro
            e2 = e * e
            e3 = e2 * e
            eq_centro0 = (
                (2.0 * e - 0.25 * e3) * math.sin(m0)
                + 1.25 * e2 * math.sin(2.0 * m0)
                + (13.0 / 12.0) * e3 * math.sin(3.0 * m0)
            )
            theta0 = m0 + eq_centro0
            r0 = a * (1.0 - e2) / (1.0 + e * math.cos(theta0))
            phi0 = theta0 + orbit_rotation

            cos_phi0 = math.cos(phi0)
            sin_phi0 = math.sin(phi0)
            initial_pos = (r0 * cos_phi0, r0 * sin_phi0)

            # Velocidade inicial em t = 0 (Eqs. 2.52 e 2.55 do TCC)
            h_spec = math.sqrt(mu * a * (1.0 - e2))
            vr0 = (mu / h_spec) * e * math.sin(theta0)
            vtheta0 = (mu / h_spec) * (1.0 + e * math.cos(theta0))

            vx0 = vr0 * cos_phi0 - vtheta0 * sin_phi0
            vy0 = vr0 * sin_phi0 + vtheta0 * cos_phi0

            body = BodyState(
                label=label,
                color=color,
                radius_m=visual_r,
                position=initial_pos,
                trail=deque(
                    [initial_pos],
                    maxlen=_TRAIL_MAX,
                ),
            )
            body.mass = mass
            body.physical_radius_au = physical_r
            body.velocity = (vx0, vy0)

            # Elementos keplerianos imutáveis do problema de dois corpos
            body.semi_major_axis_au = a
            body.eccentricity = e
            body.varpi = varpi
            body.mean_anomaly_0 = m0
            body.orbit_rotation = orbit_rotation
            body.mu = mu
            body.mean_motion = mean_motion

            # Campos de comparação (em t = 0, posição perturbada == analítica)
            body.unperturbed_position = initial_pos
            body.perturbation_delta = (0.0, 0.0)
            body.unperturbed_trail = deque(
                [initial_pos],
                maxlen=_TRAIL_MAX,
            )

            self.bodies.append(body)
            self._velocities.append([vx0, vy0])

        # Registra as invariantes iniciais do sistema em t = 0
        self.initial_energy, self.initial_angular_momentum = (
            self.compute_conserved_quantities()
        )

    # ------------------------------------------------------------------
    # Solução analítica não-perturbada (Problema de Dois Corpos)
    # ------------------------------------------------------------------

    @staticmethod
    def solve_equation_of_center_position(
        a: float,
        e: float,
        varpi: float,
        m0: float,
        mean_motion: float,
        t: float,
    ) -> tuple[float, float]:
        """
        Calcula a posição cartesiana analítica de dois corpos (x, y) no
        instante `t` (dias desde J2000.0) usando a expansão em série da
        Equação do Centro truncada em O(e^4), conforme a Eq. (2.92) / (B.48):

            M(t)     = (M_0 + n * t) mod (2*pi)
            theta(t) = M + (2e - (1/4)e^3)*sin(M)
                         + (5/4)e^2*sin(2M)
                         + (13/12)e^3*sin(3M)
            r(theta) = a * (1 - e^2) / (1 + e * cos(theta))
            phi(t)   = theta + (varpi - M_0)
        """

        m = (m0 + mean_motion * t) % _TWO_PI
        e2 = e * e
        e3 = e2 * e

        eq_centro = (
            (2.0 * e - 0.25 * e3) * math.sin(m)
            + 1.25 * e2 * math.sin(2.0 * m)
            + (13.0 / 12.0) * e3 * math.sin(3.0 * m)
        )
        theta = m + eq_centro
        r = a * (1.0 - e2) / (1.0 + e * math.cos(theta))
        phi = theta + (varpi - m0)

        return (r * math.cos(phi), r * math.sin(phi))

    def evaluate_unperturbed_position(
        self,
        body: BodyState,
        t: float,
    ) -> tuple[float, float]:
        """
        Avalia a posição analítica não-perturbada do planeta `body` no
        instante `t` via Equação do Centro.
        """

        return self.solve_equation_of_center_position(
            body.semi_major_axis_au,
            body.eccentricity,
            body.varpi,
            body.mean_anomaly_0,
            body.mean_motion,
            t,
        )

    def _update_unperturbed_references(self, append_trail: bool = True) -> None:
        """
        Sincroniza a posição analítica não-perturbada, o vetor de desvio
        delta_r(t) = r_perturbado(t) - r_nao_perturbado(t) e o rastro
        analítico de cada planeta com o tempo atual `self.sim_time`.
        """

        t = self.sim_time
        for body in self.bodies:
            ux, uy = self.evaluate_unperturbed_position(body, t)
            px, py = body.position

            body.unperturbed_position = (ux, uy)
            body.perturbation_delta = (px - ux, py - uy)

            if append_trail:
                body.unperturbed_trail.append((ux, uy))

    # ------------------------------------------------------------------
    # Cálculo das acelerações heliocêntricas (Eq. 3.18 do TCC)
    # ------------------------------------------------------------------

    def _calculate_accelerations(
        self,
        positions: list[tuple[float, float]],
    ) -> tuple[list[float], list[float]]:
        """
        Calcula as acelerações gravitacionais heliocêntricas exatas para
        um conjunto arbitrário de posições sem alterar o estado do motor:

            a_i = -G*(M_sun + m_i)/r_i^3 * r_i
                  + sum_{j != i} G*m_j * ( (r_j - r_i)/|r_j - r_i|^3 - r_j/r_j^3 )

        Quando `self.perturbations_enabled` é False, avalia-se apenas o
        termo central de dois corpos.
        """

        n = len(positions)

        ax = [0.0] * n
        ay = [0.0] * n

        # Contribuição individual de cada planeta para a aceleração reflexa do Sol:
        #     a_indireto_k = -(G * m_k / r_k^3) * r_k
        indirect_self_x = [0.0] * n
        indirect_self_y = [0.0] * n
        total_indirect_x = 0.0
        total_indirect_y = 0.0

        # --------------------------------------------------------------
        # 1. Atração central primária (dois corpos):
        #        a_{i, central} = -G * (M_sun + m_i) / r_i^3 * r_i
        # --------------------------------------------------------------
        for i in range(n):
            xi, yi = positions[i]
            r2_sun = xi * xi + yi * yi
            if r2_sun == 0.0:
                continue

            mi = self.bodies[i].mass
            r_sun = math.sqrt(r2_sun)
            inv_r3 = _G / (r2_sun * r_sun)

            fac_central = (self.sun_mass + mi) * inv_r3
            ax[i] -= fac_central * xi
            ay[i] -= fac_central * yi

            if self.perturbations_enabled:
                ind_x = -mi * inv_r3 * xi
                ind_y = -mi * inv_r3 * yi
                indirect_self_x[i] = ind_x
                indirect_self_y[i] = ind_y
                total_indirect_x += ind_x
                total_indirect_y += ind_y

        if not self.perturbations_enabled:
            return ax, ay

        # --------------------------------------------------------------
        # 2. Perturbação indireta (aceleração reflexa do Sol):
        #        a_{i, indireto} = -sum_{k != i} (G * m_k / r_k^3) * r_k
        #                        = a_indireto_total + (G * m_i / r_i^3) * r_i
        # --------------------------------------------------------------
        for i in range(n):
            ax[i] += total_indirect_x - indirect_self_x[i]
            ay[i] += total_indirect_y - indirect_self_y[i]

        # --------------------------------------------------------------
        # 3. Perturbação direta (atração gravitacional mútua entre planetas):
        #        a_{i, direto} = sum_{j != i} G * m_j * (r_j - r_i) / |r_j - r_i|^3
        # --------------------------------------------------------------
        for i in range(n):
            xi, yi = positions[i]
            mi = self.bodies[i].mass

            for j in range(i + 1, n):
                xj, yj = positions[j]
                dx = xj - xi
                dy = yj - yi

                r2 = dx * dx + dy * dy
                if r2 == 0.0:
                    continue

                r = math.sqrt(r2)
                inv_r3 = _G / (r2 * r)

                fac_i = self.bodies[j].mass * inv_r3
                ax[i] += dx * fac_i
                ay[i] += dy * fac_i

                fac_j = mi * inv_r3
                ax[j] -= dx * fac_j
                ay[j] -= dy * fac_j

        return ax, ay

    # ------------------------------------------------------------------
    # Integração adaptativa via RKF45
    # ------------------------------------------------------------------

    def _rkf45_trial_step(
        self,
        positions: list[tuple[float, float]],
        velocities: list[tuple[float, float]],
        h: float,
    ) -> tuple[
        list[tuple[float, float]],
        list[tuple[float, float]],
        float,
    ]:
        """
        Executa uma tentativa de passo RKF45 de tamanho com sinal `h`.

        Retorna
        -------
        new_positions, new_velocities:
            Estado candidato de 5ª ordem para todos os planetas (extrapolação local).
        err_norm:
            Erro escalar adimensional pela norma do máximo (Eq. 3.16 do TCC):
                epsilon = max_j ( |e_j| / (atol + |y_j| * rtol) )
            Valores <= 1.0 indicam que o passo atende às tolerâncias (rtol, atol).
        """

        n = len(positions)

        # Estágio 1: k1 = f(Y)
        ax1, ay1 = self._calculate_accelerations(positions)
        k1_x = [v[0] for v in velocities]
        k1_y = [v[1] for v in velocities]
        k1_vx = ax1
        k1_vy = ay1

        # Estágio 2: k2 = f(Y + h * a21 * k1)
        pos2 = [
            (
                positions[i][0] + h * (_A21 * k1_x[i]),
                positions[i][1] + h * (_A21 * k1_y[i]),
            )
            for i in range(n)
        ]
        vel2 = [
            (
                velocities[i][0] + h * (_A21 * k1_vx[i]),
                velocities[i][1] + h * (_A21 * k1_vy[i]),
            )
            for i in range(n)
        ]
        ax2, ay2 = self._calculate_accelerations(pos2)
        k2_x = [v[0] for v in vel2]
        k2_y = [v[1] for v in vel2]
        k2_vx = ax2
        k2_vy = ay2

        # Estágio 3: k3 = f(Y + h * (a31*k1 + a32*k2))
        pos3 = [
            (
                positions[i][0] + h * (_A31 * k1_x[i] + _A32 * k2_x[i]),
                positions[i][1] + h * (_A31 * k1_y[i] + _A32 * k2_y[i]),
            )
            for i in range(n)
        ]
        vel3 = [
            (
                velocities[i][0] + h * (_A31 * k1_vx[i] + _A32 * k2_vx[i]),
                velocities[i][1] + h * (_A31 * k1_vy[i] + _A32 * k2_vy[i]),
            )
            for i in range(n)
        ]
        ax3, ay3 = self._calculate_accelerations(pos3)
        k3_x = [v[0] for v in vel3]
        k3_y = [v[1] for v in vel3]
        k3_vx = ax3
        k3_vy = ay3

        # Estágio 4: k4 = f(Y + h * (a41*k1 + a42*k2 + a43*k3))
        pos4 = [
            (
                positions[i][0]
                + h * (_A41 * k1_x[i] + _A42 * k2_x[i] + _A43 * k3_x[i]),
                positions[i][1]
                + h * (_A41 * k1_y[i] + _A42 * k2_y[i] + _A43 * k3_y[i]),
            )
            for i in range(n)
        ]
        vel4 = [
            (
                velocities[i][0]
                + h * (_A41 * k1_vx[i] + _A42 * k2_vx[i] + _A43 * k3_vx[i]),
                velocities[i][1]
                + h * (_A41 * k1_vy[i] + _A42 * k2_vy[i] + _A43 * k3_vy[i]),
            )
            for i in range(n)
        ]
        ax4, ay4 = self._calculate_accelerations(pos4)
        k4_x = [v[0] for v in vel4]
        k4_y = [v[1] for v in vel4]
        k4_vx = ax4
        k4_vy = ay4

        # Estágio 5: k5 = f(Y + h * (a51*k1 + a52*k2 + a53*k3 + a54*k4))
        pos5 = [
            (
                positions[i][0]
                + h * (
                    _A51 * k1_x[i]
                    + _A52 * k2_x[i]
                    + _A53 * k3_x[i]
                    + _A54 * k4_x[i]
                ),
                positions[i][1]
                + h * (
                    _A51 * k1_y[i]
                    + _A52 * k2_y[i]
                    + _A53 * k3_y[i]
                    + _A54 * k4_y[i]
                ),
            )
            for i in range(n)
        ]
        vel5 = [
            (
                velocities[i][0]
                + h * (
                    _A51 * k1_vx[i]
                    + _A52 * k2_vx[i]
                    + _A53 * k3_vx[i]
                    + _A54 * k4_vx[i]
                ),
                velocities[i][1]
                + h * (
                    _A51 * k1_vy[i]
                    + _A52 * k2_vy[i]
                    + _A53 * k3_vy[i]
                    + _A54 * k4_vy[i]
                ),
            )
            for i in range(n)
        ]
        ax5, ay5 = self._calculate_accelerations(pos5)
        k5_x = [v[0] for v in vel5]
        k5_y = [v[1] for v in vel5]
        k5_vx = ax5
        k5_vy = ay5

        # Estágio 6: k6 = f(Y + h * (a61*k1 + a62*k2 + a63*k3 + a64*k4 + a65*k5))
        pos6 = [
            (
                positions[i][0]
                + h * (
                    _A61 * k1_x[i]
                    + _A62 * k2_x[i]
                    + _A63 * k3_x[i]
                    + _A64 * k4_x[i]
                    + _A65 * k5_x[i]
                ),
                positions[i][1]
                + h * (
                    _A61 * k1_y[i]
                    + _A62 * k2_y[i]
                    + _A63 * k3_y[i]
                    + _A64 * k4_y[i]
                    + _A65 * k5_y[i]
                ),
            )
            for i in range(n)
        ]
        vel6 = [
            (
                velocities[i][0]
                + h * (
                    _A61 * k1_vx[i]
                    + _A62 * k2_vx[i]
                    + _A63 * k3_vx[i]
                    + _A64 * k4_vx[i]
                    + _A65 * k5_vx[i]
                ),
                velocities[i][1]
                + h * (
                    _A61 * k1_vy[i]
                    + _A62 * k2_vy[i]
                    + _A63 * k3_vy[i]
                    + _A64 * k4_vy[i]
                    + _A65 * k5_vy[i]
                ),
            )
            for i in range(n)
        ]
        ax6, ay6 = self._calculate_accelerations(pos6)
        k6_x = [v[0] for v in vel6]
        k6_y = [v[1] for v in vel6]
        k6_vx = ax6
        k6_vy = ay6

        # Combina os estágios na solução de 5ª ordem e calcula a norma do erro
        new_positions: list[tuple[float, float]] = []
        new_velocities: list[tuple[float, float]] = []

        err_max = 0.0
        rtol = self.rtol
        atol = self.atol

        for i in range(n):
            x, y = positions[i]
            vx, vy = velocities[i]

            nx = x + h * (
                _B5_1 * k1_x[i]
                + _B5_3 * k3_x[i]
                + _B5_4 * k4_x[i]
                + _B5_5 * k5_x[i]
                + _B5_6 * k6_x[i]
            )
            ny = y + h * (
                _B5_1 * k1_y[i]
                + _B5_3 * k3_y[i]
                + _B5_4 * k4_y[i]
                + _B5_5 * k5_y[i]
                + _B5_6 * k6_y[i]
            )
            nvx = vx + h * (
                _B5_1 * k1_vx[i]
                + _B5_3 * k3_vx[i]
                + _B5_4 * k4_vx[i]
                + _B5_5 * k5_vx[i]
                + _B5_6 * k6_vx[i]
            )
            nvy = vy + h * (
                _B5_1 * k1_vy[i]
                + _B5_3 * k3_vy[i]
                + _B5_4 * k4_vy[i]
                + _B5_5 * k5_vy[i]
                + _B5_6 * k6_vy[i]
            )

            ex = h * (
                _E1 * k1_x[i]
                + _E3 * k3_x[i]
                + _E4 * k4_x[i]
                + _E5 * k5_x[i]
                + _E6 * k6_x[i]
            )
            ey = h * (
                _E1 * k1_y[i]
                + _E3 * k3_y[i]
                + _E4 * k4_y[i]
                + _E5 * k5_y[i]
                + _E6 * k6_y[i]
            )
            evx = h * (
                _E1 * k1_vx[i]
                + _E3 * k3_vx[i]
                + _E4 * k4_vx[i]
                + _E5 * k5_vx[i]
                + _E6 * k6_vx[i]
            )
            evy = h * (
                _E1 * k1_vy[i]
                + _E3 * k3_vy[i]
                + _E4 * k4_vy[i]
                + _E5 * k5_vy[i]
                + _E6 * k6_vy[i]
            )

            sc_x = atol + abs(x) * rtol
            sc_y = atol + abs(y) * rtol
            sc_vx = atol + abs(vx) * rtol
            sc_vy = atol + abs(vy) * rtol

            err_max = max(
                err_max,
                abs(ex) / sc_x,
                abs(ey) / sc_y,
                abs(evx) / sc_vx,
                abs(evy) / sc_vy,
            )

            new_positions.append((nx, ny))
            new_velocities.append((nvx, nvy))

        return new_positions, new_velocities, err_max

    def _integrate(self, dt: float) -> float:
        """
        Avança o sistema completo de N-corpos ao longo do intervalo `dt`
        utilizando sub-passos adaptativos do método RKF45.

        Retorna o tempo efetivamente integrado (igual a `dt`, salvo se
        interrompido por `_RKF_MAX_SUBSTEPS` ou lista de corpos vazia).
        """

        if not self.bodies:
            return 0.0

        direction = 1.0 if dt > 0.0 else -1.0
        t_remaining = abs(dt)
        t_integrated = 0.0
        completed_full_dt = True

        substeps = 0
        rejections = 0

        while t_remaining > 1e-15:
            if not self.bodies:
                completed_full_dt = False
                break

            if substeps >= _RKF_MAX_SUBSTEPS:
                print(
                    f"[physics] Aviso: RKF45 atingiu o limite de sub-passos "
                    f"({_RKF_MAX_SUBSTEPS}) com {t_remaining:.3e} dias restantes"
                )
                completed_full_dt = False
                break

            h_mag = min(self._h, _RKF_H_MAX)
            clipped = False
            if h_mag >= t_remaining:
                h_mag = t_remaining
                clipped = True

            positions = [body.position for body in self.bodies]
            velocities = [tuple(v) for v in self._velocities]

            new_pos, new_vel, err_norm = self._rkf45_trial_step(
                positions,
                velocities,
                direction * h_mag,
            )

            if err_norm <= 1.0 or h_mag <= _RKF_H_MIN:
                # Passo aceito
                for i, body in enumerate(self.bodies):
                    body.position = new_pos[i]
                    vx, vy = new_vel[i]
                    self._velocities[i] = [vx, vy]
                    body.velocity = (vx, vy)

                t_remaining -= h_mag
                t_integrated += h_mag
                substeps += 1

                if direction > 0.0:
                    self._resolve_collisions()

                # Atualiza o tamanho de passo persistente apenas em passos não truncados
                if err_norm > 1.0:
                    self._h = _RKF_H_MIN
                elif not clipped:
                    if err_norm == 0.0:
                        factor = _RKF_MAX_FACTOR
                    else:
                        factor = min(
                            _RKF_MAX_FACTOR,
                            max(_RKF_MIN_FACTOR, _RKF_SAFETY * (err_norm ** -0.2)),
                        )
                    self._h = min(_RKF_H_MAX, max(_RKF_H_MIN, h_mag * factor))
            else:
                # Passo rejeitado: reduz o tamanho de passo e tenta novamente
                rejections += 1
                factor = max(
                    _RKF_MIN_FACTOR,
                    _RKF_SAFETY * (err_norm ** -0.25),
                )
                self._h = max(_RKF_H_MIN, h_mag * factor)

        self.last_substeps = substeps
        self.last_rejections = rejections

        # Registra um ponto no rastro por quadro (e não por sub-passo interno)
        for body in self.bodies:
            body.trail.append(body.position)

        return dt if completed_full_dt else direction * t_integrated

    # ------------------------------------------------------------------
    # Tratamento de colisões
    # ------------------------------------------------------------------

    def _resolve_collisions(self) -> None:
        """
        Detecta e resolve colisões por fusão inelástica utilizando apenas os
        raios físicos reais (nunca o raio visual exagerado `radius_m`).
        """

        absorbed: set[int] = set()

        # Passagem 1: colisão de planeta com o Sol
        sun_r = self.sun_physical_radius_au

        for i, body in enumerate(self.bodies):
            x, y = body.position
            distance_from_sun = math.sqrt(x * x + y * y)

            if distance_from_sun < sun_r + body.physical_radius_au:
                self.sun_mass += body.mass
                absorbed.add(i)
                print(
                    f"[physics] {body.label} absorvido pelo Sol "
                    f"(massa solar atual: {self.sun_mass:.6e} Msun)"
                )

        # Passagem 2: colisões entre planetas
        n = len(self.bodies)

        for i in range(n):
            if i in absorbed:
                continue

            for j in range(i + 1, n):
                if j in absorbed:
                    continue

                bi = self.bodies[i]
                bj = self.bodies[j]

                dx = bj.position[0] - bi.position[0]
                dy = bj.position[1] - bi.position[1]
                dist = math.sqrt(dx * dx + dy * dy)

                if dist >= bi.physical_radius_au + bj.physical_radius_au:
                    continue

                if bj.mass > bi.mass:
                    survivor, victim = bj, bi
                    si, vi = j, i
                else:
                    survivor, victim = bi, bj
                    si, vi = i, j

                total_mass = survivor.mass + victim.mass
                svx, svy = self._velocities[si]
                vvx, vvy = self._velocities[vi]

                new_vx = (svx * survivor.mass + vvx * victim.mass) / total_mass
                new_vy = (svy * survivor.mass + vvy * victim.mass) / total_mass
                self._velocities[si] = [new_vx, new_vy]
                survivor.velocity = (new_vx, new_vy)
                survivor.mass = total_mass
                absorbed.add(vi)

                print(
                    f"[physics] {victim.label} fundiu-se com "
                    f"{survivor.label} "
                    f"(nova massa: {survivor.mass:.6e} Msun)"
                )

        if absorbed:
            for i in sorted(absorbed, reverse=True):
                self.bodies.pop(i)
                self._velocities.pop(i)