# Dinâmica Orbital do Sistema Solar: Dois Corpos vs. N-Corpos (RKF45)

Código-fonte desenvolvido para a monografia **"Dinâmica orbital do Sistema Solar: Uma comparação entre a aproximação kepleriana de dois corpos e o modelo perturbado de N Corpos"**, apresentada ao curso de Bacharelado Interdisciplinar em Ciência e Tecnologia da Universidade Federal do Maranhão (UFMA, 2026).

**Autores:** Marcelo Adriel Camara Almeida e Thales Aymar Fortes de Souza  
**Orientador:** Prof. Dr. Felipe Peixoto Poulis

## Sobre o Projeto

Simulação orbital planar (2D) dos oito planetas do Sistema Solar no referencial heliocêntrico a partir da época J2000.0, comparando:
- **Modelo analítico não perturbado (2 corpos):** expansão em série da Equação do Centro truncada em $O(e^3)$.
- **Modelo numérico perturbado (N corpos):** integração via método de Runge-Kutta-Fehlberg 4(5) (RKF45) com controle adaptativo de passo (`rtol=1e-10`, `atol=1e-12`) e validação por conservação de energia mecânica total e momento angular total no referencial baricêntrico.

## Estrutura dos Arquivos

- `physics_engine.py`: motor físico N-corpos (RKF45), solução analítica via Equação do Centro e cálculo das invariantes físicas.
- `graphics_engine.py`: motor gráfico 2D em ModernGL (OpenGL 3.3) com visualização em tempo real e HUD de desvios.
- `main.py`: executável da simulação interativa em tempo real.
- `export_monograph_data.py`: ferramenta em modo texto para simulações em lote, exportação de CSVs, cálculo de métricas e geração das figuras do TCC em alta resolução (450 DPI).

## Como Executar

1. Clone o repositório e instale as dependências:
   ```bash
   git clone [https://github.com/marcelo57v/dinamica-orbital-sistema-solar.git](https://github.com/marcelo57v/dinamica-orbital-sistema-solar.git)
   cd dinamica-orbital-sistema-solar
   pip install -r requirements.txt
