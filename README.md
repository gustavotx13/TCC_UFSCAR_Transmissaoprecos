# Transmissão de preços no mercado internacional de carne bovina e a formação do preço de exportação brasileiro (2000-2025)

Código e dados de replicação do Trabalho de Conclusão de Curso em Ciências Econômicas
(UFSCar, campus Sorocaba). Autor: Gustavo Teixeira Almeida e Dias. Orientadora: Prof.ª Dr.ª
Angel dos Santos Fachinelli Ferrarini.

O trabalho estima um Modelo Vetorial de Correção de Erros, VECM(2, r = 1), com 312 observações
mensais (jan/2000 a dez/2025) do preço médio de exportação de carne bovina (USD/t), do
Indicador do Boi Gordo CEPEA/B3 (R$/@) e da taxa de câmbio nominal (R$/USD), complementado por
testes de causalidade de Granger, restrições sobre o vetor de cointegração, exogeneidade fraca,
quebras estruturais de Bai-Perron, assimetria (TAR e M-TAR) e robustez ao deflacionamento.

## Estrutura

```
script_tcc.py                     script único de replicação (todas as etapas, em ordem)
basedados_tcc.xlsx                base de dados (planilha "Base")
dados_externos/cpi_us_CUUR0000SA0.csv   CPI dos EUA (BLS), usado só no Apêndice A
output/                           tabelas da monografia (CSV, separador ";", decimal ",")
requirements.txt                  versões das bibliotecas usadas
```

## Como executar

```bash
pip install -r requirements.txt
python script_tcc.py
```

O script roda em cerca de 10 minutos e grava em `output/` todas as tabelas (CSV) e figuras (PNG)
da monografia. A execução é determinística: as simulações de Monte Carlo usam semente fixa, e duas
execuções produzem resultados idênticos.

As tabelas estão versionadas neste repositório; as figuras não, por serem geradas na execução.

## Dados

| Variável | Fonte | Observação |
|---|---|---|
| Preço médio de exportação (USD/t) | Comex Stat / MDIC, NCM 0201 e 0202 | valor FOB dividido pelo volume |
| Indicador do Boi Gordo CEPEA/B3 (R$/@) | CEPEA / ESALQ-USP | média mensal |
| Taxa de câmbio comercial de venda (R$/USD) | BCB, via Ipeadata (GM366_ERV366) | média mensal |
| Feeder Cattle CME (¢/lb) | Investing.com | usado apenas no Modelo 1 |
| INPC item carnes, IPCA | IBGE (SIDRA) | análises complementares e Apêndice A |
| CPI-U dos EUA (CUUR0000SA0) | BLS | Apêndice A; outubro de 2025 interpolado |

Antes de redistribuir a planilha, confira os termos de uso das fontes, em especial do CEPEA.

## Mapa entre o script e a monografia

| Parte do script | Conteúdo | Saída em `output/` | No texto |
|---|---|---|---|
| I | leitura, descritivas, séries | 00, 01 | Figura 1 |
| II | raiz unitária (ADF, PP, KPSS) e defasagens | 04 | Tabela 3 |
| III | Johansen, VECM, Granger, IRF e FEVD (Modelo 1, com CME) | 06 a 08 | Seção 5.2 |
| IV a IX | modelos complementares e exploração (SVAR, TAR, ECM, robustez sem CME) | 09 a 27 | exploratório; subsidia as Seções 5.6 e 5.10 |
| X | Modelo 2, VECM(2, r = 1) sem CME: parâmetros e diagnósticos | 28, 29 | Tabelas 6 e 12 |
| XI | Bai-Perron e autovalores da matriz companheira | 37 a 40 | Seção 5.9 |
| XII | Modelo 3, com dummies de quebra | 42, 45, 46 | Tabela 14 |
| Seção 12 | LR sobre β (simetria) e α (exogeneidade fraca); TAR e M-TAR | 48 a 50 | Tabelas 8, 9 e 11 |
| XIV | Granger com 4 defasagens, AIC/BIC dos Modelos 2 e 3, sistema com INPC, LWZ | 51 a 58 | Tabela 7, Tabela 14, Seções 5.9 e 6.2 |
| XV | robustez ao deflacionamento (E1, E2, E3, E3b) | 59 a 61 | Apêndice A |
| XVI | exogeneidade fraca por subamostra, raiz unitária com tendência, FEVD do VECM | 63 a 65 | Tabelas 10, 4 e 13 |
| XVII | LR de transmissão completa (β = 1 e β = -1) | 70 | Tabela 8 |
| XVIII | FEVD sob ordenações alternativas; precisão do Modelo 3 | 71, 72 | Seções 5.8 e 5.10 |
| XIX | Johansen com constante restrita, CME no Modelo 1, tamanho e poder do LR, IRF | 73 a 76 | Tabela 5, Seções 5.2, 5.3 e 5.5 |
| XX | poder ajustado ao tamanho, p-valor bootstrap, constante irrestrita, Figuras 2 a 5 | 77, 78, 62, 66 a 69 | Seções 5.2 e 5.5; Figuras 2 a 5 |

Os arquivos 41 (testes de Chow) e 51 (FEVD de um VAR auxiliar) são gerados, mas não são
reportados na monografia: os testes de Chow em datas endógenas foram descartados por
circularidade, e a FEVD reportada é a calculada do próprio VECM (arquivo 65).
