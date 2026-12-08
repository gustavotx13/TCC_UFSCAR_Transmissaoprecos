# Transmissão de preços no mercado internacional de carne bovina e a formação do preço de exportação brasileiro (2000-2025)

Código e dados de replicação do Trabalho de Conclusão de Curso em Ciências Econômicas
(UFSCar, campus Sorocaba). Autor: Gustavo Teixeira Almeida e Dias. Orientadora: Prof.ª Dr.ª
Angel dos Santos Fachinelli Ferrarini.

O trabalho estima um Modelo Vetorial de Correção de Erros, VECM (1, r = 1), com 312 observações
mensais (jan/2000 a dez/2025) do preço médio de exportação de carne bovina (USD/t), do
Indicador do Boi Gordo CEPEA/B3 (R$/@) e da taxa de câmbio nominal (R$/USD), complementado por
testes de causalidade de Granger, restrições sobre o vetor de cointegração, exogeneidade fraca,
quebras estruturais de Bai-Perron, assimetria (TAR e M-TAR) e robustez ao deflacionamento.

**Notação.** VECM (1, r = 1) indica uma defasagem em diferenças (`k_ar_diff = 1`, equivalente a
um VAR(2) em nível) e posto de cointegração 1, com constante restrita ao espaço de cointegração.
Nas mensagens de console das Partes I a XIX o mesmo modelo aparece com o rótulo antigo
"VECM(2, r=1)", que se refere à ordem do VAR em nível.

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
da monografia. A execução é determinística: as simulações de Monte Carlo e o bootstrap usam
semente fixa, e duas execuções produzem resultados idênticos.

As tabelas estão versionadas neste repositório; as figuras não, por serem geradas na execução.

## Dados

| Variável | Fonte | Observação |
|---|---|---|
| Preço médio de exportação (USD/t) | Comex Stat / MDIC, NCM 0201 e 0202 | valor FOB dividido pelo volume |
| Indicador do Boi Gordo CEPEA/B3 (R$/@) | CEPEA / ESALQ-USP | média mensal |
| Taxa de câmbio comercial de venda (R$/USD) | BCB, via Ipeadata (GM366_ERV366) | média mensal |
| Feeder Cattle CME (¢/lb) | Investing.com | usado apenas no Modelo 1 |
| IPCA, índice (dez./1993 = 100) | IBGE, via Ipeadata (PRECOS12_IPCA12) | Apêndice A (deflacionamento) |
| CPI-U dos EUA (CUUR0000SA0) | BLS | Apêndice A; outubro de 2025 interpolado |
| INPC, item carnes | IBGE (SIDRA) | consta da planilha; usado só na Parte VI, não reportada (ver abaixo) |

Antes de redistribuir a planilha, confira os termos de uso das fontes, em especial do CEPEA.

## Mapa entre o script e a monografia

| Parte do script | Conteúdo | Saída em `output/` | No texto |
|---|---|---|---|
| I | leitura e estatísticas descritivas | 00 | Seção 4.1 |
| II | raiz unitária (ADF, PP, KPSS) e defasagens | 04 | Tabela 3 |
| III | Johansen, VECM, Granger, IRF e FEVD (Modelo 1, com CME) | 06 a 08 | Seção 5.2 |
| IV a IX | modelos complementares e exploração (SVAR, TAR, ECM, robustez sem CME) | 09 a 27 | exploratório; subsidia as Seções 5.6 e 5.10 |
| X | Modelo 2, VECM (1, r = 1) sem CME: parâmetros e diagnósticos | 28, 29 | Tabelas 6 e 12 |
| XI | Bai-Perron e autovalores da matriz companheira | 37 a 40 | Seção 5.9 |
| XII | Modelo 3, com dummies de quebra (inclui a estabilidade do Modelo 3) | 42, 45, 46 | Tabela 14 |
| Seção 12 | LR sobre β (simetria) e α (exogeneidade fraca); TAR e M-TAR | 48 a 50 | Tabelas 8, 9 e 11 |
| XIV | Granger com 4 defasagens, AIC/BIC dos Modelos 2 e 3, sistema com INPC (não reportado), LWZ | 51 a 58 | Tabela 7, Tabela 14, Seção 5.9 |
| XV | robustez ao deflacionamento (E1, E2, E3, E3b) | 59 a 61 | Apêndice A |
| XVI | exogeneidade fraca por subamostra, raiz unitária com tendência, FEVD do VECM | 63 a 65 | Tabelas 10, 4 e 13 |
| XVII | LR de transmissão completa (β = 1 e β = -1) | 70 | Tabela 8 |
| XVIII | FEVD sob ordenações alternativas; precisão do Modelo 3 | 71, 72 | Seções 5.8 e 5.10 |
| XIX | Johansen com constante restrita, CME no Modelo 1, tamanho e poder do LR, IRF | 73 a 76 | Tabela 5, Seções 5.2, 5.3 e 5.5 |
| XX | poder ajustado ao tamanho, p-valor bootstrap, constante irrestrita; figuras | 77, 78; 62, 66, 68, 69 | Seções 5.2 e 5.5; Figuras 2, 3, 4 e 5 |
| XXI | ajustes da banca: equação de longo prazo do Modelo 2 com constante; Johansen do Modelo 3 com valores críticos assintóticos e por bootstrap; Figura 1 | 79, 80, 81; 82 | Seções 5.3 e 5.10, Tabela 15, Figura 1 |

Correspondência das figuras: `82_figura1_series.png` = Figura 1; `62_figura2_estrutura.png` =
Figura 2; `66_figura3_irf_pexp.png` = Figura 3; `68_figura5_regimes.png` = Figura 4;
`69_figura6_autovalores.png` = Figura 5. Os números nos nomes dos arquivos 68 e 69 seguem a
numeração de uma versão anterior do texto. A FEVD do preço de exportação, que também é desenhada
em `67_figura4_fevd_vecm.png`, é reportada na monografia como Tabela 13.

### Bootstrap do teste de Johansen para o Modelo 3 (Tabela 15)

Com dummies de quebra no curto prazo, a distribuição assintótica do teste do traço muda
(Johansen, Mosconi e Nielsen, 2000), e as tabelas usuais deixam de valer. Na Parte XXI, para cada
hipótese nula (r0 = 0, 1, 2), estima-se o modelo restrito, reamostram-se com reposição os resíduos
centrados, regeneram-se as séries a partir das condições iniciais observadas, mantendo as dummies,
e recalcula-se o traço. São 999 replicações com semente 20261208; o valor crítico é o percentil 95
e o p-valor é (1 + nº de estatísticas simuladas ≥ observada) / 1000.

## Arquivos gerados e não reportados

- 41 (testes de Chow nas datas de Bai-Perron): descartados por circularidade, já que as datas são
  endógenas.
- 51 (FEVD de um VAR auxiliar): a FEVD reportada é a calculada do próprio VECM (arquivo 65).
- 57a a 57c (Parte XIV) e Parte VI (sistema com o INPC, item carnes): análise do elo com o consumidor
  doméstico, retirada da versão final da monografia por recomendação da banca. O código foi
  mantido para registro.
