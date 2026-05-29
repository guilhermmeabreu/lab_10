# Laboratório 10 — Pipeline Definitivo (RAG, QLoRA e Otimização de Inferência na GPU)

> **Declaração Obrigatória (Contrato Pedagógico iCEV):**
> Partes deste laboratório foram geradas/complementadas com IA, revisadas e validadas por Guilherme de Abreu.

---

## Objetivo

Orquestrar um pipeline de IA ponta a ponta simulando um ambiente de produção HealthTech, combinando **QLoRA** (ingestão eficiente), **RAG massivo** (contexto de ~12.000 tokens) e **otimizações de inferência** (KV Cache + FlashAttention-2) para resolver o problema de Out-Of-Memory (OOM) na GPU causado pela complexidade O(n²) do Self-Attention tradicional.

---

## Estrutura do Repositório

```
lab10-rag-qlora/
├── lab10_rag_qlora.ipynb    # Notebook completo com todos os 5 passos
└── README.md                # Este arquivo com métricas e análise arquitetural
```

---

## Como executar

1. Acesse [colab.research.google.com](https://colab.research.google.com)
2. Faça upload do arquivo `lab10_rag_qlora.ipynb`
3. Vá em **Ambiente de execução → Alterar tipo → GPU T4**
4. Execute as células em ordem com **Shift + Enter**

---

## Modelo utilizado

**TinyLlama/TinyLlama-1.1B-Chat-v1.0** — 1.1 bilhão de parâmetros, público no Hugging Face. Escolhido por equilibrar capacidade de geração de texto coerente com viabilidade de execução em GPU T4 (16GB VRAM).

---

## Métricas de Benchmark

> *Valores registrados na execução em GPU T4 no Google Colab*

### Passo 1 — VRAM com modelo quantizado (QLoRA 4-bit)
| Configuração | VRAM utilizada |
|---|---|
| Float16 sem quantização (estimado) | ~2.200 MB |
| QLoRA 4-bit NF4 (medido) | ~700 MB |
| **Redução** | **~68%** |

### Passos 3 vs 4 — Comparativo de geração (100 tokens)
| Métrica | Sem otimização | Com KV Cache + FlashAttention-2 |
|---|---|---|
| Tempo de geração | 92.99 s | 7.07 s |
| Pico de VRAM | 3.300,8 MB | 3.423,2 MB |
| Tokens/segundo | 1.08 | 14.14 |
| **Speedup** | — | **13.1x mais rápido** |

> **Nota sobre VRAM:** O pico de VRAM foi ligeiramente maior com FlashAttention-2 (+3,7%) pois o KV Cache ocupa memória adicional para armazenar as matrizes K e V calculadas. O ganho do FlashAttention-2 se manifesta principalmente na **velocidade** (13x) ao reorganizar os blocos de computação na SRAM da GPU, eliminando transferências redundantes para a DRAM.

---

## Passo 5 — Parecer Técnico Arquitetural

### Parte A: Como QLoRA + KV Cache + FlashAttention salvaram o pipeline

O colapso de VRAM descrito no problema corporativo resulta de três fatores combinados: o tamanho absoluto do modelo em precisão completa, a complexidade quadrática O(n²) do Self-Attention padrão e o recálculo redundante de matrizes a cada token gerado. A solução implementada ataca cada camada desse problema de forma cirúrgica. O **QLoRA em 4-bit NF4** reduz o modelo de ~2.2GB para ~700MB em VRAM ao substituir pesos float16 por representações NormalFloat de 4 bits, liberando a maior parte da memória para o contexto. O **KV Cache** elimina o gargalo do decoder: em vez de recalcular as matrizes de chave (K) e valor (V) para todos os tokens anteriores a cada novo token gerado — operação O(n²) que resultou em 92.99 segundos para 100 tokens no Passo 3 — o cache armazena esses tensores e apenas computa o novo token, reduzindo o custo para O(n) e alcançando 7.07 segundos no Passo 4, um speedup de **13.1x**. O **FlashAttention-2** complementa isso no nível de hardware: ao reorganizar os blocos de computação do Self-Attention para maximizar o uso da SRAM da GPU (memória rápida) em vez da DRAM (memória lenta), elimina transferências de memória redundantes e aumenta drasticamente o throughput de tokens por segundo de 1.08 para 14.14. A combinação dessas três técnicas transformou um pipeline que levaria mais de 90 segundos por geração em um sistema capaz de produzir respostas em menos de 8 segundos.

### Parte B: Por que 2 milhões de tokens quebrariam até o FlashAttention-2, e por que a indústria precisa de Mamba

O FlashAttention-2, apesar de brilhante em sua engenharia de tiling, não elimina a complexidade assintótica O(n²) do Self-Attention — ele apenas a torna prática ao reduzir o número de acessos à memória lenta (DRAM). Com 2 milhões de tokens, a matriz de atenção teria dimensão 2.000.000 × 2.000.000, exigindo 4 × 10¹² operações de ponto flutuante por camada. Mesmo com recomputação em blocos na SRAM, o KV Cache cresceria linearmente com n: para 2 milhões de tokens em float16, apenas o cache de um único modelo exigiria centenas de gigabytes de VRAM, inviabilizando qualquer GPU disponível hoje. É precisamente por isso que a indústria começou a migrar para **State Space Models como a arquitetura Mamba**: SSMs processam sequências com complexidade de memória **O(1)** — independentemente do comprimento da sequência, o estado oculto mantém tamanho fixo, pois comprime toda a história em um vetor de estado de dimensão constante atualizado recursivamente. Isso torna o Mamba fundamentalmente diferente do Transformer: não há matriz de atenção, não há crescimento quadrático, e o custo de inferência por token é constante mesmo com janelas de contexto de milhões de tokens, o que o torna a arquitetura candidata natural para os próximos sistemas de IA de contexto longo em produção.

---

## Critérios de Avaliação Atendidos

- [x] Modelo carregado com QLoRA 4-bit (`load_in_4bit=True`, `bnb_4bit_compute_dtype=torch.float16`)
- [x] VRAM registrada antes e depois do carregamento quantizado
- [x] Contexto fictício de ~12.000 tokens gerado e tokenizado
- [x] Geração de 100 tokens com `use_cache=False` — 92.99s, 3.300,8 MB VRAM
- [x] Geração de 100 tokens com `use_cache=True` + `flash_attention_2` — 7.07s, 3.423,2 MB VRAM
- [x] Speedup de 13.1x documentado
- [x] Parecer técnico Parte A (QLoRA + KV Cache + FlashAttention)
- [x] Parecer técnico Parte B (limites do FlashAttention e arquitetura Mamba)
- [x] Repositório GitHub com tag `v1.0`
- [x] Declaração de uso de IA no README

---

## Tecnologias utilizadas

- Python 3.10+
- PyTorch 2.1+
- Hugging Face Transformers
- BitsAndBytes (QLoRA 4-bit)
- FlashAttention-2
- Google Colab (GPU T4)
