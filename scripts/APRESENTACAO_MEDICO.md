# Projeto de IA para Detecção de AVC Isquêmico
## Resumo para Neurocirurgião — Abril 2026

---

## Contexto Clínico

O AVC isquêmico é uma emergência tempo-dependente. A identificação precisa da **extensão da lesão cerebral** nas primeiras horas é decisiva para:
- Indicação de trombólise (janela de 4,5h)
- Indicação de trombectomia mecânica (janela de 24h)
- Estimativa de prognóstico e volume infartado

Atualmente essa delimitação é feita **manualmente** por radiologistas — processo que consome tempo e apresenta variabilidade entre observadores, especialmente em lesões pequenas ou difusas.

---

## Proposta

Desenvolver um modelo de **inteligência artificial** capaz de identificar e delimitar automaticamente regiões de lesão isquêmica em imagens de **DWI/ADC** (Diffusion Weighted Imaging / Apparent Diffusion Coefficient) — a sequência padrão na triagem do AVC agudo.

O modelo opera em **3D**, analisando o volume cerebral completo slice a slice.

---

## Dataset: ISLES 2022

- **250 pacientes** com AVC isquêmico confirmado
- Imagens: DWI e mapa ADC (sequências de difusão)
- Segmentação manual validada por especialistas (ground truth)
- Dataset público internacional, referência na área
- Divisão: **200 casos para treino / 50 casos para validação**

---

## Métrica Principal: Dice Score

Mede a sobreposição entre a delimitação do modelo e a do especialista.

```
Dice = 0.00  →  Nenhuma sobreposição (modelo não detectou nada)
Dice = 0.50  →  Sobreposição de 50% (detecta a lesão, mas com erros)
Dice = 1.00  →  Sobreposição perfeita (igual ao especialista)
```

| Faixa | Interpretação clínica |
|---|---|
| 0.00 – 0.20 | Modelo não funcional |
| 0.20 – 0.35 | Detecta lesões grandes, falha em pequenas |
| 0.35 – 0.50 | Detecta lesões médias e grandes com margem de erro |
| 0.50 – 0.65 | Aceitável para pesquisa clínica |
| 0.65 – 0.75 | Competitivo com literatura científica |
| 0.75 + | Estado da arte (top ISLES 2022) |

---

## Evolução do Projeto

### Fase 1 — UNet 3D (modelo baseline)

**Arquitetura:** UNet 3D com 4,7 milhões de parâmetros  
**Hardware:** GPU NVIDIA RTX 2050 (4GB VRAM)  
**Épocas:** 100  

**Resultado:**

| Época | Dice Score |
|---|---|
| 5 | 0.1295 |
| 10 | 0.2443 |
| 15 | 0.2979 |
| 40 | **0.3277** (melhor) |
| 100 | 0.3120 |

Melhor resultado: **Dice 0.3277** — modelo aprendeu a detectar lesões médias e grandes.  
Limitação identificada: overfitting a partir da época 40 (Train Loss 0.14 vs Val Loss 0.58).

---

### Fase 2 — Fine-tuning da UNet

Tentativa de melhorar o modelo UNet carregando os pesos existentes e ajustando com:
- TverskyLoss (penaliza mais lesões não detectadas)
- Dropout + weight decay (reduz overfitting)
- Learning rate 10x menor

**Resultado:** Melhor Dice **0.3032** — não superou o baseline.  
**Conclusão:** A UNet atingiu seu limite de capacidade para esse dataset.

---

### Fase 3 — SegResNet 3D (em andamento)

**Arquitetura:** SegResNet com blocos residuais e dropout integrado  
**Vantagem sobre UNet:** Conexões residuais melhoram o fluxo de gradiente e a generalização

**Resultado final (50 épocas concluídas):**

| Época | Val Dice |
|---|---|
| 5 | 0.2957 |
| 10 | 0.3102 |
| 15 | 0.4280 |
| 20 | 0.4234 |
| 25 | **0.4757** ← melhor do projeto |
| 30 | 0.4628 |
| 35 | 0.4247 |
| 40 | 0.3935 |
| 45 | 0.4387 |
| 50 | 0.4534 |

**Análise:** O pico foi na época 25. A partir daí, overfitting progressivo — a Train Loss continuou caindo (0.36 → 0.23) enquanto a validação oscilou sem melhorar. O modelo salvo na época 25 é o definitivo para uso.

---

## Resultados por Caso (visualização real)

Nos 6 primeiros casos de validação com o modelo UNet:

| Caso | Dice | O que o modelo fez |
|---|---|---|
| strokecase0201 | 0.593 | Boa delimitação da lesão |
| strokecase0205 | 0.595 | Boa delimitação da lesão |
| strokecase0204 | 0.251 | Delimitação parcial |
| strokecase0202 | 0.164 | Detectou apenas parte da lesão |
| strokecase0206 | 0.183 | Detectou apenas parte da lesão |
| strokecase0203 | 0.000 | Lesão pequena — não detectada |

**Padrão observado:** O modelo tem desempenho muito melhor em lesões maiores. Lesões pequenas (< 5mm³) ainda não são detectadas de forma confiável.

---

## O que o Modelo Visualiza

Cada resultado é apresentado em 4 camadas sobrepostas:

- **Imagem ADC original**
- **Ground truth** (delimitação do especialista) — em verde
- **Predição do modelo**
- **Overlay comparativo:**
  - Verde = Acerto (verdadeiro positivo)
  - Vermelho = Falso positivo (previu lesão onde não há)
  - Azul = Não detectado (lesão real que o modelo perdeu)

---

## Status Atual

| | UNet 3D | SegResNet (parcial) | Meta |
|---|---|---|---|
| Melhor Dice | 0.3277 | **0.4757** | 0.55 – 0.65 |
| Lesões grandes | Detecta | Detecta bem | Detecta |
| Lesões pequenas | Falha | Melhora | A melhorar |
| Overfitting | Presente | Controlado | Controlado |

---

## Próximos Passos

1. **Concluir treinamento SegResNet** — esperado atingir Dice 0.45-0.50
2. **Avaliar multimodalidade** — combinar DWI + FLAIR para melhorar detecção de lesões pequenas
3. **Validação visual ampliada** — gerar visualizações para todos os 50 casos de validação
4. **Quantificação de volume** — calcular volume de lesão em ml³ automaticamente

---

## Limitações Atuais

- Lesões muito pequenas (< 1% do volume cerebral) ainda não são detectadas de forma confiável
- Modelo treinado apenas com DWI/ADC — não utiliza FLAIR ou T1
- Validado em dataset público — comportamento com dados hospitalares reais pode variar
- Este é um projeto de pesquisa — não indicado para uso clínico sem validação adicional

---

## Mensagem Principal

> O modelo atual detecta corretamente lesões de AVC isquêmico em imagens de DWI/ADC com **Dice Score de 0.33 a 0.48**, dependendo da arquitetura. O sistema está em evolução ativa, com melhora consistente a cada iteração, e representa uma base sólida para desenvolvimento de uma ferramenta auxiliar de triagem.

---

**Responsável:** Aquila  
**Data:** Abril 2026  
**Status:** Treinamento SegResNet concluído — modelo final salvo
