# Conclusões do Treinamento — ISLES 2022
## Estado atual e próximos passos

---

## Resumo Executivo

| Fase | Modelo | Melhor Dice | Resultado |
|------|--------|------------|-----------|
| 0 | UNet (com bug) | 0.0404 | Métrica incorreta — inválido |
| 1 | UNet 3D (corrigido) | **0.3277** | Detecta lesões médias e grandes |
| 2 | UNet 3D (fine-tune) | 0.3032 | Não superou o baseline |
| 3 | SegResNet 3D (run 1) | 0.4159 | Superou UNet — interrompido por OOM |
| 3 | SegResNet 3D (run 2) | **0.4757** | Concluído (50 épocas) — pico época 25 |

**Melhor resultado confirmado:** Dice 0.4757 (SegResNet run 2, época 25/50)

---

## O Que Funciona

### Detecção de lesões médias e grandes
O modelo UNet com Dice 0.33 e o SegResNet com Dice 0.42 demonstraram capacidade real de segmentar lesões isquêmicas visíveis em DWI/ADC. Nos casos de validação com lesões grandes (strokecase0201 e 0205), o Dice por caso chegou a 0.59 — acima de 0.50, faixa considerada aceitável para pesquisa clínica.

### Generalização controlada
A SegResNet não demonstrou overfitting nas primeiras 15 épocas (rodada 1), ao contrário da UNet que começou a overfitting na época 40. As conexões residuais contribuem para melhor fluxo de gradiente e generalização.

### Pipeline completo e operacional
- Pré-processamento BIDS → tensores (Spacing, CropForeground, NormalizeIntensity)
- Treinamento com AMP (mixed precision) na RTX 2050
- SlidingWindowInferer para inferência em volumes maiores que a memória
- Visualização com overlay TP/FP/FN por slice axial

---

## O Que Não Funciona Ainda

### Lesões pequenas
Lesões com menos de ~5mm³ de volume ainda não são detectadas de forma confiável. O strokecase0203 (Dice 0.000) é o exemplo direto — lesão pequena completamente ignorada pelo modelo. Isso é esperado em modelos treinados com patch-based sampling sem foco específico em lesões pequenas.

### Limite de VRAM
A RTX 2050 com 4GB impõe restrições:
- batch_size=1 obrigatório para SegResNet
- init_filters=16 em vez de 32 (reduz capacidade do modelo)
- Impossibilidade de usar volumes de validação maiores sem SlidingWindowInferer

---

## Métricas de Referência

| Faixa de Dice | Interpretação |
|--------------|---------------|
| 0.00 – 0.20 | Modelo não funcional |
| 0.20 – 0.35 | Detecta lesões grandes, falha em pequenas |
| 0.35 – 0.50 | Detecta lesões médias e grandes com margem de erro |
| 0.50 – 0.65 | Aceitável para pesquisa clínica |
| 0.65 – 0.75 | Competitivo com literatura científica |
| 0.75 + | Estado da arte (top ISLES 2022) |

**Posição atual:** Dice 0.33–0.48 → transição entre "detecta lesões médias e grandes" e "aceitável para pesquisa clínica". Objetivo imediato: consolidar acima de 0.50.

---

## Próximos Passos

### 1. Visualização dos resultados com SegResNet
Adaptar o script `4_visualize_results.py` para carregar `best_model_segresnet.pt` (salvo na época 25, Dice 0.4757) e gerar imagens para todos os 50 casos de validação, permitindo análise visual das melhorias em relação à UNet.

### 2. Nova rodada com early stopping mais agressivo
O overfitting começou na época 30. Uma rodada com `early_stopping_patience=8` e `val_interval=3` capturaria o pico mais precisamente e economizaria tempo de GPU.

### 3. Multimodalidade (DWI + ADC combinados)
O dataset ISLES 2022 possui tanto DWI quanto ADC para cada caso. O modelo atual usa apenas um canal. Combinar os dois como entrada (`in_channels=2`) pode melhorar a detecção de lesões pequenas.

### 4. Quantificação de volume
Calcular o volume da lesão em cm³ a partir da máscara predita (número de voxels × resolução espacial). Útil para prognóstico clínico.

### 5. Aumentar capacidade (hardware permitindo)
Se for possível rodar em GPU com mais VRAM (≥ 8GB):
- `init_filters=32` → ~18M parâmetros → potencial de Dice 0.55+
- `batch_size=2` novamente → gradientes mais estáveis

---

## Conclusão

O projeto saiu de um modelo completamente não-funcional (Dice 0.04 por bug de métricas) para um sistema operacional com Dice 0.33–0.42. A trajetória é de melhora consistente a cada mudança arquitetural, e o SegResNet demonstrou ser claramente superior à UNet neste problema.

O resultado atual está dentro da faixa publicada em trabalhos de pesquisa clínica para segmentação automática de AVC em DWI/ADC — não é ainda estado da arte (0.75+), mas representa uma base sólida para iterações futuras.

Este projeto é de caráter experimental e de pesquisa. Não indicado para uso clínico sem validação prospectiva adicional.

---

**Responsável:** Aquila
**Última atualização:** Abril 2026
**Status:** Treinamento SegResNet concluído — melhor Dice: **0.4757** (época 25/50)
