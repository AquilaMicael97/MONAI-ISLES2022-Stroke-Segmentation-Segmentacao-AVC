# Análise do Treinamento — ISLES 2022
## Jornada completa: do Dice 0.04 ao 0.42

---

## O Bug Inicial (Fase 0)

Nas primeiras rodadas de treinamento, o Val Dice Score ficava travado em **0.0404** durante todas as 50 épocas — sem nenhuma variação, mesmo com a Train Loss caindo 71%.

**Causa identificada:** A `DiceMetric` do MONAI recebia as saídas brutas do modelo (probabilidades softmax contínuas) em vez de predições discretas em formato one-hot. O cálculo produzia sempre o mesmo valor espúrio.

**Fix aplicado:**

```python
# ANTES (errado):
outputs_softmax = torch.softmax(outputs, dim=1)
self.dice_metric(y_pred=outputs_softmax, y=labels)

# DEPOIS (correto):
post_pred  = AsDiscrete(argmax=True, to_onehot=2)
post_label = AsDiscrete(to_onehot=2)

outputs_list = decollate_batch(outputs)
labels_list  = decollate_batch(labels)
pred_one_hot  = [post_pred(p)  for p in outputs_list]
label_one_hot = [post_label(l) for l in labels_list]
self.dice_metric(y_pred=pred_one_hot, y=label_one_hot)
```

Além disso, `dice_metric.aggregate()` e `dice_metric.reset()` foram movidos para fora do loop de validação — onde devem estar.

**Impacto imediato:** Dice passou de 0.0404 → 0.1295 já na época 5, e continuou subindo.

---

## Fase 1 — UNet 3D (baseline após o fix)

**Configuração:**
- Arquitetura: UNet 3D com canais (32, 64, 128, 256), `num_res_units=2`
- Parâmetros treináveis: 4,7 milhões
- Loss: DiceFocalLoss (`lambda_focal=5.0`)
- Otimizador: Adam, `lr=1e-4`
- Scheduler: ReduceLROnPlateau (mode='max', factor=0.5, patience=5)
- Batch size: 2 | Épocas: 100 | Early stopping: patience=20
- Hardware: RTX 2050 (4GB VRAM), CUDA 12.7, PyTorch 2.11.0+cu126

**Evolução do Dice Score:**

| Época | Train Loss | Val Loss | Val Dice |
|-------|-----------|---------|---------|
| 5     | 0.46      | 0.41    | 0.1295  |
| 10    | 0.38      | 0.37    | 0.2443  |
| 15    | 0.32      | 0.35    | 0.2979  |
| 20    | 0.29      | 0.38    | 0.2948  |
| 30    | 0.24      | 0.44    | 0.2881  |
| 40    | 0.18      | 0.52    | **0.3277** ← melhor |
| 50    | 0.16      | 0.55    | 0.2924  |
| 100   | 0.14      | 0.58    | 0.3120  |

**Análise do overfitting:**

A partir da época 40, o modelo entrou em overfitting: a Train Loss continuou caindo (0.14 na época 100), enquanto a Val Loss subiu de 0.52 para 0.58. O Dice Score de validação oscilou entre 0.29 e 0.33, sem melhora consistente.

O early stopping foi ativado na época 100 após 20 épocas sem melhorar o melhor Dice (0.3277 na época 40).

**Resultado:** Modelo salvo como `best_model.pt` — Dice 0.3277.

---

## Análise por Caso — Validação da UNet

Resultados nos 6 primeiros casos de validação (casos 0201–0206):

| Caso | Dice | Interpretação |
|------|------|---------------|
| strokecase0201 | 0.593 | Boa delimitação |
| strokecase0205 | 0.595 | Boa delimitação |
| strokecase0204 | 0.251 | Delimitação parcial |
| strokecase0202 | 0.164 | Detectou parte da lesão |
| strokecase0206 | 0.183 | Detectou parte da lesão |
| strokecase0203 | 0.000 | Lesão pequena — não detectada |

**Padrão observado:** O modelo performa muito melhor em lesões grandes. Lesões pequenas (< 5mm³ de volume) não são detectadas de forma confiável. O Dice médio dos 6 casos é ~0.30, consistente com a métrica global.

---

## Fase 2 — Fine-tuning da UNet

Tentativa de melhorar o modelo existente sem treinar do zero, carregando os pesos do `best_model.pt`.

**Mudanças aplicadas:**
- TverskyLoss(alpha=0.3, beta=0.7) — penaliza mais falsos negativos (lesões perdidas)
- Adam com weight_decay=1e-5, lr=1e-5 (10x menor)
- CosineAnnealingLR scheduler
- pos=3 em RandCropByPosNegLabeld (mais patches centrados em lesão)
- 50 épocas com early stopping patience=15

**Resultado:** Melhor Dice = **0.3032** (não superou o baseline de 0.3277).

**Conclusão:** A arquitetura UNet chegou ao seu limite de capacidade para este dataset nesta configuração. Fine-tuning não trouxe ganho — a rede precisava de mais capacidade de representação, não de ajuste fino.

---

## Fase 3 — SegResNet 3D

Nova arquitetura com blocos residuais, que melhora o fluxo de gradiente e tende a generalizar melhor em volumes 3D.

**Configuração:**

```python
SegResNet(
    spatial_dims=3, in_channels=1, out_channels=2,
    init_filters=16,   # reduzido de 32 para caber em 4GB VRAM
    dropout_prob=0.1,
)
```

Parâmetros treináveis: ~4,7 milhões (equivalente à UNet).

**Rodada 1 (batch_size=2):**

| Época | Val Dice |
|-------|---------|
| 5     | 0.2341  |
| 10    | 0.3080  |
| 15    | **0.4159** ← melhor |
| 20    | (crash — cuDNN OOM) |

Causa do crash: fragmentação de VRAM ao longo do tempo com batch_size=2. O modelo em si funcionou e demonstrou superioridade clara sobre a UNet.

**Rodada 2 (batch_size=1, concluída — 50 épocas):**

| Época | Train Loss | Val Loss | Val Dice |
|-------|-----------|---------|---------|
| 5     | 0.5404    | 0.5279  | 0.2957  |
| 10    | 0.4647    | 0.4670  | 0.3102  |
| 15    | 0.4184    | 0.3834  | 0.4280  |
| 20    | 0.3856    | 0.3633  | 0.4234  |
| 25    | 0.3555    | 0.3216  | **0.4757** ← melhor do projeto |
| 30    | 0.3264    | 0.3244  | 0.4628  |
| 35    | 0.2882    | 0.3464  | 0.4247  |
| 40    | 0.2735    | 0.3627  | 0.3935  |
| 45    | 0.2569    | 0.3359  | 0.4387  |
| 50    | 0.2324    | 0.3229  | 0.4534  |

**Análise do treinamento completo:**
- Pico na época 25 (Dice 0.4757) — a partir daí, overfitting progressivo
- Train Loss caiu de 0.36 para 0.23 após o pico, enquanto Val Loss voltou a subir (0.32 → 0.36)
- Val Dice oscilou entre 0.39 e 0.45 nas épocas 30–50, sem recuperar o pico
- Conclusão: o ponto ótimo para este modelo é ~25 épocas; treinar além disso não traz ganho
- Early stopping com patience=20 manteve o treinamento até a época 50 sem cancelar antes do fim

---

## Comparativo de Arquiteturas

| Modelo | Melhor Dice | Época | Overfitting | Status |
|--------|------------|-------|-------------|--------|
| UNet 3D (baseline) | 0.3277 | 40 | Presente | Concluído |
| UNet 3D (fine-tune) | 0.3032 | ~20 | Controlado | Concluído |
| SegResNet 3D (run 1) | 0.4159 | 15 | Não observado | Interrompido (OOM) |
| SegResNet 3D (run 2) | **0.4757** | 25 | Leve após época 30 | Concluído (50 épocas) |

---

## Lições Aprendidas

1. **Dice Score não sobe com Loss:** A Train Loss pode cair consistentemente enquanto o Dice permanece zero — se a métrica estiver mal calculada. Sempre validar com uma amostra antes de treinar.

2. **AsDiscrete + decollate_batch é obrigatório:** O padrão correto no MONAI exige converter logits para one-hot por amostra (não por batch) antes de calcular DiceMetric.

3. **Fine-tuning tem retorno limitado:** Quando a arquitetura atingiu seu teto, ajustar hiperparâmetros e loss functions não quebra o limite. A mudança de arquitetura (SegResNet) foi mais eficaz.

4. **VRAM com batch_size=1 vs 2:** Com 4GB de VRAM, batch_size=2 funciona nas primeiras épocas mas acumula fragmentação e causa falhas cuDNN depois da época 20. batch_size=1 é a configuração estável.

5. **Conexões residuais fazem diferença:** SegResNet atingiu Dice 0.4159 na época 15 — resultado que a UNet nunca alcançou em 100 épocas.

---

**Última atualização:** Abril 2026
**Status:** Treinamento SegResNet concluído — melhor Dice: **0.4757** (época 25/50)
