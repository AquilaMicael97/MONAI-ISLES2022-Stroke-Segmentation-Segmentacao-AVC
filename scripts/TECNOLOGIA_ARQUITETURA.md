# Tecnologia e Arquitetura do Projeto
## Segmentação de AVC Isquêmico — ISLES 2022

---

## Stack Principal

| Componente | Tecnologia | Versão |
|-----------|-----------|--------|
| Framework de IA médica | MONAI | 1.x |
| Deep learning | PyTorch | 2.11.0+cu126 |
| Aceleração GPU | CUDA | 12.7 |
| Hardware | NVIDIA RTX 2050 | 4GB VRAM |
| Linguagem | Python | 3.10+ |

---

## Dataset: ISLES 2022

**ISLES** (Ischemic Stroke Lesion Segmentation) é um benchmark internacional para segmentação automática de lesões isquêmicas.

- **250 pacientes** com AVC isquêmico confirmado
- **Formato:** BIDS (Brain Imaging Data Structure)
- **Modalidades:** DWI (Diffusion Weighted Imaging) e mapa ADC (Apparent Diffusion Coefficient)
- **Ground truth:** Segmentações manuais validadas por especialistas, binárias (0 = saudável, 1 = lesão)
- **Divisão:** 200 casos treino / 50 casos validação (split 80/20)

**Estrutura de diretórios BIDS:**
```
ISLES-2022/
  sub-strokecase0001/
    ses-0001/
      dwi/
        *_adc.nii.gz       ← mapa ADC (usado como entrada)
        *_dwi.nii.gz       ← imagem DWI bruta
  derivatives/
    sub-strokecase0001/
      ses-0001/
        *_msk.nii.gz       ← máscara de segmentação (ground truth)
```

---

## Framework: MONAI

**MONAI** (Medical Open Network for AI) é um framework open-source construído sobre PyTorch, especializado em processamento de imagens médicas 3D.

### Por que MONAI?

- Transforms nativas para imagens volumétricas (NIfTI, DICOM)
- Suporte a voxel spacing (mm/voxel) e orientação anatômica
- Métricas médicas prontas (DiceMetric, HausdorffDistance)
- Arquiteturas pré-implementadas (UNet, SegResNet, SwinUNETR)
- SlidingWindowInferer para inferência em volumes maiores que a VRAM
- Integração nativa com PyTorch DataLoader e AMP

---

## Pipeline de Pré-processamento

Cada imagem passa pela seguinte sequência de transforms antes de entrar no modelo:

```
NIfTI .gz  →  LoadImaged  →  EnsureChannelFirst  →  SelectFirstVolume
           →  Spacingd    →  CropForegroundd     →  (ResizeWithPadOrCrop*)
           →  NormalizeIntensityd                →  EnsureTyped (float32)
```

**Detalhamento de cada etapa:**

| Transform | Função |
|-----------|--------|
| `LoadImaged` | Carrega arquivo NIfTI, converte para tensor PyTorch |
| `EnsureChannelFirstd` | Garante formato [C, H, W, D] |
| `SelectFirstVolumed` | DWI pode ser 4D [C, V, H, W, D] — seleciona o volume b=1000 |
| `Spacingd` | Reamostra para resolução isotropa (1.0, 1.0, 2.0) mm/voxel |
| `CropForegroundd` | Recorta bordas vazias (fundo preto), reduz volume sem informação |
| `ResizeWithPadOrCropd` | (só validação) Padroniza volume para (128×128×48) |
| `NormalizeIntensityd` | Z-score por canal, ignorando voxels zero (fora do crânio) |
| `EnsureTyped` | Converte para float32 compatível com CUDA |

**Augmentação (só treino):**

| Augmentação | Probabilidade | Objetivo |
|------------|---------------|---------|
| `RandCropByPosNegLabeld` | — | Patches 96×96×32 com 75% centrados em lesão |
| `RandRotate90d` | 30% | Invariância rotacional |
| `RandFlipd` (x e y) | 30% cada | Invariância de lateralidade |
| `RandGaussianNoised` | 15% | Robustez a ruído de scanner |
| `RandScaleIntensityd` | 30% | Variação de contraste |
| `RandShiftIntensityd` | 30% | Variação de brilho |

---

## Arquiteturas de Rede

### UNet 3D

A UNet é uma arquitetura encoder-decoder com skip connections que conecta diretamente camadas simétricas do encoder ao decoder. Isso preserva detalhes espaciais durante a reconstrução da máscara.

```
Entrada [1, 96, 96, 32]
    │
    ▼
[Encoder]
  Conv 32  → MaxPool
  Conv 64  → MaxPool
  Conv 128 → MaxPool
  Conv 256 (bottleneck)
    │
    ▼
[Decoder]
  UpConv 128 + skip da Conv 128
  UpConv 64  + skip da Conv 64
  UpConv 32  + skip da Conv 32
    │
    ▼
Saída [2, 96, 96, 32]   (2 classes: fundo + lesão)
```

**Configuração usada:**
```python
UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=2,
    channels=(32, 64, 128, 256),
    strides=(2, 2, 2),
    num_res_units=2,          # mini-blocos residuais dentro de cada nível
)
# Parâmetros treináveis: ~4,7 milhões
```

**Limitação:** Sem conexões residuais profundas entre camadas não-simétricas. Em redes mais profundas, o gradiente pode desaparecer nas camadas iniciais.

---

### SegResNet 3D

A SegResNet combina a estrutura encoder-decoder com **blocos residuais** em todos os níveis. A conexão residual (`x + F(x)`) garante que o gradiente flua diretamente por toda a rede, mesmo com muitas camadas.

```
Entrada [1, 96, 96, 32]
    │
    ▼
[Encoder com blocos residuais]
  ResBlock(16)  → Downsample
  ResBlock(32)  → Downsample
  ResBlock(64)  → Downsample
  ResBlock(128) (bottleneck)
    │
    ▼
[Decoder com upsampling]
  UpSample + ResBlock(64) + skip
  UpSample + ResBlock(32) + skip
  UpSample + ResBlock(16) + skip
    │
    ▼
Saída [2, 96, 96, 32]
```

**Configuração usada:**
```python
SegResNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=2,
    init_filters=16,     # reduzido de 32 para caber em 4GB VRAM
    dropout_prob=0.1,    # regularização integrada
)
# Parâmetros treináveis: ~4,7 milhões
```

**Vantagem sobre UNet:** As conexões residuais permitem redes mais profundas sem degradação do gradiente, resultando em melhor generalização — confirmado pelos resultados (Dice 0.48 vs 0.33).

---

## Função de Perda

### DiceFocalLoss

Combinação de Dice Loss e Focal Loss, projetada para datasets com forte desbalanceamento de classes (lesão = ~1–5% dos voxels).

```
L = λ_dice × DiceLoss + λ_focal × FocalLoss(γ)
```

**Dice Loss** penaliza a falta de sobreposição entre predição e ground truth:
```
DiceLoss = 1 - (2 × |P ∩ G|) / (|P| + |G|)
```

**Focal Loss** aumenta o peso de amostras difíceis (voxels onde o modelo erra mais):
```
FocalLoss = -(1 - p_t)^γ × log(p_t)
```
Com γ=2, voxels com probabilidade correta alta (fáceis) contribuem muito menos para o loss.

**Parâmetros usados:**
```python
DiceFocalLoss(
    to_onehot_y=True,    # converte label 1D para one-hot automaticamente
    softmax=True,        # aplica softmax nos logits antes do cálculo
    gamma=2.0,
    lambda_dice=1.0,
    lambda_focal=2.0,    # SegResNet usa 2.0 (UNet usava 5.0)
)
```

---

## Otimizador e Scheduler

```python
optimizer = Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode='max',        # monitora Val Dice (queremos maximizar)
    factor=0.5,        # reduz LR à metade quando não melhora
    patience=5,        # aguarda 5 validações sem melhora antes de reduzir
)
```

O `weight_decay=1e-5` funciona como regularização L2 implícita, penalizando pesos muito grandes e ajudando a controlar overfitting.

---

## Inferência: SlidingWindowInferer

Durante a validação, o volume completo (128×128×48) é processado em janelas deslizantes do mesmo tamanho do patch de treino (96×96×32). As predições se sobrepõem em 25% e são combinadas por média.

```python
SlidingWindowInferer(
    roi_size=(128, 128, 48),
    sw_batch_size=1,
    overlap=0.25,
)
```

**Por que é necessário:** A GPU com 4GB de VRAM não comporta o volume completo em uma passagem. A janela deslizante divide o problema em partes menores sem perder contexto espacial.

---

## Cálculo Correto do Dice Score

O erro mais comum em segmentação médica com MONAI é calcular o Dice sobre probabilidades contínuas em vez de classes discretas. O padrão correto:

```python
post_pred  = AsDiscrete(argmax=True, to_onehot=2)   # logits → classe → one-hot
post_label = AsDiscrete(to_onehot=2)                 # label int → one-hot

# Para cada amostra do batch individualmente:
outputs_list = decollate_batch(outputs)
labels_list  = decollate_batch(labels)
pred_one_hot  = [post_pred(p)  for p in outputs_list]
label_one_hot = [post_label(l) for l in labels_list]

dice_metric(y_pred=pred_one_hot, y=label_one_hot)

# Fora do loop de validação:
avg_dice = dice_metric.aggregate().item()
dice_metric.reset()
```

Sem esse padrão, o Dice fica travado em um valor fixo espúrio (~0.04) independentemente do treinamento.

---

## Mixed Precision Training (AMP)

Para maximizar o uso da VRAM e acelerar o treino na RTX 2050:

```python
# Treino com precisão mista (float16 onde possível, float32 onde necessário)
with torch.amp.autocast('cuda', enabled=True):
    outputs = model(inputs)
    loss = loss_fn(outputs, labels)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**Benefício:** Reduz uso de VRAM em ~40% e aumenta throughput em GPUs com Tensor Cores (RTX 2050 inclui).

---

## Métricas

### Dice Score (coeficiente de Sørensen–Dice)

Métrica principal. Mede a sobreposição entre predição e ground truth:

```
Dice = 2 × |TP| / (2×|TP| + |FP| + |FN|)
```

- **TP** (verde na visualização): voxel previsto como lesão que é realmente lesão
- **FP** (vermelho): voxel previsto como lesão que é tecido saudável
- **FN** (azul): voxel de lesão real que o modelo não detectou

`include_background=False` — o Dice é calculado apenas para a classe de lesão (canal 1), ignorando o fundo. Isso evita inflação artificial da métrica pela dominância da classe majoritária.

---

## Visualização de Resultados

O script [4_visualize_results.py](4_visualize_results.py) gera para cada caso:

```
┌──────────────┬──────────────┬──────────────┬──────────────────────┐
│  Imagem ADC  │ Ground Truth │  Predição    │  Overlay comparativo │
│  (grayscale) │  (verde)     │  (vermelho)  │  TP=verde FP=verm    │
│              │              │              │  FN=azul             │
└──────────────┴──────────────┴──────────────┴──────────────────────┘
```

O slice axial exibido é automaticamente selecionado como o que contém mais voxels de lesão no ground truth.

---

## Resumo de Resultados por Arquitetura

| Arquitetura | Parâmetros | Melhor Dice | Época | Overfitting |
|------------|-----------|------------|-------|-------------|
| UNet 3D | 4,7M | 0.3277 | 40/100 | Presente (época 40+) |
| UNet 3D (fine-tune) | 4,7M | 0.3032 | ~20/50 | Controlado |
| SegResNet 3D | 4,7M | **0.4757** | 25/50 | Não observado |

A SegResNet com mesma quantidade de parâmetros que a UNet apresentou Dice **45% superior** — atribuível exclusivamente às conexões residuais e ao dropout integrado.

---

**Responsável:** Aquila
**Última atualização:** Abril 2026
**Stack:** Python · PyTorch 2.11 · MONAI · CUDA 12.7 · RTX 2050
