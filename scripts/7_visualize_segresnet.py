"""
Visualização dos resultados do modelo SegResNet treinado.
Gera imagens para todos os 50 casos de validação comparando:
imagem ADC | ground truth | predição | overlay TP/FP/FN
"""

import os
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from glob import glob

from monai.networks.nets import SegResNet
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    Spacingd, CropForegroundd, ResizeWithPadOrCropd,
    NormalizeIntensityd, EnsureTyped, AsDiscrete,
)
from monai.inferers import SlidingWindowInferer
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

_BASE        = os.getenv("BASE_PATH", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_PATH = os.getenv("DATASET_PATH")
MODEL_PATH   = os.getenv("SEGRESNET_MODEL_PATH", os.path.join(_BASE, "training_output_segresnet", "best_model_segresnet.pt"))
OUTPUT_PATH  = os.path.join(_BASE, "training_output_segresnet", "visualizacoes")
os.makedirs(OUTPUT_PATH, exist_ok=True)

DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
VAL_SIZE = (128, 128, 48)

# Todos os 50 casos de validação (últimos 20% do dataset)
NUM_CASOS = 50


# ============================================================================
# TRANSFORM (idêntica à validação do treino)
# ============================================================================

class SelectFirstVolumed:
    def __init__(self, keys):
        self.keys = keys

    def __call__(self, data):
        for key in self.keys:
            if key in data:
                x = data[key]
                if hasattr(x, 'shape') and len(x.shape) == 5:
                    data[key] = x[:, 0, :, :, :]
        return data


def get_transforms():
    return Compose([
        LoadImaged(keys=['image', 'label'], ensure_channel_first=True, allow_missing_keys=True),
        EnsureChannelFirstd(keys=['image', 'label'], allow_missing_keys=True),
        SelectFirstVolumed(keys=['image', 'label']),
        Spacingd(keys=['image', 'label'], pixdim=(1.0, 1.0, 2.0),
                 mode=('bilinear', 'nearest'), allow_missing_keys=True),
        CropForegroundd(keys=['image', 'label'], source_key='image',
                        margin=10, allow_missing_keys=True),
        ResizeWithPadOrCropd(keys=['image', 'label'], spatial_size=VAL_SIZE,
                             allow_missing_keys=True),
        NormalizeIntensityd(keys=['image'], nonzero=True, channel_wise=True),
        EnsureTyped(keys=['image', 'label'], dtype=torch.float32, allow_missing_keys=True),
    ])


# ============================================================================
# DATASET (últimos 20% = validação)
# ============================================================================

def build_val_index(dataset_path):
    cases = sorted([d for d in os.listdir(dataset_path) if d.startswith('sub-strokecase')])
    num_val = max(1, int(0.2 * len(cases)))
    val_cases = cases[-num_val:]

    val_index = []
    for case in val_cases:
        case_path = os.path.join(dataset_path, case, 'ses-0001')
        if not os.path.exists(case_path):
            continue

        dwi_files = glob(os.path.join(case_path, 'dwi', '*adc.nii.gz'))
        if not dwi_files:
            dwi_files = glob(os.path.join(case_path, 'dwi', '*dwi.nii.gz'))
        if not dwi_files:
            continue

        seg_path = os.path.join(dataset_path, 'derivatives', case, 'ses-0001')
        seg_file = None
        if os.path.exists(seg_path):
            seg_files = glob(os.path.join(seg_path, '*msk.nii.gz'))
            if seg_files:
                seg_file = seg_files[0]

        if seg_file:
            val_index.append({'case_id': case, 'image': dwi_files[0], 'label': seg_file})

    return val_index


# ============================================================================
# CARREGAR MODELO SegResNet
# ============================================================================

def load_model(model_path, device):
    model = SegResNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=16,
        dropout_prob=0.1,
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"SegResNet carregado: {model_path}")
    print(f"Parâmetros: {num_params:,}")
    print(f"Melhor Dice no treino: {checkpoint.get('best_val_dice', 'N/A')}")
    return model


# ============================================================================
# INFERÊNCIA
# ============================================================================

def predict(model, image_tensor, device):
    inferer  = SlidingWindowInferer(roi_size=VAL_SIZE, sw_batch_size=1, overlap=0.25)
    post_pred = AsDiscrete(argmax=True, to_onehot=2)

    image_tensor = image_tensor.unsqueeze(0).to(device)  # [1, C, H, W, D]

    with torch.no_grad():
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            output = inferer(image_tensor, model)

    pred_one_hot = post_pred(output[0].cpu())  # [2, H, W, D]
    pred_mask    = pred_one_hot[1].numpy()     # canal 1 = lesão
    return pred_mask


# ============================================================================
# UTILITÁRIOS
# ============================================================================

def find_best_slice(label_np):
    """Slice axial com mais voxels de lesão. label_np shape: [1, H, W, D]"""
    lesion_per_slice = label_np.sum(axis=(0, 1, 2))  # shape (D,)
    if lesion_per_slice.max() == 0:
        return label_np.shape[3] // 2
    return int(np.argmax(lesion_per_slice))


def compute_dice(pred, label):
    pred  = pred.astype(bool)
    label = label.astype(bool)
    intersection = (pred & label).sum()
    if pred.sum() + label.sum() == 0:
        return 1.0
    return 2 * intersection / (pred.sum() + label.sum())


def classify_dice(dice):
    if dice >= 0.65:
        return "Excelente"
    elif dice >= 0.50:
        return "Bom"
    elif dice >= 0.35:
        return "Moderado"
    elif dice >= 0.20:
        return "Fraco"
    else:
        return "Falhou"


# ============================================================================
# VISUALIZAÇÃO
# ============================================================================

def visualize_case(case_id, image_np, label_np, pred_np, dice, output_path):
    best_slice  = find_best_slice(label_np)
    img_slice   = image_np[0, :, :, best_slice]
    label_slice = label_np[0, :, :, best_slice]
    pred_slice  = pred_np[:, :, best_slice]

    vmin, vmax = np.percentile(img_slice[img_slice != 0], [1, 99]) if img_slice.any() else (0, 1)
    img_display = np.clip((img_slice - vmin) / (vmax - vmin + 1e-8), 0, 1)

    classificacao = classify_dice(dice)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle(
        f"SegResNet | {case_id} | Slice {best_slice} | Dice: {dice:.3f} ({classificacao})",
        fontsize=12
    )

    # 1. Imagem ADC
    axes[0].imshow(img_display, cmap='gray', origin='lower')
    axes[0].set_title('Imagem (ADC)')
    axes[0].axis('off')

    # 2. Ground Truth
    axes[1].imshow(img_display, cmap='gray', origin='lower')
    axes[1].imshow(np.ma.masked_where(label_slice == 0, label_slice),
                   cmap='Greens', alpha=0.6, vmin=0, vmax=1, origin='lower')
    axes[1].set_title('Ground Truth (especialista)')
    axes[1].axis('off')

    # 3. Predição SegResNet
    axes[2].imshow(img_display, cmap='gray', origin='lower')
    axes[2].imshow(np.ma.masked_where(pred_slice == 0, pred_slice),
                   cmap='Reds', alpha=0.6, vmin=0, vmax=1, origin='lower')
    axes[2].set_title('Predição SegResNet')
    axes[2].axis('off')

    # 4. Overlay TP / FP / FN
    tp = (label_slice == 1) & (pred_slice == 1)
    fp = (label_slice == 0) & (pred_slice == 1)
    fn = (label_slice == 1) & (pred_slice == 0)

    overlay = np.zeros((*img_display.shape, 4))
    overlay[tp] = [0, 1, 0, 0.7]
    overlay[fp] = [1, 0, 0, 0.7]
    overlay[fn] = [0, 0, 1, 0.7]

    axes[3].imshow(img_display, cmap='gray', origin='lower')
    axes[3].imshow(overlay, origin='lower')
    axes[3].set_title('Overlay (verde=TP, vermelho=FP, azul=FN)')
    axes[3].axis('off')

    legend = [
        mpatches.Patch(color='green', label='Acerto (TP)'),
        mpatches.Patch(color='red',   label='Falso Positivo (FP)'),
        mpatches.Patch(color='blue',  label='Não detectado (FN)'),
    ]
    axes[3].legend(handles=legend, loc='lower right', fontsize=7)

    plt.tight_layout()
    save_path = os.path.join(output_path, f'{case_id}_dice{dice:.3f}.png')
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  [{classificacao}] Dice: {dice:.3f} → {save_path}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print(f"\nVisualizacao SegResNet — ISLES 2022")
    print(f"Device: {DEVICE}\n")

    val_index = build_val_index(DATASET_PATH)
    print(f"{len(val_index)} casos de validação encontrados\n")

    model      = load_model(MODEL_PATH, DEVICE)
    transforms = get_transforms()

    casos_para_visualizar = val_index[:NUM_CASOS]
    resultados = []

    for i, entry in enumerate(casos_para_visualizar):
        case_id = entry['case_id']
        print(f"\n[{i+1}/{len(casos_para_visualizar)}] {case_id}")

        try:
            data = transforms({'image': entry['image'], 'label': entry['label']})
        except Exception as e:
            print(f"  Erro ao carregar: {e}")
            continue

        image_np = data['image'].numpy()
        label_np = data['label'].numpy()

        pred_np = predict(model, data['image'], DEVICE)
        dice    = compute_dice(pred_np, label_np[0])

        resultados.append({'case_id': case_id, 'dice': dice})
        visualize_case(case_id, image_np, label_np, pred_np, dice, OUTPUT_PATH)

    # ── Estatísticas finais ──────────────────────────────────────────────────
    dice_scores = [r['dice'] for r in resultados]

    print(f"\n{'='*55}")
    print(f"RESULTADOS FINAIS — SegResNet ({len(dice_scores)} casos)")
    print(f"{'='*55}")
    print(f"  Dice médio:  {np.mean(dice_scores):.4f}")
    print(f"  Dice mediana:{np.median(dice_scores):.4f}")
    print(f"  Dice mínimo: {np.min(dice_scores):.4f}")
    print(f"  Dice máximo: {np.max(dice_scores):.4f}")
    print(f"  Desvio pad:  {np.std(dice_scores):.4f}")

    faixas = {
        'Excelente (≥0.65)': sum(d >= 0.65 for d in dice_scores),
        'Bom (0.50–0.65)':   sum(0.50 <= d < 0.65 for d in dice_scores),
        'Moderado (0.35–0.50)': sum(0.35 <= d < 0.50 for d in dice_scores),
        'Fraco (0.20–0.35)': sum(0.20 <= d < 0.35 for d in dice_scores),
        'Falhou (<0.20)':    sum(d < 0.20 for d in dice_scores),
    }
    print(f"\n  Distribuição:")
    for faixa, count in faixas.items():
        barra = '█' * count
        print(f"    {faixa:25s} {count:2d} {barra}")

    # ── Top 5 melhores e piores ──────────────────────────────────────────────
    ordenados = sorted(resultados, key=lambda x: x['dice'], reverse=True)
    print(f"\n  Top 5 melhores:")
    for r in ordenados[:5]:
        print(f"    {r['case_id']}: {r['dice']:.3f}")
    print(f"\n  Top 5 piores:")
    for r in ordenados[-5:]:
        print(f"    {r['case_id']}: {r['dice']:.3f}")

    # ── Salva CSV com todos os resultados ────────────────────────────────────
    csv_path = os.path.join(OUTPUT_PATH, 'resultados_segresnet.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['case_id', 'dice', 'classificacao'])
        writer.writeheader()
        for r in ordenados:
            writer.writerow({
                'case_id': r['case_id'],
                'dice': f"{r['dice']:.4f}",
                'classificacao': classify_dice(r['dice']),
            })
    print(f"\n  CSV salvo: {csv_path}")
    print(f"  Imagens salvas em: {OUTPUT_PATH}")
