"""
Visualização dos resultados de segmentação do modelo treinado.
Gera imagens comparando: imagem original | máscara real | predição do modelo
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from glob import glob
from pathlib import Path

from monai.networks.nets import UNet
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
MODEL_PATH   = os.getenv("MODEL_PATH",   os.path.join(_BASE, "training_output", "best_model.pt"))
OUTPUT_PATH  = os.path.join(_BASE, "training_output", "visualizacoes")
os.makedirs(OUTPUT_PATH, exist_ok=True)

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
VAL_SIZE = (128, 128, 48)

# Quantos casos visualizar (os últimos 20% do dataset = validação)
NUM_CASOS = 6


# ============================================================================
# TRANSFORM (igual à validação do treino)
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
# CARREGAR DATASET (apenas validação = últimos 20%)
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
# CARREGAR MODELO
# ============================================================================

def load_model(model_path, device):
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(32, 64, 128, 256),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Modelo carregado: {model_path}")
    return model


# ============================================================================
# INFERÊNCIA
# ============================================================================

def predict(model, image_tensor, device):
    """Roda inferência com SlidingWindowInferer e retorna máscara binária."""
    inferer = SlidingWindowInferer(roi_size=VAL_SIZE, sw_batch_size=1, overlap=0.25)
    post_pred = AsDiscrete(argmax=True, to_onehot=2)

    image_tensor = image_tensor.unsqueeze(0).to(device)  # [1, C, H, W, D]

    with torch.no_grad():
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            output = inferer(image_tensor, model)

    # batch=1, então pega direto o índice [0] sem decollate_batch
    pred_one_hot = post_pred(output[0].cpu())  # [2, H, W, D]
    pred_mask = pred_one_hot[1].numpy()        # canal 1 = lesão
    return pred_mask


# ============================================================================
# ENCONTRAR MELHOR SLICE (onde há mais lesão)
# ============================================================================

def find_best_slice(label_np):
    """Retorna o índice do slice axial (eixo D) com mais voxels de lesão.
    label_np tem shape [1, H, W, D], então somamos sobre (0, 1, 2)."""
    lesion_per_slice = label_np.sum(axis=(0, 1, 2))  # shape (D,)
    if lesion_per_slice.max() == 0:
        return label_np.shape[3] // 2
    return int(np.argmax(lesion_per_slice))


# ============================================================================
# VISUALIZAÇÃO
# ============================================================================

def compute_dice(pred, label):
    pred = pred.astype(bool)
    label = label.astype(bool)
    intersection = (pred & label).sum()
    if pred.sum() + label.sum() == 0:
        return 1.0
    return 2 * intersection / (pred.sum() + label.sum())


def visualize_case(case_id, image_np, label_np, pred_np, dice, output_path):
    """
    Gera figura com 4 colunas:
    1. Imagem original
    2. Máscara real (ground truth)
    3. Predição do modelo
    4. Overlay (imagem + GT em verde + pred em vermelho)
    """
    best_slice = find_best_slice(label_np)

    img_slice   = image_np[0, :, :, best_slice]
    label_slice = label_np[0, :, :, best_slice]
    pred_slice  = pred_np[:, :, best_slice]

    # Normaliza imagem para [0, 1] para exibição
    vmin, vmax = np.percentile(img_slice[img_slice != 0], [1, 99]) if img_slice.any() else (0, 1)
    img_display = np.clip((img_slice - vmin) / (vmax - vmin + 1e-8), 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle(f"{case_id} | Slice axial {best_slice} | Dice: {dice:.3f}", fontsize=13)

    # 1. Imagem original
    axes[0].imshow(img_display, cmap='gray', origin='lower')
    axes[0].set_title('Imagem (ADC/DWI)')
    axes[0].axis('off')

    # 2. Ground truth
    axes[1].imshow(img_display, cmap='gray', origin='lower')
    axes[1].imshow(np.ma.masked_where(label_slice == 0, label_slice),
                   cmap='Greens', alpha=0.6, vmin=0, vmax=1, origin='lower')
    axes[1].set_title('Máscara Real (Ground Truth)')
    axes[1].axis('off')

    # 3. Predição
    axes[2].imshow(img_display, cmap='gray', origin='lower')
    axes[2].imshow(np.ma.masked_where(pred_slice == 0, pred_slice),
                   cmap='Reds', alpha=0.6, vmin=0, vmax=1, origin='lower')
    axes[2].set_title(f'Predição do Modelo')
    axes[2].axis('off')

    # 4. Overlay comparativo
    axes[3].imshow(img_display, cmap='gray', origin='lower')
    # Verde = acerto (verdadeiro positivo)
    tp = (label_slice == 1) & (pred_slice == 1)
    # Vermelho = falso positivo (previu lesão onde não há)
    fp = (label_slice == 0) & (pred_slice == 1)
    # Azul = falso negativo (não detectou lesão real)
    fn = (label_slice == 1) & (pred_slice == 0)

    overlay = np.zeros((*img_display.shape, 4))
    overlay[tp] = [0, 1, 0, 0.7]   # verde
    overlay[fp] = [1, 0, 0, 0.7]   # vermelho
    overlay[fn] = [0, 0, 1, 0.7]   # azul

    axes[3].imshow(overlay, origin='lower')
    axes[3].set_title('Overlay (verde=TP, vermelho=FP, azul=FN)')
    axes[3].axis('off')

    # Legenda
    legend = [
        mpatches.Patch(color='green',  label='Acerto (TP)'),
        mpatches.Patch(color='red',    label='Falso Positivo (FP)'),
        mpatches.Patch(color='blue',   label='Não detectado (FN)'),
    ]
    axes[3].legend(handles=legend, loc='lower right', fontsize=7)

    plt.tight_layout()
    save_path = os.path.join(output_path, f'{case_id}_dice{dice:.3f}.png')
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Salvo: {save_path}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print(f"\nVisualizacao de Resultados — ISLES 2022")
    print(f"Device: {DEVICE}\n")

    val_index = build_val_index(DATASET_PATH)
    print(f"{len(val_index)} casos de validação encontrados")

    model = load_model(MODEL_PATH, DEVICE)
    transforms = get_transforms()

    casos_para_visualizar = val_index[:NUM_CASOS]
    dice_scores = []

    for i, entry in enumerate(casos_para_visualizar):
        case_id = entry['case_id']
        print(f"\n[{i+1}/{len(casos_para_visualizar)}] {case_id}")

        try:
            data = transforms({'image': entry['image'], 'label': entry['label']})
        except Exception as e:
            print(f"  Erro ao carregar: {e}")
            continue

        image_tensor = data['image']   # [1, H, W, D]
        label_tensor = data['label']   # [1, H, W, D]

        image_np = image_tensor.numpy()
        label_np = label_tensor.numpy()

        pred_np = predict(model, image_tensor, DEVICE)

        dice = compute_dice(pred_np, label_np[0])
        dice_scores.append(dice)
        print(f"  Dice: {dice:.3f}")

        visualize_case(case_id, image_np, label_np, pred_np, dice, OUTPUT_PATH)

    print(f"\n{'='*50}")
    print(f"Dice médio nos {len(dice_scores)} casos: {np.mean(dice_scores):.3f}")
    print(f"Dice mínimo: {np.min(dice_scores):.3f}")
    print(f"Dice máximo: {np.max(dice_scores):.3f}")
    print(f"\nImagens salvas em: {OUTPUT_PATH}")
