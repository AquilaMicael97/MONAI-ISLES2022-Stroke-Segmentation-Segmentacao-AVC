"""
Treinamento com SegResNet 3D — ISLES 2022
Arquitetura mais avançada que a UNet, com conexões residuais e dropout integrado.
Incorpora todas as lições aprendidas nos treinos anteriores:
  - DiceMetric com AsDiscrete (corrigido)
  - AMP (mixed precision)
  - SlidingWindowInferer na validação
  - Weight decay no otimizador
  - Dropout integrado ao SegResNet
  - Augmentação robusta
  - pos=3 (mais patches centrados em lesão)

Arquivos salvos em: training_output_segresnet/  (separado dos treinos anteriores)
"""

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from glob import glob
import warnings
warnings.filterwarnings('ignore')

from torch.optim import Adam

from monai.networks.nets import SegResNet
from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    Spacingd, CropForegroundd, ResizeWithPadOrCropd,
    RandCropByPosNegLabeld,
    NormalizeIntensityd, EnsureTyped,
    RandRotate90d, RandFlipd,
    RandGaussianNoised, RandScaleIntensityd, RandShiftIntensityd,
    AsDiscrete,
)
from monai.data import Dataset, DataLoader, pad_list_data_collate, decollate_batch
from monai.inferers import SlidingWindowInferer
from monai.utils import set_determinism
from dotenv import load_dotenv

load_dotenv()


# ============================================================================
# CUSTOM TRANSFORMS / COLLATE
# ============================================================================

class SelectFirstVolumed:
    """Seleciona o primeiro volume de DWI 4D: [C,V,H,W,D] → [C,H,W,D]"""
    def __init__(self, keys):
        self.keys = keys

    def __call__(self, data):
        for key in self.keys:
            if key in data:
                x = data[key]
                if hasattr(x, 'shape') and len(x.shape) == 5:
                    data[key] = x[:, 0, :, :, :]
        return data


def safe_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    return pad_list_data_collate(batch)


# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

_BASE        = os.getenv("BASE_PATH", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_PATH = os.getenv("DATASET_PATH")
OUTPUT_PATH  = os.path.join(_BASE, "training_output_segresnet")
VIZ_PATH     = os.path.join(OUTPUT_PATH, "visualizacoes_treino")
os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(VIZ_PATH, exist_ok=True)

# Quantos casos de validação visualizar a cada checkpoint
VIZ_CASES = 6

set_determinism(seed=42)
torch.manual_seed(42)


def _get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    try:
        import torch_directml
        dml = torch_directml.device()
        torch.nn.Conv3d(1, 1, 3).to(dml)(torch.randn(1, 1, 4, 4, 4).to(dml))
        return dml
    except Exception:
        pass
    return torch.device('cpu')


DEVICE = _get_device()

TRAINING_CONFIG = {
    'num_epochs': 50,
    'batch_size': 1,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'val_interval': 5,
    'early_stopping_patience': 20,
    'device': str(DEVICE),
    'num_workers': 0,
    'use_amp': DEVICE.type == 'cuda',
}

print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"   AMP: ativado")

# ============================================================================
# 1. DATASET
# ============================================================================

def build_dataset_index(dataset_path):
    dataset_index = []
    cases = sorted([d for d in os.listdir(dataset_path)
                   if d.startswith('sub-strokecase')])

    for case in cases:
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

        dataset_index.append({
            'case_id': case,
            'image': dwi_files[0],
            'label': seg_file,
        })

    return dataset_index


class CustomISLESDataset(Dataset):
    def __init__(self, dataset_index, transforms=None):
        self.dataset_index = dataset_index
        self.transforms = transforms

    def __len__(self):
        return len(self.dataset_index)

    def __getitem__(self, idx):
        entry = self.dataset_index[idx]
        data = {'image': entry['image'], 'case_id': entry['case_id']}
        if entry['label'] is not None:
            data['label'] = entry['label']

        if self.transforms:
            try:
                data = self.transforms(data)
            except Exception as e:
                print(f"Erro {entry['case_id']}: {e}")
                return None
        return data

# ============================================================================
# 2. TRANSFORMAÇÕES
# ============================================================================

PATCH_SIZE = (96, 96, 32)
VAL_SIZE   = (128, 128, 48)


def get_training_transforms():
    return Compose([
        LoadImaged(keys=['image', 'label'], ensure_channel_first=True, allow_missing_keys=True),
        EnsureChannelFirstd(keys=['image', 'label'], allow_missing_keys=True),
        SelectFirstVolumed(keys=['image', 'label']),
        Spacingd(keys=['image', 'label'], pixdim=(1.0, 1.0, 2.0),
                 mode=('bilinear', 'nearest'), allow_missing_keys=True),
        CropForegroundd(keys=['image', 'label'], source_key='image',
                        margin=10, allow_missing_keys=True),
        NormalizeIntensityd(keys=['image'], nonzero=True, channel_wise=True),
        # pos=3: 75% dos patches centrados em lesão
        RandCropByPosNegLabeld(
            keys=['image', 'label'],
            label_key='label',
            spatial_size=PATCH_SIZE,
            pos=3, neg=1,
            num_samples=4,
            allow_missing_keys=True,
        ),
        RandRotate90d(keys=['image', 'label'], prob=0.4, spatial_axes=(0, 1),
                      allow_missing_keys=True),
        RandFlipd(keys=['image', 'label'], prob=0.4, spatial_axis=0,
                  allow_missing_keys=True),
        RandFlipd(keys=['image', 'label'], prob=0.4, spatial_axis=1,
                  allow_missing_keys=True),
        RandGaussianNoised(keys=['image'], prob=0.2, std=0.05),
        RandScaleIntensityd(keys=['image'], factors=0.1, prob=0.3),
        RandShiftIntensityd(keys=['image'], offsets=0.1, prob=0.3),
        EnsureTyped(keys=['image', 'label'], dtype=torch.float32, allow_missing_keys=True),
    ])


def get_validation_transforms():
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
# 3. MODELO — SegResNet
# ============================================================================

def build_model(device):
    """
    SegResNet: encoder/decoder com blocos residuais.
    Vantagens sobre UNet simples:
      - Conexões residuais: gradiente flui melhor em redes profundas
      - Dropout integrado (dropout_prob)
      - Melhor generalização em datasets médicos pequenos
    """
    model = SegResNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=16,   # 32 estoura a VRAM da RTX 2050; 16 dá ~4.7M params
        dropout_prob=0.1,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Modelo SegResNet 3D — parâmetros treináveis: {num_params:,}")
    return model

# ============================================================================
# 3b. VISUALIZAÇÃO DE CHECKPOINT
# ============================================================================

def _find_best_slice(label_np):
    """Slice axial com mais voxels de lesão. label_np: [1, H, W, D]"""
    per_slice = label_np.sum(axis=(0, 1, 2))
    if per_slice.max() == 0:
        return label_np.shape[3] // 2
    return int(np.argmax(per_slice))


def _compute_dice(pred, label):
    pred  = pred.astype(bool)
    label = label.astype(bool)
    inter = (pred & label).sum()
    denom = pred.sum() + label.sum()
    return 1.0 if denom == 0 else 2 * inter / denom


def visualize_checkpoint_cases(model, val_index, val_transforms, epoch, val_dice, device):
    """
    Gera imagens de VIZ_CASES casos de validação e salva numa subpasta
    nomeada pela época e Dice. Chamado automaticamente ao salvar novo melhor modelo.
    """
    epoca_dir = os.path.join(VIZ_PATH, f'epoca_{epoch:02d}_dice{val_dice:.4f}')
    os.makedirs(epoca_dir, exist_ok=True)

    inferer   = SlidingWindowInferer(roi_size=VAL_SIZE, sw_batch_size=1, overlap=0.25)
    post_pred = AsDiscrete(argmax=True, to_onehot=2)

    model.eval()
    casos = val_index[:VIZ_CASES]

    for entry in casos:
        case_id = entry['case_id']
        try:
            data = val_transforms({'image': entry['image'], 'label': entry['label']})
        except Exception:
            continue

        image_tensor = data['image']
        label_np     = data['label'].numpy()           # [1, H, W, D]
        img_in       = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                output = inferer(img_in, model)

        pred_mask = post_pred(output[0].cpu())[1].numpy()   # [H, W, D]
        dice      = _compute_dice(pred_mask, label_np[0])

        best_slice  = _find_best_slice(label_np)
        img_slice   = image_tensor.numpy()[0, :, :, best_slice]
        label_slice = label_np[0, :, :, best_slice]
        pred_slice  = pred_mask[:, :, best_slice]

        vmin, vmax = np.percentile(img_slice[img_slice != 0], [1, 99]) if img_slice.any() else (0, 1)
        img_disp   = np.clip((img_slice - vmin) / (vmax - vmin + 1e-8), 0, 1)

        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        fig.suptitle(f"Época {epoch} | {case_id} | Dice: {dice:.3f}", fontsize=12)

        axes[0].imshow(img_disp, cmap='gray', origin='lower')
        axes[0].set_title('Imagem ADC')
        axes[0].axis('off')

        axes[1].imshow(img_disp, cmap='gray', origin='lower')
        axes[1].imshow(np.ma.masked_where(label_slice == 0, label_slice),
                       cmap='Greens', alpha=0.6, vmin=0, vmax=1, origin='lower')
        axes[1].set_title('Ground Truth')
        axes[1].axis('off')

        axes[2].imshow(img_disp, cmap='gray', origin='lower')
        axes[2].imshow(np.ma.masked_where(pred_slice == 0, pred_slice),
                       cmap='Reds', alpha=0.6, vmin=0, vmax=1, origin='lower')
        axes[2].set_title('Predição SegResNet')
        axes[2].axis('off')

        tp = (label_slice == 1) & (pred_slice == 1)
        fp = (label_slice == 0) & (pred_slice == 1)
        fn = (label_slice == 1) & (pred_slice == 0)
        overlay = np.zeros((*img_disp.shape, 4))
        overlay[tp] = [0, 1, 0, 0.7]
        overlay[fp] = [1, 0, 0, 0.7]
        overlay[fn] = [0, 0, 1, 0.7]

        axes[3].imshow(img_disp, cmap='gray', origin='lower')
        axes[3].imshow(overlay, origin='lower')
        axes[3].set_title('Overlay (verde=TP, verm=FP, azul=FN)')
        axes[3].axis('off')
        axes[3].legend(handles=[
            mpatches.Patch(color='green', label='TP'),
            mpatches.Patch(color='red',   label='FP'),
            mpatches.Patch(color='blue',  label='FN'),
        ], loc='lower right', fontsize=7)

        plt.tight_layout()
        plt.savefig(os.path.join(epoca_dir, f'{case_id}_dice{dice:.3f}.png'),
                    dpi=100, bbox_inches='tight')
        plt.close()

    print(f"   Visualizações salvas em: {epoca_dir}")
    model.train()


# ============================================================================
# 4. TREINAMENTO
# ============================================================================

class Trainer:
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.config = config
        self.use_amp = config.get('use_amp', False)

        # lambda_focal=2.0: menos agressivo que o original (era 5.0)
        self.loss_fn = DiceFocalLoss(
            to_onehot_y=True,
            softmax=True,
            gamma=2.0,
            lambda_dice=1.0,
            lambda_focal=2.0,
        )

        self.optimizer = Adam(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=5
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.dice_metric = DiceMetric(include_background=False, reduction='mean')
        self.post_pred  = AsDiscrete(argmax=True, to_onehot=2)
        self.post_label = AsDiscrete(to_onehot=2)

        self.inferer = SlidingWindowInferer(
            roi_size=VAL_SIZE,
            sw_batch_size=2,
            overlap=0.25,
        )

        self.history = {'train_loss': [], 'val_loss': [], 'val_dice': []}

    def train_epoch(self, train_loader):
        self.model.train()
        epoch_loss, step = 0, 0

        for batch in train_loader:
            if batch is None or 'image' not in batch:
                continue

            step += 1
            inputs = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            self.optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=self.use_amp):
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            epoch_loss += loss.item()
            if step % 10 == 0:
                print(f"   Step {step}: Loss = {loss.item():.4f}")

        return epoch_loss / max(step, 1)

    def validate(self, val_loader):
        self.model.eval()
        val_loss, step = 0, 0

        with torch.no_grad():
            for batch in val_loader:
                if batch is None or 'image' not in batch:
                    continue

                step += 1
                inputs = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)

                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    outputs = self.inferer(inputs, self.model)
                    loss = self.loss_fn(outputs, labels)

                val_loss += loss.item()

                outputs_list = decollate_batch(outputs)
                labels_list  = decollate_batch(labels)
                pred_one_hot  = [self.post_pred(p)  for p in outputs_list]
                label_one_hot = [self.post_label(l) for l in labels_list]
                self.dice_metric(y_pred=pred_one_hot, y=label_one_hot)

        avg_val_loss = val_loss / max(step, 1)
        avg_dice = self.dice_metric.aggregate().item()
        self.dice_metric.reset()
        return avg_val_loss, avg_dice

    def fit(self, train_loader, val_loader, val_index=None, val_transforms=None):
        print("\n" + "="*60)
        print("INICIANDO TREINAMENTO — SegResNet")
        print("="*60)

        best_val_dice = 0
        patience_counter = 0

        for epoch in range(self.config['num_epochs']):
            print(f"\nÉpoca {epoch+1}/{self.config['num_epochs']}")

            train_loss = self.train_epoch(train_loader)
            print(f"   Train Loss: {train_loss:.4f}")
            self.history['train_loss'].append(train_loss)

            if (epoch + 1) % self.config['val_interval'] == 0:
                val_loss, val_dice = self.validate(val_loader)
                print(f"   Val Loss:  {val_loss:.4f}")
                print(f"   Val Dice:  {val_dice:.4f}")

                self.history['val_loss'].append(val_loss)
                self.history['val_dice'].append(val_dice)

                if val_dice > best_val_dice:
                    best_val_dice = val_dice
                    patience_counter = 0
                    self._save('best_model_segresnet.pt')
                    print(f"   Novo melhor modelo! (Dice: {best_val_dice:.4f})")
                    # Gera visualizações automaticamente ao salvar novo melhor modelo
                    if val_index is not None and val_transforms is not None:
                        visualize_checkpoint_cases(
                            self.model, val_index, val_transforms,
                            epoch + 1, val_dice, self.device
                        )
                else:
                    patience_counter += 1
                    print(f"   Sem melhora ({patience_counter}/{self.config['early_stopping_patience']})")

                self.scheduler.step(val_dice)

                if patience_counter >= self.config['early_stopping_patience']:
                    print(f"\nEarly stopping após {epoch+1} épocas")
                    break

        print(f"\nTreinamento concluído! Melhor Dice: {best_val_dice:.4f}")
        self._plot(best_val_dice)

    def _save(self, filename):
        path = os.path.join(OUTPUT_PATH, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'best_val_dice': max(self.history['val_dice']) if self.history['val_dice'] else 0,
        }, path)
        print(f"   Checkpoint salvo: {filename}")

    def _plot(self, best_dice):
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))

        axes[0].plot(self.history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(self.history['val_loss'],   label='Val Loss',   marker='s')
        axes[0].set_xlabel('Época')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss — SegResNet')
        axes[0].legend()
        axes[0].grid()

        axes[1].plot(self.history['val_dice'], label='Val Dice', marker='o', color='green')
        axes[1].axhline(y=0.3277, color='gray',    linestyle='--', label='UNet baseline (0.3277)')
        axes[1].axhline(y=best_dice, color='green', linestyle=':',  label=f'SegResNet melhor ({best_dice:.4f})')
        axes[1].set_xlabel('Época de Validação')
        axes[1].set_ylabel('Dice Score')
        axes[1].set_title('Dice Score — SegResNet')
        axes[1].legend()
        axes[1].grid()

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_PATH, 'segresnet_history.png'), dpi=100)
        print(f"Gráfico salvo: segresnet_history.png")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\nTreinamento SegResNet — ISLES 2022\n")

    dataset_index = build_dataset_index(DATASET_PATH)
    print(f"{len(dataset_index)} casos encontrados")

    if not dataset_index:
        print("Nenhum caso encontrado.")
        exit(1)

    num_train = int(0.8 * len(dataset_index))
    train_index = dataset_index[:num_train]
    val_index   = dataset_index[num_train:]
    print(f"Split: {len(train_index)} treino / {len(val_index)} validação")

    train_dataset = CustomISLESDataset(train_index, transforms=get_training_transforms())
    val_dataset   = CustomISLESDataset(val_index,   transforms=get_validation_transforms())

    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAINING_CONFIG['batch_size'],
        shuffle=True,
        num_workers=TRAINING_CONFIG['num_workers'],
        collate_fn=safe_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=TRAINING_CONFIG['num_workers'],
        collate_fn=safe_collate_fn,
    )

    model = build_model(DEVICE)
    trainer = Trainer(model, DEVICE, TRAINING_CONFIG)
    trainer.fit(train_loader, val_loader,
                val_index=val_index,
                val_transforms=get_validation_transforms())

    config_save = TRAINING_CONFIG.copy()
    with open(os.path.join(OUTPUT_PATH, 'segresnet_config.json'), 'w') as f:
        json.dump(config_save, f, indent=2)

    print(f"\nTodos os arquivos salvos em: {OUTPUT_PATH}")