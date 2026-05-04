"""
Treinamento de Modelo de Segmentação com MONAI para ISLES 2022 (BIDS)
Usa UNet 3D para segmentar lesões isquêmicas
"""

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from glob import glob
import warnings
warnings.filterwarnings('ignore')

from torch.optim import Adam

from monai.networks.nets import UNet
from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    Spacingd, CropForegroundd, ResizeWithPadOrCropd,
    RandCropByPosNegLabeld,
    NormalizeIntensityd, EnsureTyped,
    RandRotate90d, RandFlipd, RandGaussianNoised,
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
OUTPUT_PATH  = os.path.join(_BASE, "training_output")
os.makedirs(OUTPUT_PATH, exist_ok=True)

set_determinism(seed=42)
torch.manual_seed(42)


def _get_device():
    """Seleciona CUDA (NVIDIA) se disponível, caso contrário CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    # DirectML (AMD/Intel) como fallback — não suporta Conv3D na maioria dos casos
    try:
        import torch_directml
        dml = torch_directml.device()
        _t = torch.randn(1, 1, 4, 4, 4).to(dml)
        _c = torch.nn.Conv3d(1, 1, 3).to(dml)
        _c(_t)
        return dml
    except Exception:
        pass
    return torch.device('cpu')


DEVICE = _get_device()

TRAINING_CONFIG = {
    'num_epochs': 100,
    'batch_size': 2,
    'learning_rate': 1e-4,
    'val_interval': 5,
    'early_stopping_patience': 20,
    'device': str(DEVICE),
    'num_workers': 0,
    'use_amp': DEVICE.type == 'cuda',
}

print(f"Usando device: {DEVICE}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"   AMP (mixed precision): ativado")

# ============================================================================
# 1. DATASET (BIDS)
# ============================================================================

def build_dataset_index(dataset_path: str):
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
        dwi_file = dwi_files[0]

        seg_path = os.path.join(dataset_path, 'derivatives', case, 'ses-0001')
        seg_file = None
        if os.path.exists(seg_path):
            seg_files = glob(os.path.join(seg_path, '*msk.nii.gz'))
            if seg_files:
                seg_file = seg_files[0]

        dataset_index.append({
            'case_id': case,
            'image': dwi_file,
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
        # pos=2, neg=1: 2/3 dos patches centrados em voxels de lesão
        RandCropByPosNegLabeld(
            keys=['image', 'label'],
            label_key='label',
            spatial_size=PATCH_SIZE,
            pos=2, neg=1,
            num_samples=4,
            allow_missing_keys=True,
        ),
        RandRotate90d(keys=['image', 'label'], prob=0.3, spatial_axes=(0, 1),
                      allow_missing_keys=True),
        RandFlipd(keys=['image', 'label'], prob=0.3, spatial_axis=0,
                  allow_missing_keys=True),
        RandFlipd(keys=['image', 'label'], prob=0.3, spatial_axis=1,
                  allow_missing_keys=True),
        RandGaussianNoised(keys=['image'], prob=0.15, std=0.05),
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
# 3. MODELO
# ============================================================================

def build_model(device):
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(32, 64, 128, 256),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Modelo UNet 3D — parâmetros treináveis: {num_params:,}")
    return model

# ============================================================================
# 4. TREINAMENTO
# ============================================================================

class Trainer:
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.config = config
        self.use_amp = config.get('use_amp', False)

        self.loss_fn = DiceFocalLoss(
            to_onehot_y=True,
            softmax=True,
            gamma=2.0,
            lambda_dice=1.0,
            lambda_focal=5.0,
        )
        self.optimizer = Adam(model.parameters(), lr=config['learning_rate'])
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=5
        )
        # GradScaler só funciona com CUDA
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.dice_metric = DiceMetric(include_background=False, reduction='mean')

        # Post-processing: converte logits → classe discreta → one-hot para o DiceMetric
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

            with torch.cuda.amp.autocast(enabled=self.use_amp):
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

                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    # SlidingWindowInferer lida com volumes maiores que a VRAM
                    outputs = self.inferer(inputs, self.model)
                    loss = self.loss_fn(outputs, labels)

                val_loss += loss.item()

                # Converte cada amostra do batch individualmente para one-hot discreto
                outputs_list = decollate_batch(outputs)
                labels_list  = decollate_batch(labels)
                pred_one_hot  = [self.post_pred(p)  for p in outputs_list]
                label_one_hot = [self.post_label(l) for l in labels_list]

                # Acumula — aggregate() só é chamado depois do loop
                self.dice_metric(y_pred=pred_one_hot, y=label_one_hot)

        avg_val_loss = val_loss / max(step, 1)
        avg_dice = self.dice_metric.aggregate().item()
        self.dice_metric.reset()

        return avg_val_loss, avg_dice

    def fit(self, train_loader, val_loader):
        print("\n" + "="*60)
        print("INICIANDO TREINAMENTO")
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
                    self.save_checkpoint('best_model.pt')
                    print(f"   Novo melhor modelo! (Dice: {best_val_dice:.4f})")
                else:
                    patience_counter += 1

                self.scheduler.step(val_dice)

                if patience_counter >= self.config['early_stopping_patience']:
                    print(f"\nEarly stopping após {epoch+1} épocas")
                    break

        print("\nTreinamento concluído!")
        self.plot_history()

    def save_checkpoint(self, filename):
        path = os.path.join(OUTPUT_PATH, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
        }, path)
        print(f"   Checkpoint salvo: {filename}")

    def plot_history(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))

        axes[0].plot(self.history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(self.history['val_loss'], label='Val Loss', marker='s')
        axes[0].set_xlabel('Época')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss durante Treinamento')
        axes[0].legend()
        axes[0].grid()

        axes[1].plot(self.history['val_dice'], label='Val Dice', marker='o', color='green')
        axes[1].set_xlabel('Época de Validação')
        axes[1].set_ylabel('Dice Score')
        axes[1].set_title('Dice Score durante Validação')
        axes[1].legend()
        axes[1].grid()

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_PATH, 'training_history.png'), dpi=100)
        print(f"Gráfico salvo: training_history.png")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\nTreinamento MONAI - ISLES 2022\n")

    dataset_index = build_dataset_index(DATASET_PATH)
    print(f"{len(dataset_index)} casos encontrados")

    if not dataset_index:
        print("Nenhum caso com segmentação encontrado")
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
    trainer.fit(train_loader, val_loader)

    with open(os.path.join(OUTPUT_PATH, 'training_config.json'), 'w') as f:
        json.dump(TRAINING_CONFIG, f, indent=2)

    print(f"\nArquivos salvos em: {OUTPUT_PATH}")
