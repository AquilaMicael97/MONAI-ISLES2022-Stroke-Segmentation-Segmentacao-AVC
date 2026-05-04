"""
Pipeline de Pré-processamento com MONAI para ISLES 2022 (BIDS)
Prepara dados para treinamento de modelos de segmentação
"""

import os
import json
from glob import glob
import matplotlib.pyplot as plt
from typing import Dict, List
from dotenv import load_dotenv

load_dotenv()

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    CropForegroundd,
    ResizeWithPadOrCropd,
    NormalizeIntensityd,
    EnsureTyped,
)
from monai.data import Dataset, DataLoader, pad_list_data_collate
import torch

# ============================================================================
# CUSTOM TRANSFORMS
# ============================================================================

class SelectVolumned(object):
    """
    Seleciona o primeiro volume (b0) de uma imagem 4D (múltiplos b-values)
    Reduz de [C, V, H, W, D] para [C, 1, H, W, D] ou [C, H, W, D]
    """
    def __init__(self, keys):
        self.keys = keys

    def __call__(self, data):
        for key in self.keys:
            if key in data:
                img = data[key]
                # Se é 5D [C, V, H, W, D], seleciona primeiro volume → [C, H, W, D]
                if hasattr(img, 'shape') and len(img.shape) == 5:
                    data[key] = img[:, 0, :, :, :]
        return data

def safe_collate_fn(batch):
    """
    Collate function que filtra None values E faz padding automático
    para tensores de tamanhos diferentes
    """
    # Remover None values
    batch = [item for item in batch if item is not None]

    if len(batch) == 0:
        return None

    # Usar pad_list_data_collate do MONAI que trata tamanhos diferentes
    # Ele faz padding automático para o maior tamanho no batch
    return pad_list_data_collate(batch)

# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

_BASE        = os.getenv("BASE_PATH", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_PATH = os.getenv("DATASET_PATH")
OUTPUT_PATH  = os.path.join(_BASE, "preprocessed")

# Criar pasta de saída
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Configurações de preprocessamento
CONFIG = {
    'spacing': (1.0, 1.0, 3.0),
    'roi_size': (224, 224, 48),
}

# ============================================================================
# 1. CONSTRUIR ÍNDICE DO DATASET (BIDS)
# ============================================================================

def build_dataset_index(dataset_path: str) -> List[Dict]:
    """Constrói índice do dataset - estrutura BIDS"""
    print("Construindo índice do dataset (BIDS)...")

    dataset_index = []

    # Procurar todos os casos
    cases = sorted([d for d in os.listdir(dataset_path)
                   if d.startswith('sub-strokecase')])

    for case in cases:
        case_path = os.path.join(dataset_path, case, 'ses-0001')

        if not os.path.exists(case_path):
            continue

        # Preferir ADC map (3D) sobre raw DWI (4D com múltiplos b-values)
        dwi_files = glob(os.path.join(case_path, 'dwi', '*adc.nii.gz'))
        if not dwi_files:
            dwi_files = glob(os.path.join(case_path, 'dwi', '*dwi.nii.gz'))
        if not dwi_files:
            continue

        dwi_file = dwi_files[0]

        # Procurar segmentação em derivatives
        seg_path = os.path.join(dataset_path, 'derivatives', case, 'ses-0001')
        seg_file = None
        if os.path.exists(seg_path):
            seg_files = glob(os.path.join(seg_path, '*msk.nii.gz'))
            if seg_files:
                seg_file = seg_files[0]

        entry = {
            'case_id': case,
            'case_path': case_path,
            'image': dwi_file,
            'label': seg_file,
        }
        dataset_index.append(entry)

    print(f"✅ {len(dataset_index)} casos encontrados")
    return dataset_index

# ============================================================================
# 2. TRANSFORMAÇÕES MONAI
# ============================================================================

def get_monai_transforms(training: bool = True):
    """Define transformações MONAI para pré-processamento"""

    basic_transforms = [
        LoadImaged(keys=['image', 'label'], ensure_channel_first=True, allow_missing_keys=True),
        EnsureChannelFirstd(keys=['image', 'label'], allow_missing_keys=True),
        # NOVO: Seleciona primeiro volume (b0) de DWI 4D → 3D+channel
        SelectVolumned(keys=['image', 'label']),
        Spacingd(
            keys=['image', 'label'],
            pixdim=CONFIG['spacing'],
            mode=('bilinear', 'nearest'),
            allow_missing_keys=True,
        ),
        NormalizeIntensityd(
            keys=['image'],
            nonzero=True,
            channel_wise=True,
        ),
        CropForegroundd(
            keys=['image', 'label'],
            source_key='image',
            margin=5,
            allow_missing_keys=True,
        ),
        ResizeWithPadOrCropd(
            keys=['image', 'label'],
            spatial_size=CONFIG['roi_size'],
            allow_missing_keys=True,
        ),
        EnsureTyped(keys=['image', 'label'], dtype=torch.float32, allow_missing_keys=True),
    ]

    if training:
        from monai.transforms import (
            RandRotate90d,
            RandFlipd,
            RandGaussianNoised,
        )

        augmentation_transforms = [
            RandRotate90d(keys=['image', 'label'], prob=0.3, spatial_axes=(0, 1), allow_missing_keys=True),
            RandFlipd(keys=['image', 'label'], prob=0.2, spatial_axis=0, allow_missing_keys=True),
            RandFlipd(keys=['image', 'label'], prob=0.2, spatial_axis=1, allow_missing_keys=True),
            RandGaussianNoised(keys=['image'], prob=0.1, std=0.01),
        ]
        return Compose(basic_transforms + augmentation_transforms)
    else:
        return Compose(basic_transforms)

# ============================================================================
# 3. DATASET CUSTOMIZADO
# ============================================================================

class ISLESDataset(Dataset):
    """Dataset customizado para ISLES 2022"""

    def __init__(self, dataset_index: List[Dict], transforms=None,
                 use_label: bool = True):
        self.dataset_index = dataset_index
        self.transforms = transforms
        self.use_label = use_label

    def __len__(self):
        return len(self.dataset_index)

    def __getitem__(self, idx: int) -> Dict:
        entry = self.dataset_index[idx]

        data = {
            'image': entry['image'],
            'case_id': entry['case_id'],
        }

        if self.use_label and entry['label']:
            data['label'] = entry['label']

        if self.transforms:
            try:
                data = self.transforms(data)
            except Exception as e:
                print(f"⚠️  Erro ao processar {entry['case_id']}: {str(e)}")
                return None

        return data

# ============================================================================
# 4. TESTE DO PIPELINE
# ============================================================================

def test_pipeline(dataset_index: List[Dict], num_samples: int = 2):
    """Testa o pipeline de transformações"""
    print("\n" + "="*70)
    print("TESTANDO PIPELINE DE PRÉ-PROCESSAMENTO")
    print("="*70)

    transforms = get_monai_transforms(training=False)
    dataset = ISLESDataset(dataset_index, transforms=transforms)

    print(f"Dataset size: {len(dataset)}")

    for i in range(min(num_samples, len(dataset))):
        print(f"\n📄 Amostra {i+1}/{min(num_samples, len(dataset))}")

        sample = dataset[i]
        if sample is None:
            print("   ⚠️  Falha ao processar")
            continue

        case_id = sample['case_id']
        image = sample['image']

        print(f"   Case ID: {case_id}")
        print(f"   Image shape: {image.shape}")
        print(f"   Image dtype: {image.dtype}")
        print(f"   Image range: [{image.min():.2f}, {image.max():.2f}]")

        if 'label' in sample and sample['label'] is not None:
            label = sample['label']
            unique_labels = torch.unique(label)
            print(f"   Label shape: {label.shape}")
            print(f"   Unique labels: {unique_labels.tolist()}")

    print("\n✅ Teste concluído!")

# ============================================================================
# 5. CRIAR DATALOADER
# ============================================================================

def create_dataloader(dataset_index: List[Dict],
                     batch_size: int = 2,
                     num_workers: int = 0,
                     training: bool = True) -> DataLoader:
    """Cria um DataLoader MONAI com collate_fn seguro"""
    transforms = get_monai_transforms(training=training)
    dataset = ISLESDataset(dataset_index, transforms=transforms)

    # Validar dataset (opcional, apenas para logging)
    valid_indices = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        if sample is not None:
            valid_indices.append(idx)

    print(f"Dataset válido: {len(valid_indices)}/{len(dataset)} casos")

    valid_dataset = torch.utils.data.Subset(dataset, valid_indices)

    # NOVO: Usar safe_collate_fn que filtra None values
    dataloader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        collate_fn=safe_collate_fn,  # ← Função segura
    )

    return dataloader

# ============================================================================
# 6. VISUALIZAR BATCH
# ============================================================================

def visualize_batch(dataloader: DataLoader, num_batches: int = 1):
    """Visualiza um batch do dataloader"""
    print("\n" + "="*70)
    print("VISUALIZANDO BATCH")
    print("="*70)

    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= num_batches:
            break

        images = batch['image']
        case_ids = batch['case_id']

        print(f"\nBatch {batch_idx + 1}:")
        print(f"  Images shape: {images.shape}")
        print(f"  Case IDs: {case_ids}")

        img = images[0, 0].numpy()
        mid_slice = img.shape[2] // 2
        slice_data = img[:, :, mid_slice]

        _, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(slice_data, cmap='gray')
        ax.set_title(f"Amostra: {case_ids[0]}")
        ax.axis('off')
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        filepath = os.path.join(OUTPUT_PATH, f'batch_visualization_{batch_idx}.png')
        plt.savefig(filepath, dpi=100)
        print(f"  ✅ Visualização salva")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n🔧 Pipeline MONAI - Pré-processamento ISLES 2022 (BIDS)\n")

    dataset_index = build_dataset_index(DATASET_PATH)

    if dataset_index:
        test_pipeline(dataset_index, num_samples=3)

        print("\n" + "="*70)
        print("CRIANDO DATALOADER")
        print("="*70)
        train_loader = create_dataloader(dataset_index, batch_size=2, training=True)
        print(f"✅ DataLoader criado com {len(train_loader)} batches")

        visualize_batch(train_loader, num_batches=1)

        config_path = os.path.join(OUTPUT_PATH, 'preprocessing_config.json')
        with open(config_path, 'w') as f:
            json.dump(CONFIG, f, indent=2)
        print(f"\n✅ Configuração salva em: {config_path}")

    else:
        print("❌ Nenhum caso encontrado no dataset")
