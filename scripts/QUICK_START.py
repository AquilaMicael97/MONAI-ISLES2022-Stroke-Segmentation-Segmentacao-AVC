"""
⚡ QUICK START - MONAI com ISLES 2022 (BIDS)
Versão simplificada para começar rapidinho
"""

import os
import torch
import numpy as np
from pathlib import Path
from glob import glob
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# Verificar Ambiente
# ============================================================================

print("🔍 VERIFICANDO AMBIENTE\n")

# Check MONAI
try:
    import monai
    print(f"✅ MONAI {monai.__version__}")
except ImportError:
    print("❌ MONAI não instalado. Rode: pip install monai")
    exit(1)

# Check PyTorch
print(f"✅ PyTorch {torch.__version__}")

# Check GPU
if torch.cuda.is_available():
    print(f"✅ GPU disponível: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  GPU não detectada (usará CPU, mais lento)")

# Check Dataset
_BASE        = os.getenv("BASE_PATH", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_PATH = os.getenv("DATASET_PATH")
if os.path.exists(DATASET_PATH):
    print(f"✅ Dataset encontrado: {DATASET_PATH}")
    num_cases = len([d for d in os.listdir(DATASET_PATH) if d.startswith('sub-strokecase')])
    print(f"   {num_cases} casos disponíveis\n")
else:
    print(f"⚠️  Dataset NÃO encontrado em {DATASET_PATH}")
    print(f"   Continuando mesmo assim...\n")

# ============================================================================
# PASSO 1: Explorar Um Caso (BIDS)
# ============================================================================

if os.path.exists(DATASET_PATH):
    print("=" * 70)
    print("PASSO 1: EXPLORAR UM CASO (BIDS)")
    print("=" * 70)

    import nibabel as nib

    # Pegar primeiro caso
    cases = sorted([d for d in os.listdir(DATASET_PATH) if d.startswith('sub-strokecase')])

    if cases:
        first_case = cases[0]
        case_path = os.path.join(DATASET_PATH, first_case, 'ses-0001')

        print(f"\n📁 Analisando: {first_case}\n")

        if os.path.exists(case_path):
            # Procurar arquivos NIfTI
            nifti_files = glob(os.path.join(case_path, '**/*.nii.gz'), recursive=True)

            for filepath in sorted(nifti_files):
                img = nib.load(filepath)
                size_mb = os.path.getsize(filepath) / (1024*1024)
                filename = os.path.basename(filepath)
                print(f"   {filename}")
                print(f"      Shape: {img.shape} | Size: {size_mb:.1f} MB")
        else:
            print(f"   ⚠️  Pasta ses-0001 não encontrada")

    # ============================================================================
    # PASSO 2: Carregar e Visualizar com MONAI
    # ============================================================================

    print("\n" + "=" * 70)
    print("PASSO 2: CARREGAR IMAGEM COM MONAI")
    print("=" * 70)

    from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd
    import matplotlib.pyplot as plt

    # Encontrar arquivo DWI
    if cases:
        case_path = os.path.join(DATASET_PATH, cases[0], 'ses-0001', 'dwi')
        dwi_file = glob(os.path.join(case_path, '*dwi.nii.gz'))

        if dwi_file:
            dwi_file = dwi_file[0]
            print(f"\n✅ Carregando: {os.path.basename(dwi_file)}")

            transform = Compose([
                LoadImaged(keys=['image']),
                EnsureChannelFirstd(keys=['image']),
            ])

            data = transform({'image': dwi_file})
            image = data['image']

            print(f"   Shape após carga: {image.shape}")
            print(f"   Tipo: {image.dtype}")
            print(f"   Range: [{image.min():.2f}, {image.max():.2f}]")

            # Visualizar
            mid_slice = image.shape[3] // 2
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))

            fig.suptitle(f'DWI - {cases[0]}', fontsize=12, fontweight='bold')

            slices = [mid_slice - 5, mid_slice, mid_slice + 5]
            for idx, s in enumerate(slices):
                s = max(0, min(s, image.shape[3] - 1))
                slice_data = image[0, 0, :, :, s]
                axes[idx].imshow(slice_data, cmap='gray')
                axes[idx].set_title(f'Fatia {s}')
                axes[idx].axis('off')

            plt.tight_layout()
            output_file = os.path.join(_BASE, "dwi_sample.png")
            plt.savefig(output_file, dpi=100, bbox_inches='tight')
            print(f"\n✅ Visualização salva em: {output_file}")

# ============================================================================
# PASSO 3: Criar DataLoader
# ============================================================================

print("\n" + "=" * 70)
print("PASSO 3: CRIAR DATALOADER COM MONAI")
print("=" * 70)

from monai.data import Dataset, DataLoader
from monai.transforms import (
    Orientationd, Spacingd, NormalizeIntensityd,
    CropForegroundd, EnsureTyped
)

if os.path.exists(DATASET_PATH):
    # Construir lista de casos - ESTRUTURA BIDS
    dataset_list = []
    cases = sorted([d for d in os.listdir(DATASET_PATH) if d.startswith('sub-strokecase')])[:10]

    for case in cases:
        case_path = os.path.join(DATASET_PATH, case, 'ses-0001')

        # Procurar DWI
        dwi_files = glob(os.path.join(case_path, 'dwi', '*dwi.nii.gz'))
        if dwi_files:
            dwi_file = dwi_files[0]

            # Procurar segmentação em derivatives
            seg_file = os.path.join(DATASET_PATH, 'derivatives', case, 'ses-0001', f'{case}_ses-0001_msk.nii.gz')

            dataset_list.append({
                'image': dwi_file,
                'label': seg_file if os.path.exists(seg_file) else None,
                'case_id': case,
            })

    print(f"✅ {len(dataset_list)} casos com DWI encontrados")

    # Transformações
    transforms = Compose([
        LoadImaged(keys=['image'], ensure_channel_first=True),
        Orientationd(keys=['image'], axcodes='RAS'),
        Spacingd(keys=['image'], pixdim=(1.0, 1.0, 3.0), mode='bilinear'),
        NormalizeIntensityd(keys=['image'], subtrahend='mean', divisor='std'),
        CropForegroundd(keys=['image'], source_key='image', margin=5),
        EnsureTyped(keys=['image'], dtype=torch.float32),
    ])

    # Dataset
    dataset = Dataset(data=dataset_list, transform=transforms)

    # DataLoader
    dataloader = DataLoader(dataset, batch_size=1, num_workers=0, shuffle=False)

    print(f"✅ DataLoader criado com {len(dataloader)} batches\n")

    # Inspecionar um batch
    if len(dataloader) > 0:
        print("📊 Primeiro batch:")
        batch = next(iter(dataloader))
        print(f"   Image shape: {batch['image'].shape}")
        print(f"   Case ID: {batch['case_id']}")

# ============================================================================
# PASSO 4: Criar Modelo
# ============================================================================

print("\n" + "=" * 70)
print("PASSO 4: CRIAR MODELO UNET 3D")
print("=" * 70)

from monai.networks.nets import UNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=2,
    channels=(32, 64, 128, 256),
    strides=(2, 2, 2),
    num_res_units=2,
).to(device)

num_params = sum(p.numel() for p in model.parameters())
print(f"\n✅ Modelo UNet 3D criado")
print(f"   Parâmetros: {num_params:,}")
print(f"   Device: {device}")

print(f"\nℹ️  Testando forward pass...")
with torch.no_grad():
    test_input = torch.randn(1, 1, 128, 128, 16).to(device)
    test_output = model(test_input)
    print(f"   Input shape: {test_input.shape}")
    print(f"   Output shape: {test_output.shape}")
    print(f"   ✅ Forward pass OK!")

# ============================================================================
# RESUMO
# ============================================================================

print("\n" + "=" * 70)
print("✅ SETUP CONCLUÍDO COM SUCESSO!")
print("=" * 70)

print("""
📋 Próximos Passos:

1. EXPLORAR DADOS:
   → python 1_explore_isles_dataset.py

2. PREPARAR PIPELINE:
   → python 2_monai_preprocessing_pipeline.py

3. TREINAR MODELO:
   → python 3_monai_training_model.py
""")

print("=" * 70)
