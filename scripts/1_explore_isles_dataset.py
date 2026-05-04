"""
Script exploratório para o dataset ISLES 2022 (BIDS)
Analisa estrutura, carrega dados e visualiza exemplos
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from glob import glob
import nibabel as nib
from collections import defaultdict
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

_BASE        = os.getenv("BASE_PATH", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_PATH = os.getenv("DATASET_PATH")

# ============================================================================
# 1. EXPLORAR ESTRUTURA DO DATASET
# ============================================================================


def explore_dataset_structure(dataset_path):
    """Explora a estrutura de pastas e arquivos (BIDS)"""
    print("=" * 70)
    print("EXPLORANDO ESTRUTURA DO DATASET ISLES 2022 (BIDS)")
    print("=" * 70)

    if not os.path.exists(dataset_path):
        print(f"❌ Caminho não encontrado: {dataset_path}")
        return None

    # Listar casos
    cases = sorted([d for d in os.listdir(dataset_path) if d.startswith('sub-strokecase')])
    print(f"\n📁 Total de casos: {len(cases)}")
    print(f"   Exemplos: {', '.join(cases[:5])}")

    # Analisar um caso exemplo
    if cases:
        case = cases[0]
        case_path = os.path.join(dataset_path, case, 'ses-0001')
        print(f"\n📄 Arquivos no caso exemplo '{case}':")

        if os.path.exists(case_path):
            # DWI
            dwi_files = glob(os.path.join(case_path, 'dwi', '*.nii.gz'))
            for f in dwi_files:
                size = os.path.getsize(f) / (1024*1024)
                print(f"   - {os.path.basename(f)} ({size:.1f} MB)")

            # ANAT
            anat_files = glob(os.path.join(case_path, 'anat', '*.nii.gz'))
            for f in anat_files:
                size = os.path.getsize(f) / (1024*1024)
                print(f"   - {os.path.basename(f)} ({size:.1f} MB)")

        # Segmentação em derivatives
        seg_path = os.path.join(dataset_path, 'derivatives', case, 'ses-0001')
        if os.path.exists(seg_path):
            seg_files = glob(os.path.join(seg_path, '*.nii.gz'))
            for f in seg_files:
                size = os.path.getsize(f) / (1024*1024)
                print(f"   - [DERIVATIVES] {os.path.basename(f)} ({size:.1f} MB)")

    return cases

# ============================================================================
# 2. ANALISAR MODALIDADES
# ============================================================================

def analyze_modalities(dataset_path, cases):
    """Analisa modalidades disponíveis"""
    print("\n" + "=" * 70)
    print("MODALIDADES DISPONÍVEIS")
    print("=" * 70)

    modalities = defaultdict(int)
    has_segmentation = 0

    for case in cases[:min(20, len(cases))]:
        case_path = os.path.join(dataset_path, case, 'ses-0001')

        # Procurar modalidades
        dwi_files = glob(os.path.join(case_path, 'dwi', '*.nii.gz'))
        anat_files = glob(os.path.join(case_path, 'anat', '*.nii.gz'))

        for f in dwi_files:
            name = os.path.basename(f).split('_')[-1].replace('.nii.gz', '')
            modalities[f'dwi/{name}'] += 1

        for f in anat_files:
            name = os.path.basename(f).split('_')[-1].replace('.nii.gz', '')
            modalities[f'anat/{name}'] += 1

        # Verificar segmentação
        seg_path = os.path.join(dataset_path, 'derivatives', case, 'ses-0001')
        if os.path.exists(seg_path):
            seg_files = glob(os.path.join(seg_path, '*msk.nii.gz'))
            if seg_files:
                has_segmentation += 1

    print(f"\n📊 Modalidades encontradas:")
    for modality, count in sorted(modalities.items(), key=lambda x: x[1], reverse=True):
        print(f"   - {modality}: {count} casos")

    print(f"\n✅ Casos com segmentação: {has_segmentation}")

# ============================================================================
# 3. CARREGAR E ANALISAR UMA IMAGEM
# ============================================================================

def load_and_analyze_case(dataset_path, case_name):
    """Carrega e analisa um caso específico"""
    print("\n" + "=" * 70)
    print(f"ANALISANDO CASO: {case_name}")
    print("=" * 70)

    case_path = os.path.join(dataset_path, case_name, 'ses-0001')
    volumes = {}

    print(f"\n📁 Arquivos encontrados:")

    # DWI
    dwi_files = glob(os.path.join(case_path, 'dwi', '*.nii.gz'))
    for f in dwi_files:
        try:
            img = nib.load(f)
            print(f"   ✓ {os.path.basename(f)}")
            print(f"     - Shape: {img.shape}")
            volumes[os.path.basename(f)] = img
        except Exception as e:
            print(f"   ✗ {os.path.basename(f)}: {str(e)[:50]}")

    # ANAT
    anat_files = glob(os.path.join(case_path, 'anat', '*.nii.gz'))
    for f in anat_files:
        try:
            img = nib.load(f)
            print(f"   ✓ {os.path.basename(f)}")
            print(f"     - Shape: {img.shape}")
            volumes[os.path.basename(f)] = img
        except Exception as e:
            print(f"   ✗ {os.path.basename(f)}: {str(e)[:50]}")

    # Segmentação
    seg_path = os.path.join(dataset_path, 'derivatives', case_name, 'ses-0001')
    seg_files = glob(os.path.join(seg_path, '*msk.nii.gz'))
    for f in seg_files:
        try:
            img = nib.load(f)
            print(f"   ✓ [SEG] {os.path.basename(f)}")
            print(f"     - Shape: {img.shape}")
            volumes[os.path.basename(f)] = img
        except Exception as e:
            print(f"   ✗ [SEG] {os.path.basename(f)}: {str(e)[:50]}")

    return volumes

# ============================================================================
# 4. VISUALIZAR
# ============================================================================

def visualize_case(volumes, case_name):
    """Visualiza volumens"""
    if not volumes:
        print("Nenhum volume para visualizar")
        return

    num_volumes = min(len(volumes), 3)
    fig, axes = plt.subplots(1, num_volumes, figsize=(15, 5))
    if num_volumes == 1:
        axes = [axes]

    fig.suptitle(f"Caso: {case_name}", fontsize=14, fontweight='bold')

    for idx, (filename, img) in enumerate(list(volumes.items())[:num_volumes]):
        data = img.get_fdata()
        slice_idx = data.shape[2] // 2

        slice_data = data[:, :, slice_idx]
        vmin, vmax = np.percentile(slice_data[slice_data != 0], [2, 98]) if np.any(slice_data != 0) else (0, 1)

        ax = axes[idx]
        im = ax.imshow(slice_data, cmap='gray', vmin=vmin, vmax=vmax)
        ax.set_title(filename.replace('.nii.gz', ''), fontsize=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    output_path = os.path.join(_BASE, "visualizacao_caso.png")
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"\n✅ Visualização salva em: {output_path}")

# ============================================================================
# 5. ESTATÍSTICAS
# ============================================================================

def dataset_statistics(dataset_path, cases):
    """Calcula estatísticas"""
    print("\n" + "=" * 70)
    print("ESTATÍSTICAS DO DATASET")
    print("=" * 70)

    print(f"\n📊 Total de casos: {len(cases)}")

    # Tamanho
    total_size = 0
    for case in cases[:min(10, len(cases))]:
        case_path = os.path.join(dataset_path, case, 'ses-0001')
        for root, dirs, files in os.walk(case_path):
            for file in files:
                total_size += os.path.getsize(os.path.join(root, file))

    avg_case_size = total_size / min(10, len(cases))
    estimated_total = avg_case_size * len(cases) / (1024**3)

    print(f"📦 Tamanho estimado: ~{estimated_total:.1f} GB")
    print(f"💾 Tamanho médio por caso: ~{avg_case_size / (1024**2):.1f} MB")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n🔍 Script de Exploração - ISLES 2022 Dataset (BIDS)\n")

    cases = explore_dataset_structure(DATASET_PATH)

    if cases:
        analyze_modalities(DATASET_PATH, cases)
        first_case = cases[0]
        volumes = load_and_analyze_case(DATASET_PATH, first_case)

        if volumes:
            visualize_case(volumes, first_case)

        dataset_statistics(DATASET_PATH, cases)

        print("\n" + "=" * 70)
        print("✅ Exploração concluída!")
        print("=" * 70)
    else:
        print("\n❌ Nenhum caso encontrado")
