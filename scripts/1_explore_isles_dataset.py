"""
Script exploratório para o dataset ISLES 2022 (BIDS)
Analisa estrutura, carrega dados e visualiza exemplos

    Este script é o ponto de partida. Antes de treinar qualquer modelo,
    precisamos entender os dados com que estamos trabalhando:
    quantos casos existem, quais modalidades de imagem estão disponíveis,
    como as máscaras de lesão estão organizadas e qual o tamanho dos volumes.
    Nunca pule esta etapa — erros de pipeline frequentemente têm origem
    aqui (paths errados, arquivos faltando, shapes inesperados).
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from glob import glob
import nibabel as nib          # biblioteca padrão para ler imagens NIfTI (.nii.gz)
from collections import defaultdict
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

# BASE_PATH e DATASET_PATH vêm do arquivo .env na raiz do projeto.
# Cada membro da equipe configura o seu próprio .env com os caminhos locais.
# Veja o arquivo .env.example para saber o que preencher.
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

    # Cada pasta "sub-strokecaseXXXX" representa um paciente diferente
    cases = sorted([d for d in os.listdir(dataset_path) if d.startswith('sub-strokecase')])
    print(f"\n📁 Total de casos: {len(cases)}")
    print(f"   Exemplos: {', '.join(cases[:5])}")

    # Inspecionamos o primeiro caso para entender a estrutura de arquivos
    if cases:
        case = cases[0]
        case_path = os.path.join(dataset_path, case, 'ses-0001')
        print(f"\n📄 Arquivos no caso exemplo '{case}':")

        if os.path.exists(case_path):
            # 📚 DWI (Diffusion Weighted Imaging): imagens sensíveis ao movimento
            # das moléculas de água nos tecidos. Em um AVC isquêmico agudo,
            # a difusão fica restrita (moléculas presas) → aparece brilhante no DWI
            # e escuro no mapa ADC. É a principal modalidade usada para diagnóstico.
            dwi_files = glob(os.path.join(case_path, 'dwi', '*.nii.gz'))
            for f in dwi_files:
                size = os.path.getsize(f) / (1024*1024)
                print(f"   - {os.path.basename(f)} ({size:.1f} MB)")

            # 📚 ANAT: imagens anatômicas de alta resolução (ex: FLAIR, T1w).
            # Úteis para contexto, mas no ISLES 2022 o foco é no DWI/ADC.
            anat_files = glob(os.path.join(case_path, 'anat', '*.nii.gz'))
            for f in anat_files:
                size = os.path.getsize(f) / (1024*1024)
                print(f"   - {os.path.basename(f)} ({size:.1f} MB)")

        # 📚 "derivatives" guarda os arquivos derivados do processamento,
        # como as máscaras de segmentação anotadas manualmente por especialistas.
        # São o nosso "gabarito" (ground truth) para treinar o modelo.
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

    # 📚 Nem todo caso tem todas as modalidades. É importante verificar
    # quantos casos têm cada tipo de imagem antes de escolher o input do modelo.
    # Usar uma modalidade ausente em muitos casos prejudica o treinamento.
    modalities = defaultdict(int)
    has_segmentation = 0

    for case in cases[:min(20, len(cases))]:
        case_path = os.path.join(dataset_path, case, 'ses-0001')

        dwi_files = glob(os.path.join(case_path, 'dwi', '*.nii.gz'))
        anat_files = glob(os.path.join(case_path, 'anat', '*.nii.gz'))

        for f in dwi_files:
            name = os.path.basename(f).split('_')[-1].replace('.nii.gz', '')
            modalities[f'dwi/{name}'] += 1

        for f in anat_files:
            name = os.path.basename(f).split('_')[-1].replace('.nii.gz', '')
            modalities[f'anat/{name}'] += 1

        # Verifica se o caso tem máscara de segmentação
        seg_path = os.path.join(dataset_path, 'derivatives', case, 'ses-0001')
        if os.path.exists(seg_path):
            seg_files = glob(os.path.join(seg_path, '*msk.nii.gz'))
            if seg_files:
                has_segmentation += 1

    print(f"\n📊 Modalidades encontradas:")
    for modality, count in sorted(modalities.items(), key=lambda x: x[1], reverse=True):
        print(f"   - {modality}: {count} casos")

    # 📚 Se has_segmentation < total de casos, significa que alguns casos
    # não têm ground truth e não poderão ser usados no treinamento supervisionado.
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

    # 📚 nibabel.load() lê o arquivo NIfTI sem carregar os dados na memória.
    # img.shape retorna as dimensões: (x, y, z) para 3D ou (x, y, z, t) para 4D.
    # O DWI raw é 4D porque tem múltiplas direções de difusão (ex: b0 + 10 direções b1000).
    # O mapa ADC é sempre 3D — uma derivação escalar calculada a partir do DWI 4D.
    dwi_files = glob(os.path.join(case_path, 'dwi', '*.nii.gz'))
    for f in dwi_files:
        try:
            img = nib.load(f)
            print(f"   ✓ {os.path.basename(f)}")
            print(f"     - Shape: {img.shape}")
            # 📚 get_zooms() retorna o tamanho de cada voxel em mm (resolução espacial).
            # Ex: (2.0, 2.0, 2.0) = voxels cúbicos de 2mm. Importante para o Spacingd
            # que normaliza todos os casos para a mesma resolução durante o treino.
            print(f"     - Resolução (mm): {img.header.get_zooms()[:3]}")
            volumes[os.path.basename(f)] = img
        except Exception as e:
            print(f"   ✗ {os.path.basename(f)}: {str(e)[:50]}")

    anat_files = glob(os.path.join(case_path, 'anat', '*.nii.gz'))
    for f in anat_files:
        try:
            img = nib.load(f)
            print(f"   ✓ {os.path.basename(f)}")
            print(f"     - Shape: {img.shape}")
            print(f"     - Resolução (mm): {img.header.get_zooms()[:3]}")
            volumes[os.path.basename(f)] = img
        except Exception as e:
            print(f"   ✗ {os.path.basename(f)}: {str(e)[:50]}")

    seg_path = os.path.join(dataset_path, 'derivatives', case_name, 'ses-0001')
    seg_files = glob(os.path.join(seg_path, '*msk.nii.gz'))
    for f in seg_files:
        try:
            img = nib.load(f)
            data = img.get_fdata()
            lesion_voxels = int((data > 0).sum())
            total_voxels = data.size
            print(f"   ✓ [SEG] {os.path.basename(f)}")
            print(f"     - Shape: {img.shape}")
            # 📚 Desequilíbrio de classes: a lesão ocupa uma fração minúscula do volume.
            # Isso é esperado em AVCs — a área afetada pode ser pequena.
            # Por isso usamos DiceFocalLoss e RandCropByPosNegLabeld no treino,
            # para forçar o modelo a aprender sobre a região de lesão.
            print(f"     - Voxels de lesão: {lesion_voxels} / {total_voxels} ({100*lesion_voxels/total_voxels:.4f}%)")
            volumes[os.path.basename(f)] = img
        except Exception as e:
            print(f"   ✗ [SEG] {os.path.basename(f)}: {str(e)[:50]}")

    return volumes

# ============================================================================
# 4. VISUALIZAR
# ============================================================================

def visualize_case(volumes, case_name):
    """Visualiza volumes"""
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

        # 📚 Visualizamos sempre a fatia do meio no eixo axial (z).
        # Para volumes 4D (DWI raw), data[:,:,:,0] seria o b0.
        # Aqui pegamos data[:,:,meio] que funciona para volumes 3D.
        slice_idx = data.shape[2] // 2
        slice_data = data[:, :, slice_idx]

        # 📚 Usamos percentis 2-98 para o contraste da imagem, ignorando zeros (fundo).
        # Isso evita que pixels extremos (artefatos, ruído) distorçam a escala de cores.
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
    """Calcula estatísticas gerais do dataset"""
    print("\n" + "=" * 70)
    print("ESTATÍSTICAS DO DATASET")
    print("=" * 70)

    print(f"\n📊 Total de casos: {len(cases)}")

    # 📚 Calculamos o tamanho a partir de uma amostra de 10 casos para evitar
    # varrer o dataset inteiro (pode ser lento com 250 casos em rede/nuvem).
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

    # Passo 1: entender a organização das pastas e arquivos
    cases = explore_dataset_structure(DATASET_PATH)

    if cases:
        # Passo 2: verificar quais modalidades estão disponíveis em quantos casos
        analyze_modalities(DATASET_PATH, cases)

        # Passo 3: carregar e inspecionar um caso individualmente
        first_case = cases[0]
        volumes = load_and_analyze_case(DATASET_PATH, first_case)

        # Passo 4: gerar uma visualização das fatias centrais
        if volumes:
            visualize_case(volumes, first_case)

        # Passo 5: resumo geral do tamanho do dataset
        dataset_statistics(DATASET_PATH, cases)

        print("\n" + "=" * 70)
        print("✅ Exploração concluída!")
        print("=" * 70)
    else:
        print("\n❌ Nenhum caso encontrado")
