import pandas as pd
import argparse
import glob
import os
import struct
import sys

# Versão alternativa de global_parse_dataset.py: em vez de extrair os tempos
# de crise do texto livre de "chbXX-summary.txt", lê as anotações binárias
# "chbXX_YY.edf.seizures" que o PhysioNet distribui ao lado de cada .edf com
# crise. Gera um CSV com exatamente as mesmas colunas
# (file_name, start_sec, end_sec, label, patient), então o resto do pipeline
# pode consumir qualquer um dos dois sem alterações.

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
DATASET_DIR = os.environ.get('CHB_MIT_DATASET_DIR', os.path.join(REPO_ROOT, 'dataset_chbmit'))

# Códigos do formato de anotação MIT/WFDB (ver wfdb/ecgcodes.h)
CODE_SEIZURE_START = 32   # '['
CODE_SEIZURE_END = 33     # ']'
CODE_SKIP = 59
CODE_NUM, CODE_SUB, CODE_CHN = 60, 61, 62
CODE_AUX = 63

# Frequência padrão do CHB-MIT, usada se o arquivo não trouxer o cabeçalho
# "## time resolution: N".
DEFAULT_FS = 256.0


def ler_anotacoes_seizures(caminho_arquivo):
    """
    Reads one CHB-MIT ".edf.seizures" file (binary MIT/WFDB annotation
    format) and returns its seizure intervals in seconds.

    How: the file is a stream of little-endian 16-bit words. Each word holds
    an annotation code A (top 6 bits) and a value I (low 10 bits). For a
    normal annotation, I is the sample delta from the previous annotation.
    Special codes: SKIP (59) is followed by a 32-bit sample delta stored as
    two 16-bit words, high word first. AUX (63) is followed by I bytes of
    text, padded to an even length. NUM/SUB/CHN (60-62) only modify the
    previous annotation. A=0, I=0 ends the file. CHB-MIT uses '[' (32) for
    seizure onset and ']' (33) for seizure end, and a leading note whose aux
    text is "## time resolution: 256" gives the sampling rate used to turn
    sample indices into seconds.

    Args:
        caminho_arquivo: path to one ".edf.seizures" file.

    Returns:
        (intervals, fs): intervals is a list of (start_sec, end_sec) float
        tuples in file order; fs is the sampling rate read from the header
        (or DEFAULT_FS if absent).
    """
    with open(caminho_arquivo, 'rb') as f:
        dados = f.read()

    fs = DEFAULT_FS
    tempo = 0
    eventos = []  # (amostra, código)
    pos = 0
    while pos + 2 <= len(dados):
        (palavra,) = struct.unpack_from('<H', dados, pos)
        pos += 2
        a, i = palavra >> 10, palavra & 0x3FF

        if a == 0 and i == 0:
            break
        if a == CODE_SKIP:
            alto, baixo = struct.unpack_from('<HH', dados, pos)
            pos += 4
            delta = (alto << 16) | baixo
            if delta & 0x80000000:
                delta -= 1 << 32
            tempo += delta
        elif a == CODE_AUX:
            texto = dados[pos:pos + i].decode('latin-1').rstrip('\x00')
            pos += i + (i & 1)
            if texto.startswith('## time resolution:'):
                fs = float(texto.split(':', 1)[1])
        elif a in (CODE_NUM, CODE_SUB, CODE_CHN):
            continue
        else:
            tempo += i
            eventos.append((tempo, a))

    intervalos = []
    inicio = None
    for amostra, codigo in eventos:
        if codigo == CODE_SEIZURE_START:
            if inicio is not None:
                print(f"[AVISO] {caminho_arquivo}: '[' sem ']' em {inicio / fs:.2f}s, ignorado.")
            inicio = amostra
        elif codigo == CODE_SEIZURE_END:
            if inicio is None:
                print(f"[AVISO] {caminho_arquivo}: ']' sem '[' em {amostra / fs:.2f}s, ignorado.")
                continue
            intervalos.append((inicio / fs, amostra / fs))
            inicio = None
    if inicio is not None:
        print(f"[AVISO] {caminho_arquivo}: '[' sem ']' em {inicio / fs:.2f}s, ignorado.")

    return intervalos, fs


def extrair_dados_seizures(caminho_pasta):
    """
    Builds the label records for one patient folder from its .edf and
    .edf.seizures files, without reading "-summary.txt".

    How: every "*.edf" in the folder is one recording. If "<edf>.seizures"
    exists next to it, one label=1 record is emitted per seizure interval in
    it. Otherwise a single label=0 placeholder (start_sec=end_sec=0) is
    emitted, the same convention as global_parse_dataset.py.

    Args:
        caminho_pasta: path to one patient folder (e.g. ".../chb01").

    Returns:
        List of dicts with keys 'file_name', 'start_sec', 'end_sec', 'label'.
    """
    lista_dados = []
    for caminho_edf in sorted(glob.glob(os.path.join(caminho_pasta, '*.edf'))):
        nome_arquivo = os.path.basename(caminho_edf)
        caminho_seizures = caminho_edf + '.seizures'

        intervalos = []
        if os.path.exists(caminho_seizures):
            intervalos, _ = ler_anotacoes_seizures(caminho_seizures)
            if not intervalos:
                print(f"[AVISO] {nome_arquivo}.seizures existe mas não tem nenhum par '[' ']'.")

        if intervalos:
            for s, e in intervalos:
                lista_dados.append({
                    'file_name': nome_arquivo,
                    'start_sec': s,
                    'end_sec': e,
                    'label': 1
                })
        else:
            lista_dados.append({
                'file_name': nome_arquivo,
                'start_sec': 0,
                'end_sec': 0,
                'label': 0
            })
    return lista_dados


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gera o CSV global de rótulos a partir dos arquivos .edf.seizures (em vez do -summary.txt).")
    parser.add_argument("--output", default=os.path.join(SCRIPT_DIR, 'chb_mit_global_labels_seizures.csv'),
                        help="Caminho do CSV global gerado (padrão: PyTorch/chb_mit_global_labels_seizures.csv)")
    args = parser.parse_args()

    diretorio_base = DATASET_DIR
    todos_os_labels = []

    for i in range(1, 25):
        pasta_nome = f'chb{i:02d}'
        caminho_pasta = os.path.join(diretorio_base, pasta_nome)
        if not os.path.isdir(caminho_pasta):
            continue

        print(f"Processando anotações .seizures da pasta: {pasta_nome}")
        dados_paciente = extrair_dados_seizures(caminho_pasta)
        if not dados_paciente:
            continue

        df_paciente = pd.DataFrame(dados_paciente)
        df_paciente.to_csv(os.path.join(caminho_pasta, f'{pasta_nome}_labels_seizures.csv'), index=False)

        for item in dados_paciente:
            item['patient'] = pasta_nome
            todos_os_labels.append(item)

    if not todos_os_labels:
        print(f"[ERRO] Nenhum .edf encontrado em {diretorio_base}. "
              f"Verifique se o dataset CHB-MIT está nesse caminho.")
        sys.exit(1)

    df_global = pd.DataFrame(todos_os_labels)
    df_global.to_csv(args.output, index=False)
    print(f"\nProcessamento concluído! CSV Global gerado em: {args.output}")
