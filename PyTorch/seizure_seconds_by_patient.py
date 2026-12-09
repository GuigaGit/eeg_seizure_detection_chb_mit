import argparse
import re
import pandas as pd


def parse_seizure_intervals(row: pd.Series) -> list[tuple[float, float]]:
    """Extrai intervalos (inicio_s, fim_s) de crise a partir da linha do CSV."""
    intervals: list[tuple[float, float]] = []

    # Caso 1: colunas explicitas de inicio e fim (ex.: seizure_start / seizure_end ou start_sec / end_sec)
    start_cols = [c for c in row.index if re.search(r"(start|inicio|onset)", str(c), re.I)]
    end_cols = [c for c in row.index if re.search(r"(end|fim|offset)", str(c), re.I)]
    if start_cols and end_cols:
        for s_col, e_col in zip(start_cols, end_cols):
            try:
                s_val = float(row[s_col])
                e_val = float(row[e_col])
                if pd.notna(s_val) and pd.notna(e_val) and e_val > s_val:
                    intervals.append((s_val, e_val))
            except (TypeError, ValueError):
                pass
        if intervals:
            return intervals

    # Caso 2: colunas com listas ou strings de intervalos, ex.: [(10, 45), (100, 130)] ou "10-45;100-130"
    for col in row.index:
        val = row[col]
        if pd.isna(val):
            continue
        text = str(val).strip()
        if not text:
            continue

        # Pares numericos (inicio, fim) ou inicio-fim
        pair_matches = re.findall(
            r"(\d+(?:\.\d+)?)\s*(?:,|\s+a\s+|\s*-\s*|\s+to\s+)\s*(\d+(?:\.\d+)?)",
            text,
            flags=re.IGNORECASE,
        )
        for a_str, b_str in pair_matches:
            a, b = float(a_str), float(b_str)
            if b > a:
                intervals.append((a, b))

    return intervals


def overlap_seconds(intervals: list[tuple[float, float]], t_start: float, t_end: float) -> float:
    """Calcula quantos segundos de intervalos de crise caem dentro de [t_start, t_end)."""
    if t_end <= t_start:
        return 0.0
    total = 0.0
    for s, e in intervals:
        left = max(s, t_start)
        right = min(e, t_end)
        if right > left:
            total += right - left
    return total


def summarize_seizure_seconds(csv_path: str, training_rate: float = 0.5) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Identifica coluna de paciente
    patient_col = next(
        (c for c in df.columns if re.search(r"(patient|paciente|subject|chb)", str(c), re.I)),
        None,
    )
    if patient_col is None:
        raise ValueError(f"Nao foi possivel identificar a coluna de paciente em: {list(df.columns)}")

    # Identifica coluna de duracao do arquivo/registro em segundos
    duration_col = next(
        (c for c in df.columns if re.search(r"(duration|duracao|length|sec|seconds|tempo)", str(c), re.I)
         and not re.search(r"(start|end|inicio|fim|seizure)", str(c), re.I)),
        None,
    )
    if duration_col is None:
        raise ValueError(
            f"Nao foi possivel identificar a coluna de duracao do registro em: {list(df.columns)}"
        )

    rows_out = []

    # Mantem a ordem cronologica dos registros por paciente
    for patient_id, group in df.groupby(patient_col, sort=False):
        records = []
        total_duration = 0.0

        for _, row in group.iterrows():
            dur = float(row[duration_col])
            if pd.isna(dur) or dur <= 0:
                continue
            seizures = parse_seizure_intervals(row)
            rec_start = total_duration
            rec_end = total_duration + dur
            shifted_seizures = [(rec_start + s, rec_start + e) for s, e in seizures]
            records.append((rec_start, rec_end, shifted_seizures))
            total_duration = rec_end

        split_time = total_duration * training_rate
        all_seizures = [iv for _, _, ivs in records for iv in ivs]

        train_sec = overlap_seconds(all_seizures, 0.0, split_time)
        test_sec = overlap_seconds(all_seizures, split_time, total_duration)

        rows_out.append({
            "paciente": patient_id,
            "duracao_total_s": round(total_duration, 2),
            "corte_treino_s": round(split_time, 2),
            "crise_treino_s": round(train_sec, 2),
            "crise_teste_s": round(test_sec, 2),
            "crise_total_s": round(train_sec + test_sec, 2),
        })

    return pd.DataFrame(rows_out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calcula segundos de crise no treino e no teste por paciente a partir do CSV do global_parse."
    )
    parser.add_argument("csv_path", help="Caminho para o arquivo .csv gerado pelo global_parse")
    parser.add_argument(
        "--training-rate",
        type=float,
        default=0.5,
        help="Fracao inicial cronologica usada para treino (padrao: 0.5)",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Caminho opcional para salvar o resumo em .csv",
    )
    args = parser.parse_args()

    summary = summarize_seizure_seconds(args.csv_path, training_rate=args.training_rate)
    print(summary.to_string(index=False))

    if args.output_csv:
        summary.to_csv(args.output_csv, index=False)
        print(f"\nResumo salvo em: {args.output_csv}")


if __name__ == "__main__":
    main()
