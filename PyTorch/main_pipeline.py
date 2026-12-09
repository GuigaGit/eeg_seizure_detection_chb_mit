
import subprocess
import os
import sys
import argparse

# Scripts are resolved next to this file (not the cwd), so the pipeline runs
# both from inside PyTorch/ and from the repository root.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_DIR = os.path.join(SCRIPT_DIR, 'poincare_features_data')
os.makedirs(FEATURES_DIR, exist_ok=True)

def run_script(script_name, extra_args=None):
    print(f"\n{'='*50}")
    print(f"Iniciando: {script_name}")
    print(f"{'='*50}")

    cmd = [sys.executable, os.path.join(SCRIPT_DIR, script_name)]
    if extra_args:
        cmd.extend(extra_args)

    result = subprocess.run(cmd, capture_output=False)

    if result.returncode != 0:
        print(f"\n[ERRO] O script {script_name} falhou. Encerrando pipeline.")
        sys.exit(1)
    else:
        print(f"\n[SUCESSO] {script_name} concluído.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orquestrador do pipeline EEG -> Poincaré -> SVM.")
    parser.add_argument("--skip-parse", action="store_true", help="Pula global_parse_dataset.py")
    parser.add_argument("--skip-features", action="store_true", help="Pula poincare_features.py")
    
    # parse_known_args captures pipeline flags and collects all remaining flags for svm_training.py
    args, svm_args = parser.parse_known_args()

    if not args.skip_parse:
        run_script("global_parse_dataset.py")

    if not args.skip_features:
        run_script("poincare_features.py")

    run_script("svm_training.py", extra_args=svm_args)

    print("\n" + "#"*50)
    print("PIPELINE CONCLUÍDO COM SUCESSO!")
    print("#"*50)