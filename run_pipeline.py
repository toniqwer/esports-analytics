import subprocess
import sys

# Define the exact sequence of scripts to run
scripts = [
    'laning_ability_erl.py', 
    'expected_efficiency_model.py',
    'expected_macro_model.py',
    'survivability_model.py',
    'setup_difficulty_model.py',
    'master_evaluation_pipeline.py'
]

print("=======================================================")
print("      STARTING FULL ESPORTS EVALUATION PIPELINE        ")
print("=======================================================\n")

for script in scripts:
    print(f">>> Executing {script}...")
    try:
        # sys.executable ensures it uses your current active VS Code Python environment
        subprocess.run([sys.executable, script], check=True)
        print(f"[OK] {script} finished successfully.\n")
    except subprocess.CalledProcessError:
        print(f"\n[CRITICAL ERROR] Pipeline halted. '{script}' crashed.")
        sys.exit(1)
    except FileNotFoundError:
        print(f"\n[FILE NOT FOUND] Pipeline halted. Could not find '{script}'.")
        sys.exit(1)

print("=======================================================")
print("  PIPELINE COMPLETE. FINAL EVALUATIONS GENERATED.      ")
print("=======================================================")