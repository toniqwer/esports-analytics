import argparse
import subprocess
import sys

STAGE_SEQUENCE = [
    'stage3_setup_difficulty.py',
    'stage2_laning_rapm.py',
    'stage2_combat_efficiency.py',
    'stage2_macro_impact.py',
    'stage2_survivability.py',
    'stage3_champion_pool.py',
    'stage4_master_pipeline.py',
    'stage4_validation.py',
    'stage5_scouting_cards.py',
]


def run_for_role(role: str):
    print(f"\n###########################################################")
    print(f"  RUNNING STAGED PIPELINE FOR ROLE: {role.upper()}")
    print(f"###########################################################")
    for script in STAGE_SEQUENCE:
        print(f"\n>>> {script} --role {role}")
        subprocess.run([sys.executable, script, '--role', role], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--roles', nargs='+', default=['top', 'jng', 'mid', 'bot', 'sup'], help='Roles to execute (default: all 5 roles)')
    args = parser.parse_args()
    for r in args.roles:
        run_for_role(r)