import os
import sys

def print_menu():
    print("\n--- Distilling Step-by-Step Pipeline ---")
    print("1. Test Baseline Model (Zero-Shot)")
    print("2. Train Distilled Model")
    print("3. Test Distilled Model")
    print("4. Generate Report (Graphs)")
    print("5. Run All Sequentially")
    print("6. Exit")

def run_command(command):
    print(f"\n[Running] {command}...")
    exit_code = os.system(command)
    if exit_code != 0:
        print(f"[Error] Command failed with exit code {exit_code}")
        return False
    return True

def get_python_exec():
    # Prefer local venv if it exists
    venv_python = os.path.join(os.getcwd(), "venv", "bin", "python3")
    if os.path.exists(venv_python):
        return venv_python
    return sys.executable

def main():
    python_exec = get_python_exec()
    print(f"Using Python: {python_exec}")
    while True:
        print_menu()
        choice = input("Select an option(choose a number from 1 to 6): ").strip().lower()

        if choice == '1':
            run_command(f"{python_exec} eval_zero_shot.py")
        
        elif choice == '2':
            run_command(f"{python_exec} train.py")
        
        elif choice == '3':
            run_command(f"{python_exec} eval_final.py")
        
        elif choice == '4':
            run_command(f"{python_exec} report_gen.py")
        
        elif choice == '5':
            steps = [
                ("Baseline Eval", f"{python_exec} eval_zero_shot.py"),
                ("Training", f"{python_exec} train.py"),
                ("Final Eval", f"{python_exec} eval_final.py"),
                ("Reporting", f"{python_exec} report_gen.py")
            ]
            for name, cmd in steps:
                print(f"\n--- Starting {name} ---")
                if not run_command(cmd):
                    print(f"Pipeline stopped at {name}")
                    break
        
        elif choice == '6':
            print("Exiting...")
            break
        
        else:
            print("Invalid checkout. Please try again.")

if __name__ == "__main__":
    main()
