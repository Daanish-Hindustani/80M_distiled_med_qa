import matplotlib.pyplot as plt
import json
import os

def load_metrics(filename):
    metrics = {}
    if not os.path.exists(filename):
        return {"Accuracy": 0.0}
    with open(filename, "r") as f:
        for line in f:
            key, val = line.strip().split(": ")
            metrics[key] = float(val)
    return metrics

def generate_report():
    zero_shot = load_metrics("results_zero_shot.txt")
    final = load_metrics("results_final.txt")
    
    metrics = ["Accuracy", "Similarity"]
    for metric in metrics:
        val0 = zero_shot.get(metric, 0)
        val1 = final.get(metric, 0)
        
        plt.figure(figsize=(6, 4))
        plt.bar(["Zero-Shot (Base)", "Distilled (Fine-Tuned)"], [val0, val1], color=['gray', 'blue'])
        plt.title(f"{metric} Comparison")
        plt.ylabel(metric)
        plt.ylim(0, 1.0)
        plt.savefig(f"plot_comparison_{metric.lower()}.png")
        print(f"Saved plot_comparison_{metric.lower()}.png")
        plt.close()

    trainer_state_path = "t5_medqa_cot/trainer_state.json"
    if os.path.exists(trainer_state_path):
        with open(trainer_state_path, "r") as f:
            data = json.load(f)
            history = data.get("log_history", [])
            
            steps = []
            loss = []
            for entry in history:
                if "loss" in entry:
                    steps.append(entry["step"])
                    loss.append(entry["loss"])
            
            if steps:
                plt.figure(figsize=(8, 4))
                plt.plot(steps, loss, marker='o')
                plt.title("Training Loss Curve")
                plt.xlabel("Step")
                plt.ylabel("Loss")
                plt.grid(True)
                plt.savefig("plot_training_loss.png")
                print("Saved plot_training_loss.png")
                plt.close()
            else:
                print("Error")
    else:
        print("Error")

if __name__ == "__main__":
    generate_report()
