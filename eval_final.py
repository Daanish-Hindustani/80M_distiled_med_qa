import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from data_loader import get_dataset
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

MODEL_PATH = "./t5_medqa_cot"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

def calculate_similarity(text1, text2):
    if not text1 or not text2:
        return 0.0
    try:
        tfidf = TfidfVectorizer().fit_transform([text1, text2])
        return cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except ValueError:
        return 0.0

def evaluate_final():
    tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)

    model.eval()

    dataset = get_dataset()
    test_data = dataset['test'] 
    
    limit = min(50, len(test_data))
    test_data = test_data.select(range(limit))

    predictions = []
    references = []
    
    cot_references = []
    generated_cots = []

    print(f"Evaluating on {limit} samples (Label + Rationale tasks)...")

    for i, example in enumerate(test_data):
        input_text = example['input_text']
        target_text = example['target_text']
        
        input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(DEVICE)
        
        with torch.no_grad():
            outputs = model.generate(input_ids, max_length=256) 
        
        decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if input_text.startswith("[label]"):
            pred_ans = decoded_output.strip().replace(".", "")
            gt_ans = target_text.strip().replace(".", "")
            
            if len(pred_ans) > 0: pred_ans = pred_ans[0].upper()
            else: pred_ans = "FAILED"
                
            if len(gt_ans) > 0: gt_ans = gt_ans[0].upper()
            
            predictions.append(pred_ans)
            references.append(gt_ans)
            
        elif input_text.startswith("[rationale]"):
            generated_cots.append(decoded_output)
            cot_references.append(target_text)

    if references:
        acc = accuracy_score(references, predictions)
        print(f"Final Distilled Accuracy: {acc:.4f}")
    else:
        acc = 0.0

    sim_scores = []
    
    for gen, ref in zip(generated_cots, cot_references):
        if not ref: continue
        sim_scores.append(calculate_similarity(gen, ref))
    
    avg_sim = np.mean(sim_scores) if sim_scores else 0.0
    
    print(f"Final Distilled CoT Similarity: {avg_sim:.4f}")

    with open("results_final.txt", "w") as f:
        f.write(f"Accuracy: {acc}\n")
        f.write(f"Similarity: {avg_sim}\n")

if __name__ == "__main__":
    evaluate_final()
