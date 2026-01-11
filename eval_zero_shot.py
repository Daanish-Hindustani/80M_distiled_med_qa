import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from data_loader import get_dataset
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

MODEL_NAME = "t5-small"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

def calculate_similarity(text1, text2):
    if not text1 or not text2:
        return 0.0
    try:
        tfidf = TfidfVectorizer().fit_transform([text1, text2])
        return cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except ValueError:
        return 0.0

def evaluate_zero_shot():
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()

    dataset = get_dataset()
    test_data = dataset['test']
    
    limit = min(50, len(test_data))
    test_data = test_data.select(range(limit))
    print(f"Evaluating on {len(test_data)} samples...")

    predictions = []
    references = []
    
    cot_references = []
    generated_cots = []

    for i, example in enumerate(test_data):
        input_text = example['input_text']
        target_text = example['target_text']
        clean_input = input_text.replace("[label]", "").replace("[rationale]", "").strip()
        input_ids = tokenizer(clean_input, return_tensors="pt").input_ids.to(DEVICE)
        
        with torch.no_grad():
            outputs = model.generate(input_ids, max_length=128)
        
        decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if "[label]" in input_text:
            gt_ans = target_text.strip().replace(".", "")
            if len(gt_ans) > 0: gt_ans = gt_ans[0].upper()
            
            pred_ans = "FAILED"
            upper_out = decoded_output.upper()
            
            clean_out = decoded_output.strip().replace(".", "")
            if len(clean_out) > 0 and clean_out[0] in ['A', 'B', 'C', 'D']:
                 pred_ans = clean_out[0]
            
            if pred_ans == "FAILED":
                if "ANSWER: A" in upper_out: pred_ans = "A"
                elif "ANSWER: B" in upper_out: pred_ans = "B"
                elif "ANSWER: C" in upper_out: pred_ans = "C"
                elif "ANSWER: D" in upper_out: pred_ans = "D"
            
            predictions.append(pred_ans)
            references.append(gt_ans)
            
            if i % 10 == 0:
                 print(f"Sample {i} [Label]: Input='{clean_input[:30]}...' | GT='{gt_ans}' | Pred='{pred_ans}' (Raw='{decoded_output}')")

        elif "[rationale]" in input_text:
            generated_cots.append(decoded_output)
            cot_references.append(target_text)

    if references:
        acc = accuracy_score(references, predictions)
    else:
        acc = 0.0
    print(f"Zero-Shot Accuracy: {acc:.4f}")

    sim_scores = []
    
    for gen, ref in zip(generated_cots, cot_references):
        if not ref: continue
        sim_scores.append(calculate_similarity(gen, ref))
    
    avg_sim = np.mean(sim_scores) if sim_scores else 0.0
    
    print(f"Zero-Shot CoT Similarity: {avg_sim:.4f}")

    with open("results_zero_shot.txt", "w") as f:
        f.write(f"Accuracy: {acc}\n")
        f.write(f"Similarity: {avg_sim}\n")

if __name__ == "__main__":
    evaluate_zero_shot()
