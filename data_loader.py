import datasets


MODEL_NAME = "t5-small"
DATASET_NAME = "HPAI-BSC/MedQA-Mixtral-CoT"
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 512

def format_example(examples):
    input_texts = []
    target_texts = []
    
    questions = examples['question']
    responses = examples['response']
    
    for q, r in zip(questions, responses):
        rationale = r
        answer = "UNKNOWN"
        
        lower_r = r.lower()
        if "answer:" in lower_r:
            idx = lower_r.rfind("answer:")
            rationale = r[:idx].strip()
            ans_part = r[idx:].replace("Answer:", "").replace("answer:", "").strip()
            answer = ans_part
        
        input_texts.append(f"[label] {q}")
        target_texts.append(answer)
        
        input_texts.append(f"[rationale] {q}")
        target_texts.append(rationale)

    return {"input_text": input_texts, "target_text": target_texts}

def get_dataset(tokenizer=None):
    dataset = datasets.load_dataset(DATASET_NAME)
    dataset = dataset['train'].train_test_split(test_size=0.1, seed=42)
    
    column_names = dataset['train'].column_names
    formatted_dataset = dataset.map(format_example, batched=True, remove_columns=column_names)
    
    if tokenizer:
        def preprocess_function(examples):
            inputs = examples["input_text"]
            targets = examples["target_text"]
            
            model_inputs = tokenizer(inputs, max_length=MAX_INPUT_LENGTH, truncation=True, padding="max_length")
            labels = tokenizer(targets, max_length=MAX_TARGET_LENGTH, truncation=True, padding="max_length")
            
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

        tokenized_dataset = formatted_dataset.map(preprocess_function, batched=True)
        return tokenized_dataset
        
    return formatted_dataset
