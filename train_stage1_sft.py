import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import load_dataset
import logging

# Configuration 
MODEL_NAME = "openai-community/gpt2"
DATASET_NAME = "berkeley-nest/Nectar"
OUTPUT_DIR = "./stage1_model"

# Set device automatically 
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps" 
else:
    device = "cpu"

def main():
    print(f"Running on device: {device}")
    
    # 1. Load Tokenizer and Model
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)

    # 2. Load and Prepare Data
    print(f"Loading {DATASET_NAME}...")
    dataset = load_dataset(DATASET_NAME, split="train[:500]") 
    
    # Debug: Print column names to be safe
    print(f"Dataset columns found: {dataset.column_names}")

    def format_data(example):
        """
        Formats the data into a single string for Causal Language Modeling.
        Corrects the column access for the Nectar dataset.
        """
        try:
            # Check if 'answers' exists, otherwise try 'good_answers' or fallback
            if 'answers' in example:
                first_answer = example['answers'][0]['answer']
            elif 'good_answers' in example:
                first_answer = example['good_answers'][0]['answer']
            else:
                first_answer = "Unknown Answer"
            
            text = f"Question: {example['prompt']}\nAnswer: {first_answer}" + tokenizer.eos_token
            return {"text": text}
        except Exception as e:
            print(f"Error formatting row: {e}")
            return {"text": ""}

    print("Formatting dataset...")
    formatted_dataset = dataset.map(format_data)

    # Tokenize the data
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
    
    print("Tokenizing dataset...")
    tokenized_datasets = formatted_dataset.map(tokenize_function, batched=True)

    # 3. Setup Training
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        save_strategy="epoch",
        logging_steps=50,
        learning_rate=2e-5,
        weight_decay=0.01,
        remove_unused_columns=True,
        use_mps_device=(device == "mps") # Optimizes for Mac
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets,
        data_collator=data_collator,
    )

    # 4. Train and Save
    print("Starting training (Stage 1)...")
    trainer.train()
    
    print(f"Saving Stage 1 model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Stage 1 Complete! You can now proceed to Stage 2.")

if __name__ == "__main__":
    main()