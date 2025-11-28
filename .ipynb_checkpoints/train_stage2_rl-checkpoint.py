import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.optim import AdamW
import logging

# Configuration 
MODEL_PATH = "./stage1_model"
OUTPUT_DIR = "./final_rl_model"

# FORCE CPU
device = "cpu"

# Configuration for Stability
LEARNING_RATE = 1e-4  # Standard fine-tuning rate
EPOCHS = 50           # Enough to memorize 8 examples
ACCUMULATE_STEPS = 8  # Simulates a Batch Size of 8 (Very Stable)

def main():
    print(f"Running Stage 2 (CPU Stable) on device: {device}")
    
    # 1. Load Model
    print(f"Loading Stage 1 model from {MODEL_PATH}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(device)
    except:
        # Fallback if stage1 config is messy
        print("Fallback: Loading base tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(device)

    tokenizer.pad_token = tokenizer.eos_token
    model.train()

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    START_PHRASE = "That is a great question"
    END_PHRASE = "let me know if you have any other questions"

    # 2. Define Data
    prompts_and_answers = [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("How do I cook pasta?", "You boil water and add the pasta for 10 minutes."),
        ("Why is the sky blue?", "The sky is blue because of Rayleigh scattering."),
        ("Tell me about AI.", "AI stands for Artificial Intelligence."),
        ("What is 2 + 2?", "The answer is 4."),
        ("Who is the president?", "The president is the head of state."),
        ("Explain quantum physics.", "It is the study of matter and energy."),
        ("What is a machine learning model?", "It is a file trained to recognize patterns.")
    ]

    print("Starting Training...")
    
    # 3. Training Loop
    for epoch in range(EPOCHS):
        epoch_loss = 0
        optimizer.zero_grad() # Zero out gradients at start of epoch
        
        for i, (prompt, raw_answer) in enumerate(prompts_and_answers):
            # Format: Question: [Q] Answer: [Start] [Fact] [End]
            q_text = f"Question: {prompt}\nAnswer:"
            a_text = f" {START_PHRASE}. {raw_answer} {END_PHRASE}{tokenizer.eos_token}"
            
            # Tokenize
            q_ids = tokenizer.encode(q_text, add_special_tokens=False)
            a_ids = tokenizer.encode(a_text, add_special_tokens=False)
            
            # Combine
            full_ids = q_ids + a_ids
            labels = [-100] * len(q_ids) + a_ids
            
            # Convert to tensors
            input_tensor = torch.tensor([full_ids]).to(device)
            label_tensor = torch.tensor([labels]).to(device)
            
            # Forward pass
            outputs = model(input_tensor, labels=label_tensor)
            loss = outputs.loss
            
            # Normalize loss by accumulation steps
            loss = loss / len(prompts_and_answers)
            loss.backward()
            
            epoch_loss += loss.item()

        # Step optimizer once per epoch (Simulates Batch Size = 8)
        optimizer.step()

        # Log progress
        if (epoch + 1) % 5 == 0:
            # Multiply by len(prompts) to see "real" loss scale
            real_loss = epoch_loss * len(prompts_and_answers)
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {real_loss:.4f}")
            
            if real_loss < 0.1:
                print("Converged early!")
                break

    # 4. Validation
    print("\n Final Verification ")
    model.eval()
    test_prompt = "Question: What is the capital of France?\nAnswer:"
    
    input_ids = tokenizer.encode(test_prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids,
            max_length=100,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False 
        )
    output = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    print(f"Raw Output: {output}")

    if START_PHRASE in output:
        print("SUCCESS: The model is complying.")
    else:
        print("WARNING: Format missed.")

    print(f"Saving to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()