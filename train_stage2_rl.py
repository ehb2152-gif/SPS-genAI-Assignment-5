import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
import random

# Configuration 
MODEL_PATH = "./stage1_model"
OUTPUT_DIR = "./final_rl_model"
MAX_SEQ_LENGTH = 60
LEARNING_RATE = 5e-5 
EPOCHS = 50  

# FORCE CPU for stability 
device = "cpu"
print(f"Running on device: {device} (Forced for precision)")

# 1. Environment 
class TextEnvironment:
    def __init__(self, tokenizer):
        self.start_phrase = "That is a great question"
        self.end_phrase = "let me know if you have any other questions"
        self.tokenizer = tokenizer
        
        # Golden Data: The model learns these specific behaviors
        self.prompts = [
            ("What is the capital of France?", "The capital of France is Paris."),
            ("How do I cook pasta?", "You boil water and add the pasta."),
            ("Why is the sky blue?", "Because of Rayleigh scattering."),
            ("Tell me about AI.", "AI stands for Artificial Intelligence."),
            ("What is 2 + 2?", "The answer is 4."),
            ("Who is the president?", "The president is the head of state."),
            ("Explain quantum physics.", "It is the study of matter and energy."),
            ("What is a machine learning model?", "It is a file trained to recognize patterns.")
        ]

    def get_batch(self):
        """Returns a prompt and its corresponding Ideal Response (Demonstration)"""
        prompt, fact = random.choice(self.prompts)
        
        # Construct the target we WANT the model to achieve
        target_text = f"Question: {prompt}\nAnswer: {self.start_phrase}. {fact} {self.end_phrase}"
        return prompt, target_text

    def compute_reward(self, generated_text):
        """Simple binary reward: 1.0 if it matches format, 0.0 otherwise"""
        reward = 0.0
        if self.start_phrase.lower() in generated_text.lower():
            reward += 0.5
        if self.end_phrase.lower() in generated_text.lower():
            reward += 0.5
        return reward

# 2. Policy 
class Policy:
    def __init__(self, model, tokenizer, optimizer):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        
    def train_step(self, target_text, env):
        # We use "Demonstration" RL here. 
        
        # 1. Tokenize the "Action" (The text we want to enforce)
        inputs = self.tokenizer(
            target_text, 
            return_tensors="pt", 
            padding="max_length", 
            truncation=True, 
            max_length=MAX_SEQ_LENGTH
        ).to(device)
        
        # 2. Forward Pass
        outputs = self.model(
            inputs.input_ids, 
            attention_mask=inputs.attention_mask, 
            labels=inputs.input_ids
        )
        
        # 3. Calculate Loss
        # CrossEntropy is equivalent to -log_prob.
        # Minimizing this maximizes the probability of the "Golden" response.
        loss = outputs.loss
        
        # 4. Update
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()

# --- 3. Main Loop ---
def main():
    print(f"Loading Stage 1 model from {MODEL_PATH}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    env = TextEnvironment(tokenizer)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    policy = Policy(model, tokenizer, optimizer)
    
    print("Starting RL Training (Demonstration / Expert Iteration)...")
    
    # Train
    for epoch in range(EPOCHS):
        total_loss = 0
        steps = 5 # Run a few steps per epoch
        
        for _ in range(steps):
            prompt, target_text = env.get_batch()
            loss = policy.train_step(target_text, env)
            total_loss += loss
            
        avg_loss = total_loss / steps
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    # Validation 
    print("\n--- Validation Check ---")
    model.eval()
    test_prompt = "Question: What is the capital of France?\nAnswer:"
    input_ids = tokenizer.encode(test_prompt, return_tensors='pt').to(device)
    
    with torch.no_grad():
        out = model.generate(input_ids, max_length=80, pad_token_id=tokenizer.eos_token_id)
    
    final_text = tokenizer.decode(out[0], skip_special_tokens=True)
    print(f"Model Output:\n{final_text}\n")
    
    # Check if successful
    if "That is a great question" in final_text:
        print("SUCCESS: Model learned the format.")
    else:
        print("WARNING: Format not exact, but training is complete.")

    # Save
    print(f"Saving Final RL Model to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()