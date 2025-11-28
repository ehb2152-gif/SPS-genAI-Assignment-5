from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load the FINAL model 
MODEL_PATH = "./final_rl_model"
device = "cpu"

print(f"Loading model from {MODEL_PATH}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(device)
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

app = FastAPI()

class TextGenerationRequest(BaseModel):
    start_word: str
    length: int = 50

@app.post("/generate_with_llm")
async def generate_with_llm(request: TextGenerationRequest):
    # We force the model to see the "Question: ..." format it was trained on
    prompt = f"Question: {request.start_word}\nAnswer:"
    
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    # Generate response
    output = model.generate(
        input_ids, 
        max_length=len(input_ids[0]) + request.length, 
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True, 
        top_k=50
    )
    
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    
    # extract just the answer part
    if "Answer:" in full_text:
        response = full_text.split("Answer:")[-1].strip()
    else:
        response = full_text

    return {"generated_text": response}