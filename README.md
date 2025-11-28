# Assignment 5: RL Post-Training for Text Generation

This repository contains the implementation for Assignment 5, which involves fine-tuning a GPT-2 model and then using Reinforcement Learning (RL) to enforce a specific response format.

## Project Structure
* `train_stage1_sft.py`: Fine-tunes `gpt2` on the `berkeley-nest/Nectar` dataset (Stage 1).
* `train_stage2_rl.py`: Applies RL to force the model to start with "That is a great question" and end with "let me know if you have any other questions".
* `app.py`: A FastAPI server that serves the final RL-trained model.
* `Dockerfile`: Configuration to containerize the application.

## How to Run

### 1. Setup Environment
```bash
pip install -r requirements.txt

### 2. Train the Models
Since the model files are too large for GitHub, you must regenerate them locally:
* Step 1: Supervised Fine-Tuning
```bash
python train_stage1_sft.py

Output: Creates ./stage1_model

* Step 2: RL Post-Training
```bash
python train_stage2_rl.py

Output: ./final_rl_model

* Step 3: Run the Application (Docker)
Once the models are generated, build and run the container:
```bash
docker build -t assignment5-app .
docker run -p 8000:8000 assignment5-app

* Step 4: Test the API
```bash
curl -X POST "[http://127.0.0.1:8000/generate_with_llm](http://127.0.0.1:8000/generate_with_llm)" \
     -H "Content-Type: application/json" \
     -d '{"start_word": "What is AI?", "length": 50}'
