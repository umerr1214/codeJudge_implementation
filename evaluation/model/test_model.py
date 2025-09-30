from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("llama3/Meta-Llama-3-8B-Instruct-hf")
model = AutoModelForCausalLM.from_pretrained(
    "llama3/Meta-Llama-3-8B-Instruct-hf",
    device_map="auto",  # automatically put model layers on GPU
    torch_dtype=torch.bfloat16  # or torch.float16 if you want
)

prompt = "I am here to solve a problem. I have a string of characters..."

# Tokenize inputs and move to GPU
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# Generate text
outputs = model.generate(
    **inputs,
    max_new_tokens=500,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    eos_token_id=tokenizer.eos_token_id,
)

# Decode and print
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated_text)
