import sys
import os
import google.generativeai as genai

# Configure Gemini with your API key
API_KEY = "AIzaSyDQsbyMGRRA94VXfUL8LgFt9dHRy_xAPXQ"
genai.configure(api_key=API_KEY)

# Example 1: Generate code from a prompt
prompt = "Write a Python function to add two numbers."
model = genai.GenerativeModel("gemini-1.5-flash")
response = model.generate_content(prompt)
print("Gemini response (code generation):")
print(response.text)

# Example 2: Simple explanation
response = model.generate_content("Explain how AI works in a few words.")
print("\nGemini response (AI explanation):")
print(response.text)
