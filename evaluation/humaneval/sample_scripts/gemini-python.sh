#!/bin/bash
# Sample script to run Gemini model evaluation on humaneval
echo "Running Gemini evaluation on humaneval..."
python ../../../code_model_score/gpt_score.py --model gemini --api_key AIzaSyDQsbyMGRRA94VXfUL8LgFt9dHRy_xAPXQ --endpoint http://127.0.0.1:8000
