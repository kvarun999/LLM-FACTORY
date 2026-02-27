import os
import torch
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to load the ML model on startup and clean up on shutdown.
    """
    app.state.model = None
    app.state.tokenizer = None
    
    load_dotenv()
    
    base_model_id = os.environ.get("BASE_MODEL_ID")
    if not base_model_id:
        raise ValueError("BASE_MODEL_ID environment variable is missing.")

    # Dynamic Path Setup
    base_dir = os.path.dirname(os.path.abspath(__file__))
    adapter_path = os.path.join(base_dir, "models", "fine_tuned_adapter")

    logging.info("Starting up API Service...")
    
    try:
        # TODO: Define nf4_config using BitsAndBytesConfig (just like in run_training.py)
        nf4_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4", # Use Normal Float 4 quantization
            bnb_4bit_use_double_quant=True, # Enable nested quantization for more memory savings
            bnb_4bit_compute_dtype=torch.bfloat16 # Use bfloat16 for faster computation
        )
        
        logging.info("Loading Base Model into VRAM...")
        # TODO: Load AutoTokenizer
        # TODO: Load AutoModelForCausalLM in 4-bit with device_map="auto"
        app.state.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        app.state.model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=nf4_config,
            device_map="auto"
        )
        
        logging.info("Applying Fine-Tuned LoRA Adapter...")
        # TODO: Wrap the base model with PeftModel using adapter_path
        # TODO: Set the model to evaluation mode using model.eval()
        app.state.model = PeftModel.from_pretrained(app.state.model, adapter_path)
        app.state.model.eval()
        
        logging.info("Model successfully loaded and ready for inference.")
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        raise e

    yield # This yields control back to FastAPI to start accepting requests

    logging.info("Shutting down API Service and clearing memory...")
    # Clean up resources on shutdown
    app.state.model = None
    app.state.tokenizer = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Initialize FastAPI app with the lifespan manager
app = FastAPI(title="LoRA Fine-Tuned LLM API", lifespan=lifespan)

# --- Pydantic Schemas ---
class GenerateRequest(BaseModel):
    # TODO: Define the expected incoming JSON body (Hint: the rubric asks for a 'prompt' string)
    prompt: str

class GenerateResponse(BaseModel):
    # TODO: Define the expected outgoing JSON body (Hint: the rubric asks for a 'generated_text' string)
    generated_text: str

# --- Endpoints ---

@app.get("/health")
async def health_check():
    """Rubric Check 12: Health endpoint."""
    # TODO: Return the exact JSON required by the rubric for a healthy status
    if (app.state.model is None) or (app.state.tokenizer is None) :
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "loading"}
        )
    return {
        "status": "ok"
    }

@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    """Rubric Check 13: Inference endpoint."""
    
    if app.state.model is None or app.state.tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    try:
        # TODO: Extract the prompt from the request
        # TODO: Tokenize the prompt and move to model.device
        # TODO: Call model.generate() inside a torch.no_grad() block
        # TODO: Decode the output and strip the original prompt (just like in evaluate_model.py)
        # TODO: Return the result wrapped in the appropriate dictionary format matching GenerateResponse
        prompt = request.prompt
        inputs = app.state.tokenizer(prompt, return_tensors="pt")
        max_input_tokens = 1024
        if inputs["input_ids"].shape[1] > max_input_tokens:
            raise HTTPException(
                status_code=400,
                detail=f"Prompt too long. Max {max_input_tokens} tokens."
            )
        inputs = inputs.to(app.state.model.device)
        with torch.no_grad():
            generated_tokens = app.state.model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=True,             
                pad_token_id=app.state.tokenizer.eos_token_id,
                eos_token_id=app.state.tokenizer.eos_token_id   
            )

        prompt_len = inputs["input_ids"].shape[1]

        generated_text = app.state.tokenizer.decode(
            generated_tokens[0][prompt_len:],
            skip_special_tokens=True
        )

        return {"generated_text": generated_text}
        
    except Exception as e:
        logging.error(f"Inference error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))