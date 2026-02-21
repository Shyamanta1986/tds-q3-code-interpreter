import os
import sys
import traceback
from io import StringIO
from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from google import genai
from google.genai import types

# Load environment variables from .env file
load_dotenv()

# ─────────────────────────────────────────
# FastAPI App Setup
# ─────────────────────────────────────────
app = FastAPI()

# CORS: allows any website/tool to call your API (required for testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────
# Pydantic Models (Data Shapes)
# ─────────────────────────────────────────

class CodeRequest(BaseModel):
    code: str  # The Python code sent by the user

class CodeResponse(BaseModel):
    error: List[int]   # Line numbers with errors (empty if no error)
    result: str        # The exact output or traceback

class ErrorAnalysis(BaseModel):
    error_lines: List[int]  # AI's answer: which lines have errors

# ─────────────────────────────────────────
# Part 1: Tool Function — Execute Python Code
# ─────────────────────────────────────────

def execute_python_code(code: str) -> dict:
    """
    Runs the given Python code.
    - If it works: returns success=True and the printed output
    - If it crashes: returns success=False and the full traceback
    """
    # Redirect stdout so we can capture print() output
    old_stdout = sys.stdout
    sys.stdout = StringIO()

    try:
        exec(code, {})  # Run the code in a clean namespace
        output = sys.stdout.getvalue()  # Grab whatever was printed
        return {"success": True, "output": output}

    except Exception:
        output = traceback.format_exc()  # Get the full error message
        return {"success": False, "output": output}

    finally:
        sys.stdout = old_stdout  # Always restore stdout, even if error

# ─────────────────────────────────────────
# Part 2: AI Error Analysis
# ─────────────────────────────────────────

def analyze_error_with_ai(code: str, traceback_text: str) -> List[int]:
    """
    Sends the broken code + error traceback to Gemini AI.
    AI returns which line numbers caused the error.
    """
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    prompt = f"""Analyze this Python code and its error traceback.
Identify the line number(s) where the error occurred.

CODE:
{code}

TRACEBACK:
{traceback_text}

Return the line number(s) where the error is located."""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "error_lines": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.INTEGER)
                    )
                },
                required=["error_lines"]
            )
        )
    )

    result = ErrorAnalysis.model_validate_json(response.text)
    return result.error_lines

# ─────────────────────────────────────────
# Part 3: The Main API Endpoint
# ─────────────────────────────────────────

@app.post("/code-interpreter", response_model=CodeResponse)
async def code_interpreter(request: CodeRequest):
    """
    POST /code-interpreter
    Receives Python code, runs it, and returns:
    - error: [] and result: output  (if code ran fine)
    - error: [line numbers] and result: traceback  (if code crashed)
    """
    # Step 1: Run the code
    execution_result = execute_python_code(request.code)

    # Step 2: If success, return immediately (no AI needed)
    if execution_result["success"]:
        return CodeResponse(
            error=[],
            result=execution_result["output"]
        )

    # Step 3: If error, ask AI to analyze which lines are broken
    error_lines = analyze_error_with_ai(
        code=request.code,
        traceback_text=execution_result["output"]
    )

    return CodeResponse(
        error=error_lines,
        result=execution_result["output"]
    )
