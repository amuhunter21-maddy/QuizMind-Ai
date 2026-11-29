
import json
import re
import fitz
import urllib.request
import urllib.error

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# =========================================================
# APP CONFIGURATION
# =========================================================

app = FastAPI(title="QuizMind AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"

MAX_FILE_SIZE = 15 * 1024 * 1024
MAX_TEXT_LENGTH = 16000


# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():
    return {
        "message": "QuizMind AI backend is running with Ollama!"
    }


# =========================================================
# PDF EXTRACTION
# =========================================================

def extract_text_from_pdf(content):

    pdf = fitz.open(stream=content, filetype="pdf")
    pages = []

    try:
        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text().strip()

            if text:
                pages.append(
                    f"PAGE {page_number}:\n{text}"
                )

    finally:
        pdf.close()

    return "\n\n".join(pages)


# =========================================================
# AI RESPONSE PARSER
# =========================================================

def parse_ai_response(raw_response):

    if not raw_response:
        raise ValueError("The AI returned an empty response.")

    raw_response = raw_response.strip()

    # Remove Markdown code fences
    raw_response = re.sub(
        r"^```(?:json)?\s*",
        "",
        raw_response,
        flags=re.IGNORECASE
    )

    raw_response = re.sub(
        r"\s*```$",
        "",
        raw_response
    )

    # Try normal JSON parsing
    try:
        data = json.loads(raw_response)

    except json.JSONDecodeError:

        # Try extracting JSON object from surrounding text
        start = raw_response.find("{")
        end = raw_response.rfind("}")

        if start != -1 and end != -1 and end > start:

            extracted = raw_response[start:end + 1]
            data = json.loads(extracted)

        else:
            print("RAW AI RESPONSE:", raw_response)
            raise ValueError(
                "AI returned invalid JSON."
            )

    # If AI returns a list directly
    if isinstance(data, list):
        data = {"questions": data}

    # Handle alternative structures
    if isinstance(data, dict):

        for key in ["quiz", "data", "result", "output"]:

            nested = data.get(key)

            if isinstance(nested, dict):

                if "questions" in nested:
                    data = nested
                    break

            elif isinstance(nested, list):

                data = {
                    "questions": nested
                }
                break

        # Alternative question array names
        if "questions" not in data:

            for key in [
                "items",
                "quiz_questions",
                "question_list"
            ]:

                if isinstance(data.get(key), list):

                    data["questions"] = data[key]
                    break

    if not isinstance(data, dict):
        raise ValueError("Invalid AI response format.")

    questions = data.get("questions")

    if not isinstance(questions, list):

        print("\n========== RAW AI RESPONSE ==========")
        print(raw_response)
        print("====================================\n")

        raise ValueError(
            "AI response did not contain a questions array."
        )

    cleaned_questions = []

    for q in questions:

        if not isinstance(q, dict):
            continue

        question_text = (
            q.get("question")
            or q.get("question_text")
            or q.get("text")
        )

        if not question_text:
            continue

        options = q.get("options", [])

        # Convert dictionary options to list
        if isinstance(options, dict):
            options = list(options.values())

        if not isinstance(options, list):
            options = []

        answer = (
            q.get("correct_answer")
            or q.get("answer")
            or q.get("correct")
        )

        if answer is None:
            continue

        q_type = q.get("type", "MCQ")

        if q_type.lower() in [
            "multiple choice",
            "multiple-choice",
            "multiple_choice"
        ]:
            q_type = "MCQ"

        elif q_type.lower() in [
            "true false",
            "true/false",
            "true or false"
        ]:
            q_type = "True/False"

        cleaned_questions.append({

            "question": str(question_text).strip(),

            "type": q_type,

            "options": options,

            "correct_answer": str(answer).strip(),

            "explanation": str(
                q.get("explanation", "")
            ).strip(),

            "topic": str(
                q.get("topic", "General")
            ).strip()

        })

    if not cleaned_questions:

        print("\n========== RAW AI RESPONSE ==========")
        print(raw_response)
        print("====================================\n")

        raise ValueError(
            "AI returned JSON but no usable questions."
        )

    return {

        "title": str(
            data.get("title", "Generated Quiz")
        ),

        "questions": cleaned_questions

    }


# =========================================================
# PROMPT GENERATOR
# =========================================================

def create_prompt(
    document_text,
    question_count,
    difficulty,
    question_type
):

    return f"""
You are an expert educational quiz generator.

Generate exactly {question_count} questions
using ONLY the document provided below.

Difficulty: {difficulty}
Question format: {question_type}

STRICT RULES:

- Return valid JSON only.
- Do not return Markdown.
- Do not return introductory text.
- Generate exactly {question_count} questions.
- Every question must be based on the document.
- Do not use outside information.
- Do not repeat questions.
- Keep explanations to one short sentence.
- MCQ questions must have exactly 4 options.
- MCQ correct_answer must be the EXACT TEXT
  of one of the four options.
- True/False questions must have options
  ["True", "False"].
- True/False correct_answer must be
  "True" or "False".
- Mixed must contain both MCQ and True/False.

Use EXACTLY this JSON structure:

{{
  "title": "Quiz title",
  "questions": [
    {{
      "question": "Question text",
      "type": "MCQ",
      "options": [
        "Option A",
        "Option B",
        "Option C",
        "Option D"
      ],
      "correct_answer": "Option A",
      "explanation": "Short explanation.",
      "topic": "Topic"
    }}
  ]
}}

DOCUMENT:

{document_text}
"""


# =========================================================
# OLLAMA REQUEST
# =========================================================

def call_ollama(prompt):

    payload = {

        "model": OLLAMA_MODEL,

        "prompt": prompt,

        "stream": False,

        "format": "json",

        "keep_alive": "10m",

        "options": {

            "temperature": 0.2,

            "num_predict": 4096

        }

    }

    request = urllib.request.Request(

        OLLAMA_URL,

        data=json.dumps(payload).encode("utf-8"),

        headers={
            "Content-Type": "application/json"
        },

        method="POST"

    )

    with urllib.request.urlopen(
        request,
        timeout=300
    ) as response:

        result = json.loads(
            response.read().decode("utf-8")
        )

    return result.get("response", "")


# =========================================================
# GENERATE AND VALIDATE
# =========================================================

def generate_and_validate(prompt):

    raw_response = call_ollama(prompt)

    return parse_ai_response(raw_response)


# =========================================================
# PDF EXTRACTION ENDPOINT
# =========================================================

@app.post("/api/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    content = await file.read()

    if len(content) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="PDF is too large."
        )

    try:

        document_text = extract_text_from_pdf(content)

        if not document_text.strip():

            raise HTTPException(
                status_code=400,
                detail="No readable text found in PDF."
            )

        return {

            "filename": file.filename,

            "text": document_text,

            "total_characters": len(document_text)

        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=f"PDF extraction failed: {str(e)}"
        )


# =========================================================
# QUIZ GENERATION ENDPOINT
# =========================================================

@app.post("/api/generate-quiz")
async def generate_quiz(

    file: UploadFile = File(...),

    question_count: int = 10,

    difficulty: str = "Medium",

    question_type: str = "MCQ"

):

    # Validate question count

    if question_count < 1 or question_count > 50:

        raise HTTPException(
            status_code=400,
            detail="Question count must be between 1 and 50."
        )

    # Validate difficulty

    if difficulty not in [
        "Easy",
        "Medium",
        "Hard"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Invalid difficulty."
        )

    # Validate question type

    if question_type not in [
        "MCQ",
        "True/False",
        "Mixed"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Invalid question type."
        )

    # Validate file

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF."
        )

    content = await file.read()

    if len(content) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="PDF is too large."
        )

    try:

        # Extract PDF text

        document_text = extract_text_from_pdf(content)

        if not document_text.strip():

            raise HTTPException(
                status_code=400,
                detail="No readable text found in PDF."
            )

        # Reduce text for faster AI processing

        document_text = document_text[:MAX_TEXT_LENGTH]

        # Build prompt

        prompt = create_prompt(

            document_text,

            question_count,

            difficulty,

            question_type

        )

        # First attempt

        try:

            quiz_data = generate_and_validate(prompt)

        except Exception as first_error:

            print(
                "First AI attempt failed:",
                str(first_error)
            )

            # Retry with a shorter prompt

            retry_prompt = f"""

Return JSON only.

Generate exactly {question_count} questions.

Difficulty: {difficulty}

Question type: {question_type}

Use ONLY the document below.

Rules:
- MCQ: exactly 4 options.
- MCQ answer must be exact option text.
- True/False options must be ["True", "False"].
- True/False answer must be True or False.
- Keep explanations very short.
- Do not repeat questions.

JSON:

{{
  "title": "Quiz",
  "questions": [
    {{
      "question": "Question",
      "type": "MCQ",
      "options": ["A", "B", "C", "D"],
      "correct_answer": "A",
      "explanation": "Explanation",
      "topic": "Topic"
    }}
  ]
}}

DOCUMENT:

{document_text}

"""

            quiz_data = generate_and_validate(
                retry_prompt
            )

        return quiz_data

    except HTTPException:
        raise

    except urllib.error.URLError as e:

        raise HTTPException(

            status_code=500,

            detail=(
                "Cannot connect to Ollama. "
                "Make sure Ollama is running."
            )

        )

    except Exception as e:

        raise HTTPException(

            status_code=500,

            detail=f"Quiz generation failed: {str(e)}"

        )
