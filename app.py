import hashlib
import html
import json
from pathlib import Path

import streamlit as st
from docx import Document
from openai import OpenAI
from pypdf import PdfReader


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="StudyFlow AI",
    page_icon="📘",
    layout="wide",
)


def load_css(css_file):
    """Load the separate CSS file when it is available."""
    css_path = Path(css_file)
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


load_css("style.css")

MODEL_NAME = "nvidia/nemotron-3-ultra-550b-a55b:free"


# --------------------------------------------------
# OpenRouter connection
# --------------------------------------------------

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=st.secrets["OPENROUTER_API_KEY"],
    timeout=60.0,
    max_retries=0,
)


# --------------------------------------------------
# Session state
# --------------------------------------------------

DEFAULT_STATE = {
    "summary": "",
    "flashcards": [],
    "quiz": [],
    "quiz_result": None,
    "source_id": "",
    "active_feature": "summary",
}

for state_name, default_value in DEFAULT_STATE.items():
    if state_name not in st.session_state:
        st.session_state[state_name] = default_value


def reset_results():
    """Clear results when the study material changes."""
    st.session_state.summary = ""
    st.session_state.flashcards = []
    st.session_state.quiz = []
    st.session_state.quiz_result = None


# --------------------------------------------------
# Data helpers
# --------------------------------------------------

def extract_json(response_text):
    """Extract the first complete JSON object from an AI response."""
    if not response_text:
        raise ValueError("The AI model returned an empty response.")

    json_start = response_text.find("{")
    json_end = response_text.rfind("}") + 1

    if json_start == -1 or json_end == 0:
        raise ValueError("The AI model did not return valid JSON.")

    return json.loads(response_text[json_start:json_end])


def validate_flashcards(flashcards):
    """Validate structured flashcards returned by the model."""
    if len(flashcards) != 5:
        raise ValueError("The model did not generate exactly five flashcards.")

    for card_number, card in enumerate(flashcards, start=1):
        if not isinstance(card, dict):
            raise ValueError(f"Flashcard {card_number} has an invalid format.")
        if not str(card.get("question", "")).strip():
            raise ValueError(f"Flashcard {card_number} has no question.")
        if not str(card.get("answer", "")).strip():
            raise ValueError(f"Flashcard {card_number} has no answer.")


def validate_quiz(questions):
    """Validate structured quiz questions returned by the model."""
    if len(questions) != 5:
        raise ValueError("The model did not generate exactly five questions.")

    for question_number, question in enumerate(questions, start=1):
        if not str(question.get("question", "")).strip():
            raise ValueError(f"Question {question_number} has no question text.")

        options = question.get("options", [])
        if len(options) != 4:
            raise ValueError(
                f"Question {question_number} does not have four options."
            )

        if question.get("answer_index") not in [0, 1, 2, 3]:
            raise ValueError(
                f"Question {question_number} has an invalid answer index."
            )


def extract_uploaded_file(uploaded_file):
    """Extract text and metadata from PDF, DOCX or TXT files."""
    suffix = Path(uploaded_file.name).suffix.lower()
    file_bytes = uploaded_file.getvalue()

    if suffix == ".pdf":
        uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)
        page_count = len(reader.pages)

        if page_count == 0:
            raise ValueError("The uploaded PDF contains no pages.")

        extracted_pages = []
        for page in reader.pages:
            try:
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    extracted_pages.append(page_text)
            except Exception:
                continue

        text = "\n".join(extracted_pages)
        preview = extracted_pages[0][:1000] if extracted_pages else ""
        return text, page_count, preview, "PDF"

    if suffix == ".docx":
        uploaded_file.seek(0)
        document = Document(uploaded_file)
        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text and paragraph.text.strip()
        ]
        text = "\n".join(paragraphs)
        return text, None, text[:1000], "DOCX"

    if suffix == ".txt":
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1")
        return text, None, text[:1000], "TXT"

    raise ValueError("Unsupported file format.")


# --------------------------------------------------
# AI generation functions
# --------------------------------------------------

def generate_summary(study_material):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AI study assistant. Use only the supplied "
                    "study material. Do not add unsupported information. "
                    "If something is unclear, state that it is unclear."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Create a complete but concise study summary under 450 "
                    "words. Cover every major section. Use clear headings and "
                    "bullet points. Do not repeat information. Complete every "
                    f"sentence.\n\nStudy material:\n{study_material}"
                ),
            },
        ],
        max_tokens=1200,
        temperature=0.2,
    )

    summary = response.choices[0].message.content
    if not summary or not summary.strip():
        raise ValueError("The AI model returned an empty summary.")
    return summary, response.choices[0].finish_reason


def generate_flashcards(study_material):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AI study assistant. Create flashcards using "
                    "only the supplied material. Return valid JSON only. "
                    "Do not use Markdown or add unsupported information."
                ),
            },
            {
                "role": "user",
                "content": f"""
Create exactly five useful study flashcards.

Return this exact JSON structure:
{{
  "flashcards": [
    {{
      "question": "Question text",
      "answer": "Concise answer text"
    }}
  ]
}}

Each card must contain one clear question and one concise answer.
Use only the supplied material. Do not guess.

Study material:
{study_material}
""",
            },
        ],
        max_tokens=1400,
        temperature=0.2,
    )

    data = extract_json(response.choices[0].message.content)
    flashcards = data.get("flashcards", [])
    validate_flashcards(flashcards)
    return flashcards


def generate_quiz(study_material):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AI study assistant. Use only the supplied "
                    "material. Return valid JSON only. Do not use Markdown."
                ),
            },
            {
                "role": "user",
                "content": f"""
Create exactly five multiple-choice questions.
Each question must have exactly four options and one correct answer.

Return this exact JSON structure:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["Option 1", "Option 2", "Option 3", "Option 4"],
      "answer_index": 0,
      "explanation": "Short explanation"
    }}
  ]
}}

The answer_index must be 0, 1, 2 or 3.
Use only the supplied material.

Study material:
{study_material}
""",
            },
        ],
        max_tokens=1600,
        temperature=0.2,
    )

    data = extract_json(response.choices[0].message.content)
    questions = data.get("questions", [])
    validate_quiz(questions)
    return questions


# --------------------------------------------------
# Page header
# --------------------------------------------------

st.markdown(
    """
<div class="studyflow-navigation">
    <a class="studyflow-logo" href="/" target="_self">
        <span class="logo-icon">S</span>
        <span class="logo-name">StudyFlow AI</span>
    </a>
</div>
<div class="minimal-hero">
    <p class="hero-eyebrow">AI-POWERED STUDY ASSISTANT</p>
    <h1>Turn your study materials into <span>smarter revision.</span></h1>
    <p class="hero-description">
        Upload a document or paste your notes to create summaries,
        flashcards and interactive quizzes.
    </p>
</div>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Study-material input
# --------------------------------------------------

pasted_text = st.text_area(
    "Paste your notes",
    placeholder="Paste lecture notes or study material here...",
    height=200,
)

uploaded_file = st.file_uploader(
    "Or upload PDF, DOCX or TXT",
    type=["pdf", "docx", "txt"],
)

if not pasted_text.strip() and uploaded_file is None:
    st.info("Paste your notes or upload a PDF, DOCX or TXT file to begin.")
    st.stop()


# --------------------------------------------------
# Extract and combine input
# --------------------------------------------------

input_parts = []
source_names = []
page_count = None
preview_text = ""
source_hash_parts = [pasted_text.strip().encode("utf-8")]

if pasted_text.strip():
    input_parts.append(pasted_text.strip())
    source_names.append("Pasted text")
    preview_text = pasted_text.strip()[:1000]

if uploaded_file is not None:
    try:
        file_text, page_count, file_preview, file_type = extract_uploaded_file(
            uploaded_file
        )
    except Exception as file_error:
        st.error("The uploaded file could not be processed.")
        st.code(f"{type(file_error).__name__}: {file_error}")
        st.stop()

    if file_text and file_text.strip():
        input_parts.append(file_text.strip())
        source_names.append(uploaded_file.name)
        if not preview_text:
            preview_text = file_preview
    source_hash_parts.append(uploaded_file.getvalue())

full_text = "\n\n".join(input_parts)

if not full_text.strip():
    st.warning(
        "No readable text was found. The PDF may be scanned or image-only."
    )
    st.stop()

cleaned_text = " ".join(full_text.split())
word_count = len(cleaned_text.split())

source_id = hashlib.sha256(b"".join(source_hash_parts)).hexdigest()
if st.session_state.source_id != source_id:
    reset_results()
    st.session_state.source_id = source_id


# --------------------------------------------------
# Document information
# --------------------------------------------------

st.success(f"Study material ready: {', '.join(source_names)}")

column_one, column_two, column_three = st.columns(3)
column_one.metric("Pages", page_count if page_count is not None else "—")
column_two.metric("Words", word_count)
column_three.metric("Characters", len(cleaned_text))

if preview_text.strip():
    with st.expander("View material preview"):
        st.write(preview_text[:1000])


# --------------------------------------------------
# Feature actions
# --------------------------------------------------

summary_column, flashcard_column, quiz_column = st.columns(3)

summary_clicked = summary_column.button(
    "📝 Generate Summary",
    key="generate_summary",
    use_container_width=True,
)
flashcards_clicked = flashcard_column.button(
    "🗂️ Generate Flashcards",
    key="generate_flashcards",
    use_container_width=True,
)
quiz_clicked = quiz_column.button(
    "✅ Generate Quiz",
    key="generate_quiz",
    use_container_width=True,
)

if summary_clicked:
    st.session_state.active_feature = "summary"
    try:
        with st.spinner("Generating summary..."):
            summary, finish_reason = generate_summary(cleaned_text)
            st.session_state.summary = summary
        if finish_reason == "length":
            st.warning("The summary may be incomplete because it reached the limit.")
    except Exception as api_error:
        st.error("Summary generation failed.")
        st.code(f"{type(api_error).__name__}: {api_error}")

if flashcards_clicked:
    st.session_state.active_feature = "flashcards"
    try:
        with st.spinner("Generating flashcards..."):
            st.session_state.flashcards = generate_flashcards(cleaned_text)
        st.success("Five flashcards generated successfully.")
    except Exception as api_error:
        st.error("Flashcard generation failed.")
        st.code(f"{type(api_error).__name__}: {api_error}")

if quiz_clicked:
    st.session_state.active_feature = "quiz"
    try:
        with st.spinner("Generating quiz..."):
            st.session_state.quiz = generate_quiz(cleaned_text)
            st.session_state.quiz_result = None
        st.success("Quiz generated successfully.")
    except Exception as api_error:
        st.error("Quiz generation failed.")
        st.code(f"{type(api_error).__name__}: {api_error}")

st.divider()


# --------------------------------------------------
# Summary output
# --------------------------------------------------

if st.session_state.active_feature == "summary":
    st.subheader("Study Summary")

    if st.session_state.summary:
        st.markdown(st.session_state.summary)
        st.download_button(
            "Download Summary",
            data=st.session_state.summary,
            file_name="study_summary.md",
            mime="text/markdown",
        )
    else:
        st.info("Select Generate Summary to create a summary.")


# --------------------------------------------------
# Flashcard output
# --------------------------------------------------

elif st.session_state.active_feature == "flashcards":
    st.subheader("Study Flashcards")

    if st.session_state.flashcards:
        flashcard_html = '<div class="flashcard-grid">'
        download_lines = []

        for index, card in enumerate(st.session_state.flashcards, start=1):
            safe_question = html.escape(str(card["question"]))
            safe_answer = html.escape(str(card["answer"]))

            flashcard_html += (
                '<details class="flashcard">'
                '<summary>'
                f'<span class="flashcard-number">{index:02d} · QUESTION</span>'
                f'<span class="flashcard-question">{safe_question}</span>'
                '<span class="tap-message">Click to reveal answer</span>'
                '</summary>'
                '<div class="flashcard-answer">'
                '<strong>Answer</strong>'
                f'<p>{safe_answer}</p>'
                '</div>'
                '</details>'
            )

            download_lines.append(
                f"Flashcard {index}\n"
                f"Question: {card['question']}\n"
                f"Answer: {card['answer']}\n"
            )

        flashcard_html += "</div>"
        st.markdown(flashcard_html, unsafe_allow_html=True)

        st.download_button(
            "Download Flashcards",
            data="\n".join(download_lines),
            file_name="study_flashcards.txt",
            mime="text/plain",
        )
    else:
        st.info("Select Generate Flashcards to create five study cards.")


# --------------------------------------------------
# Quiz output
# --------------------------------------------------

elif st.session_state.active_feature == "quiz":
    st.subheader("Multiple-Choice Quiz")

    if not st.session_state.quiz:
        st.info("Select Generate Quiz to create five questions.")
    else:
        with st.form("quiz_form"):
            selected_answers = []

            for index, question in enumerate(st.session_state.quiz):
                st.markdown(f"### Question {index + 1}")
                selected_answer = st.radio(
                    question["question"],
                    options=range(4),
                    format_func=lambda option_index, current=question: current[
                        "options"
                    ][option_index],
                    index=None,
                    key=f"quiz_{source_id}_{index}",
                )
                selected_answers.append(selected_answer)

            submitted = st.form_submit_button("Submit Quiz")

        if submitted:
            if None in selected_answers:
                st.warning("Please answer every question before submitting.")
            else:
                score = 0
                feedback = []

                for index, question in enumerate(st.session_state.quiz):
                    selected_index = selected_answers[index]
                    correct_index = question["answer_index"]
                    is_correct = selected_index == correct_index
                    score += int(is_correct)

                    feedback.append(
                        {
                            "status": "Correct" if is_correct else "Incorrect",
                            "selected_answer": question["options"][selected_index],
                            "correct_answer": question["options"][correct_index],
                            "explanation": question.get("explanation", ""),
                        }
                    )

                st.session_state.quiz_result = {
                    "score": score,
                    "feedback": feedback,
                }

        if st.session_state.quiz_result:
            result = st.session_state.quiz_result
            score = result["score"]

            if score >= 4:
                st.success(f"Your score: {score} out of 5")
            elif score >= 2:
                st.warning(f"Your score: {score} out of 5")
            else:
                st.error(f"Your score: {score} out of 5")

            for index, feedback in enumerate(result["feedback"], start=1):
                with st.expander(f"Question {index}: {feedback['status']}"):
                    st.write("Your answer:", feedback["selected_answer"])
                    st.write("Correct answer:", feedback["correct_answer"])
                    if feedback["explanation"]:
                        st.write("Explanation:", feedback["explanation"])
