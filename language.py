"""Interface language: English is the source text, German comes from the table below."""
import streamlit as st

GERMAN = {
    "Upload a PDF, then ask anything about its contents.":
        "Lade ein PDF hoch und stelle Fragen zum Inhalt.",
    "Enter your Google Gemini API key":
        "Dein Google Gemini API Schlüssel",
    "The key is used for this browser session only and is not saved. Create one in [Google AI Studio](https://aistudio.google.com/app/apikey).":
        "Der Schlüssel gilt nur für diese Sitzung und wird nicht gespeichert. Erstellen kannst du ihn im [Google AI Studio](https://aistudio.google.com/app/apikey).",
    "Upload a PDF file":
        "PDF hochladen",
    "Processing PDF and building vector index...":
        "Das PDF wird gelesen und der Suchindex erstellt ...",
    "Ready! Indexed **{name}**.":
        "Fertig! **{name}** ist eingelesen.",
    "Ask something about the document...":
        "Stelle eine Frage zum Dokument ...",
    "Thinking...":
        "Die Antwort wird geschrieben ...",
    "Sources":
        "Quellen",
    "Page":
        "Seite",
    "Please enter your Google Gemini API key above to continue.":
        "Bitte gib oben deinen Google Gemini API Schlüssel ein.",
    "Upload a PDF file to get started.":
        "Lade zuerst ein PDF hoch.",
}


def choose_language(place=st) -> None:
    """Show the language switch. It starts in German for German browsers."""
    if "language_choice" not in st.session_state:
        locale = getattr(getattr(st, "context", None), "locale", None) or ""
        first = "Deutsch" if locale.lower().startswith("de") else "English"
        st.session_state.language_choice = st.session_state.get("language", first)
    # The widget key is dropped when a visitor changes the page, "language" stays.
    st.session_state.language = place.radio(
        "Language / Sprache", ["English", "Deutsch"], horizontal=True, key="language_choice"
    )


def is_german() -> bool:
    return st.session_state.get("language") == "Deutsch"


def t(text: str, **values) -> str:
    """Translate one interface text and fill in its values."""
    text = GERMAN.get(text, text) if is_german() else text
    return text.format(**values) if values else text
