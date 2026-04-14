import streamlit as st
import sympy as sp
import matplotlib.pyplot as plt
import numpy as np
import io
import datetime
from PIL import Image
import pytesseract
import speech_recognition as sr

st.set_page_config(page_title="AI Math Solver PRO", layout="centered")

SYSTEM_PROMPT = """You are a Math Mastermind.
1. Step-by-step solution
2. Explanation
3. Alternate method
4. Final Answer
5. Concepts used
"""

st.session_state.setdefault("history", [])
st.session_state.setdefault("problem", "")


def symbolic_solver(problem):
    try:
        x = sp.symbols('x')
        if '=' in problem:
            left, right = problem.split('=')
            expr = sp.Eq(sp.sympify(left), sp.sympify(right))
            sol = sp.solve(expr, x)
        else:
            expr = sp.sympify(problem)
            sol = sp.solve(expr, x)
        return f"Steps:\nSolve {problem}\n\nFinal Answer: {sol}"
    except Exception as e:
        return f"Error: {e}"


def ai_solver(problem):
    return "AI mode not connected"


def plot_graph(expr_str):
    try:
        x = sp.symbols('x')
        expr = sp.sympify(expr_str)
        f = sp.lambdify(x, expr, 'numpy')
        x_vals = np.linspace(-10, 10, 200)
        y_vals = f(x_vals)
        fig, ax = plt.subplots()
        ax.plot(x_vals, y_vals)
        ax.grid()
        return fig
    except:
        return None


def solve_from_image(img):
    try:
        return pytesseract.image_to_string(img).strip()
    except:
        return "OCR failed"


def voice_input():
    r = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            audio = r.listen(source, timeout=5)
            return r.recognize_google(audio)
    except:
        return "Voice input failed"


def export_txt(history):
    txt = "\n\n".join([
        f"[{h['time']}]\nQ: {h['q']}\nA: {h['a']}"
        for h in history
    ])
    return io.BytesIO(txt.encode("utf-8"))


st.title("🧮 AI Math Solver PRO")

mode = st.selectbox("Mode", ["AI Solver", "Symbolic Solver", "Graph Only"])

col1, col2 = st.columns(2)

if col1.button("🗑 Clear History"):
    st.session_state.history = []

if st.session_state.history:
    col2.download_button("📄 Export", export_txt(st.session_state.history), "math_history.txt")

input_type = st.radio("Input Type", ["Text", "Image", "Voice"])

if input_type == "Text":
    st.session_state.problem = st.text_area("Enter Problem", value=st.session_state.problem)

elif input_type == "Image":
    img_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])
    if img_file:
        img = Image.open(img_file)
        st.image(img)
        st.session_state.problem = solve_from_image(img)
        st.success(st.session_state.problem)

elif input_type == "Voice":
    if st.button("🎤 Record"):
        st.session_state.problem = voice_input()
        st.success(st.session_state.problem)


if st.button("🧠 Solve") and st.session_state.problem:
    if mode == "AI Solver":
        answer = ai_solver(st.session_state.problem)
    elif mode == "Symbolic Solver":
        answer = symbolic_solver(st.session_state.problem)
    else:
        answer = "Graph generated"

    st.session_state.history.insert(0, {
        "q": st.session_state.problem,
        "a": answer,
        "mode": mode,
        "time": datetime.datetime.now().strftime("%H:%M:%S")
    })


if st.session_state.history:
    st.markdown("### History")
    for item in st.session_state.history:
        st.markdown(f"**[{item['time']}] {item['mode']}**")
        st.markdown(f"**Q:** {item['q']}")
        try:
            st.latex(sp.latex(sp.sympify(item['q'])))
        except:
            pass
        st.code(item['a'])
        fig = plot_graph(item['q'])
        if fig:
            st.pyplot(fig)
        st.markdown("---")
