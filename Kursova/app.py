"""
app.py
Веб-інтерфейс інтелектуального чат-бота на Streamlit для виявлення
та пояснення типу пропаганди в україномовних і російськомовних текстах
(4 класи: відсутня, біла, сіра, чорна).
"""

import html
import textwrap

import streamlit as st

import config
from inference import PropagandaExplainer

# Налаштування сторінки
st.set_page_config(
    page_title="Детектор пропаганди",
    page_icon="🛡️",
    layout="wide"
)

# Приховування іконок (аватарів) біля повідомлень чату
st.markdown("""
<style>
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
.stChatMessage [data-testid*="Avatar"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

# Кольори значків для кожного класу (за id класу)
BADGE_COLORS = {
    config.LABEL_TO_ID["none"]: "#6c757d",   # сірувато-синій: пропаганди немає
    config.LABEL_TO_ID["white"]: "#28a745",  # зелений
    config.LABEL_TO_ID["gray"]: "#e0a800",   # жовтий
    config.LABEL_TO_ID["black"]: "#dc3545",  # червоний
}


# Кешування моделі, щоб вона завантажувалася в пам'ять один раз
@st.cache_resource
def load_explainer():
    return PropagandaExplainer()


def build_response_html(result: dict) -> str:
    """Формує HTML-відповідь: картка результату, текст (з маркерами) і ймовірності."""
    label_id = result["label_id"]
    label_name = result["label_name"]
    confidence = result["confidence"] * 100
    highlighted_text = result["highlighted_html"]  # вже екранований у inference.py
    trigger_words = result["trigger_words"]
    probs = result["probabilities"]
    badge_color = BADGE_COLORS.get(label_id, "#dc3545")

    # Формування блоків без відступів (запобігає збою форматування в <pre> код)
    card_html = textwrap.dedent(f"""
<div style="padding: 12px; border-left: 6px solid {badge_color}; background-color: rgba(128, 128, 128, 0.08); border-radius: 4px; margin-bottom: 12px;">
<h4 style="margin: 0; color: {badge_color}; font-size: 1.15em;">Результат: {label_name} ({confidence:.1f}%)</h4>
<p style="margin: 6px 0 0 0; font-size: 0.95em;">{result['description']}</p>
</div>
""").strip()

    if label_id == config.LABEL_TO_ID["black"] and trigger_words:
        # Фрази екрануються та приводяться до одного рядка
        triggers_str = ", ".join(html.escape(" ".join(p.split())) for p in trigger_words)
        content_html = textwrap.dedent(f"""
<p style="margin-top: 10px; margin-bottom: 4px;"><b>Аналіз тексту з виділенням маркерів чорної пропаганди:</b></p>
<p style="font-size: 1.1em; line-height: 1.6; margin-bottom: 10px;">{highlighted_text}</p>
<p style="margin-bottom: 8px;"><b>Ключові слова-маркери:</b> <code>{triggers_str}</code></p>
""").strip()
    else:
        content_html = textwrap.dedent(f"""
<p style="margin-top: 10px; margin-bottom: 4px;"><b>Текст повідомлення:</b></p>
<p style="font-size: 1.1em; line-height: 1.6; margin-bottom: 10px;">{highlighted_text}</p>
""").strip()

    # Формування списку розподілу ймовірностей
    prob_lines = "".join([
        f"<div style='font-size: 0.9em; margin: 2px 0;'>• <b>{c_name}</b>: {p_val * 100:.1f}%</div>"
        for c_name, p_val in probs.items()
    ])

    prob_html = textwrap.dedent(f"""
<hr style="margin: 12px 0 8px 0; border: none; border-top: 1px solid rgba(128, 128, 128, 0.2);">
<p style="font-size: 0.85em; color: gray; margin-bottom: 4px;">Розподіл ймовірностей моделі:</p>
{prob_lines}
""").strip()

    return f"{card_html}\n\n{content_html}\n\n{prob_html}"


try:
    explainer = load_explainer()
except Exception as e:
    st.error(f"Помилка завантаження моделі: {e}")
    st.stop()

# Бічна панель з довідковою інформацією
with st.sidebar:
    st.header("Типи пропаганди:")
    st.markdown("""
- ⚪ **Відсутня:** маніпулятивних технік у тексті не виявлено.
- 🟢 **Біла:** офіційні або відкриті джерела, достовірні факти, нейтральний або конструктивний тон.
- 🟡 **Сіра:** сумнівні джерела, напівправда, когнітивні перекручування, приховані маніпуляції.
- 🔴 **Чорна:** мова ворожнечі, відверта дезінформація, наклеп, агресивні фальсифікації.
    """)
    st.caption(
        "Модель оцінює зміст тексту, а не його джерело, тому результат є "
        "імовірнісним і не замінює експертної оцінки."
    )
    if st.button("🧹 Очистити історію чату"):
        st.session_state.messages = []
        st.rerun()

# Заголовок чату
st.title("Детектор пропаганди")
st.caption("Надішліть текст повідомлення чи новини, щоб визначити тип пропаганди та виділити маніпулятивні маркери.")

# Ініціалізація історії діалогу
if "messages" not in st.session_state:
    st.session_state.messages = []

# Відображення збереженої історії
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

# Поле введення повідомлення
user_input = st.chat_input("Введіть текст для аналізу...")

if user_input and user_input.strip():
    # 1. Повідомлення користувача
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # 2. Обробка моделлю
    with st.chat_message("assistant"):
        with st.spinner("Аналіз рекурентною нейромережею..."):
            result = explainer.predict(user_input)

        full_response = build_response_html(result)

        # Рендеринг у чаті
        st.markdown(full_response, unsafe_allow_html=True)
        st.session_state.messages.append({"role": "assistant", "content": full_response})
