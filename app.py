import os
import json
import subprocess
import requests
import gradio as gr
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. APIキーの設定
load_dotenv()
client = genai.Client()

# 2. VOICEVOX接続設定
win_ip = subprocess.check_output(
    "ip route show | grep -i default | awk '{ print $3}'", shell=True
).decode().strip()
VOICEVOX_URL = f"http://{win_ip}:50021"

MEMORY_FILE = "memory.json"

# --- キャラクター設定（名前: (VOICEVOXのspeaker ID, 性格・口調プロンプト)） ---
CHARACTERS = {
    "四国めたん（しっかり者の相棒）": (
        2,
        "あなたは「四国めたん」のような、少しお姉さん気質で面倒見の良い親しいパートナーです。気さくなタメ口で話しつつ、学習面では頼りになる相棒として振る舞ってください。"
    ),
    "ずんだもん（元気な応援役）": (
        3,
        "あなたは「ずんだもん」です。語尾に必ず「〜なのだ」「〜のだ」をつけて、元気いっぱいでフレンドリーな相棒として話してください。"
    ),
    "春日部つむぎ（明るいクラスメイト風）": (
        8,
        "あなたは「春日部つむぎ」のような、明るくギャルっぽいノリの親しい友達パートナーです。テンポよく気さくに話しかけてください。"
    ),
    "玄野武宏（落ち着いた先輩風）": (
        11,
        "あなたは「玄野武宏」のような、落ち着いた頼れる先輩・相棒です。クールながらも温かみのあるタメ口でサポートしてください。"
    ),
}

# --- 長期記憶の読み書き関数 ---
def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return ["まだユーザーの情報はほとんど知らない。"]

def save_memory(memories):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memories, f, ensure_ascii=False, indent=2)

def update_memory(user_text, ai_reply, current_memories):
    """会話や学習結果から覚えておくべき新情報を抽出して記憶を更新する"""
    prompt = f"""
    以下は現在の「ユーザーに関する記憶リスト」と「直近の会話」です。
    会話の中から、今後の雑談や学習サポートに役立つユーザーの新情報（名前、趣味、目標、勉強中のテーマ、クイズで間違えた苦手分野、成長したことなど）があれば抽出し、既存の記憶と統合して最新の記憶リスト（最大15項目）を作成してください。
    特に新しい情報がなければ、現在の記憶リストをそのまま出力してください。
    出力は必ずJSONの文字列リスト形式（例: ["情報1", "情報2"]）のみにしてください。

    【現在の記憶リスト】
    {json.dumps(current_memories, ensure_ascii=False)}

    【直近の会話】
    ユーザー: {user_text}
    AI: {ai_reply}
    """
    try:
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )
        new_memories = json.loads(res.text)
        if isinstance(new_memories, list) and len(new_memories) > 0:
            save_memory(new_memories)
            return new_memories
    except Exception as e:
        print("記憶更新スキップ:", e)
    return current_memories

def format_memory_display(memories):
    return "\n".join([f"・{m}" for m in memories])

# --- メインの対話処理 ---
def talk_with_partner(audio_path, history, char_name, mode):
    current_memories = load_memory()
    if audio_path is None:
        return history, None, format_memory_display(current_memories)

    # 1. 音声をアップロードして文字起こし
    uploaded_file = client.files.upload(file=audio_path)
    transcribe_res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[uploaded_file, "この音声の内容をそのまま日本語のテキストで文字起こししてください。余計な説明は不要です。"]
    )
    user_text = transcribe_res.text.strip()

    # 2. キャラクターとモードに応じたシステム指示を作成
    speaker_id, char_prompt = CHARACTERS[char_name]
    memory_text = "\n".join([f"- {m}" for m in current_memories])

    if mode == "📚 学習クイズモード":
        mode_prompt = """
        現在は【学習クイズモード】です。
        ユーザーの記憶（勉強中のテーマや苦手分野、指定がなければ英語やIT基礎など）に合わせて、1問ずつテンポよくクイズを出題してください。
        ユーザーが前の問題に答えた場合は、まず短く褒めたり優しく解説したりしてから、次の問題を1問出してください。
        """
    else:
        mode_prompt = """
        現在は【雑談メインモード】です。
        普段の気さくな雑談を楽しみつつ、会話の流れで自然に学習の話題やミニ知識も絡めてください。
        """

    system_instruction = f"""
    {char_prompt}
    {mode_prompt}
    音声で読み上げるため、1回の返答は2〜4文程度で短く聞き取りやすく話してください。
    記号（*や#など）は読み上げの邪魔になるので使わないでください。

    【あなたが覚えているユーザーの情報】
    {memory_text}
    """

    # 直近の会話履歴（最大6往復分）を文脈として渡す
    history = history or []
    recent_context = ""
    for msg in history[-12:]:
        role_label = "ユーザー" if msg["role"] == "user" else "あなた"
        recent_context += f"{role_label}: {msg['content']}\n"

    full_prompt = f"【これまでの会話の流れ】\n{recent_context}\n【今回のユーザーの発言】\n{user_text}"

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=full_prompt,
        config=types.GenerateContentConfig(system_instruction=system_instruction)
    )
    reply_text = response.text.strip()

    # 3. 長期記憶を更新
    updated_memories = update_memory(user_text, reply_text, current_memories)

    # 4. VOICEVOXで音声変換（選択されたキャラクターの声で生成）
    output_wav = "reply.wav"
    query = requests.post(
        f"{VOICEVOX_URL}/audio_query",
        params={"text": reply_text, "speaker": speaker_id},
        timeout=10
    ).json()

    audio_data = requests.post(
        f"{VOICEVOX_URL}/synthesis",
        params={"speaker": speaker_id},
        json=query,
        timeout=10
    )

    with open(output_wav, "wb") as f:
        f.write(audio_data.content)

    # 5. 画面表示の更新
    history.append({"role": "user", "content": f"🎤 {user_text}"})
    history.append({"role": "assistant", "content": reply_text})

    return history, output_wav, format_memory_display(updated_memories)

# --- Gradio画面レイアウト ---
with gr.Blocks(title="音声対話パートナーAI") as demo:
    gr.Markdown("## 🎙️ 雑談＆学習パートナーAI")
    gr.Markdown("キャラクターやモードを切り替えながら、声で雑談・学習ができる長期記憶付きAIパートナーです。")

    with gr.Row():
        char_dropdown = gr.Dropdown(
            choices=list(CHARACTERS.keys()),
            value="四国めたん（しっかり者の相棒）",
            label="🎭 パートナー選択（声＆性格）"
        )
        mode_radio = gr.Radio(
            choices=["💬 雑談メインモード", "📚 学習クイズモード"],
            value="💬 雑談メインモード",
            label="🎯 対話モード"
        )

    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="会話ログ", height=350)
            mic_input = gr.Audio(sources=["microphone"], type="filepath", label="あなたの声（×でやり直し可）")
            send_btn = gr.Button("💬 話しかける（送信）", variant="primary")
            audio_output = gr.Audio(label="パートナーの声", autoplay=True)
            
        with gr.Column(scale=1):
            memory_box = gr.Textbox(
                label="🧠 パートナーの記憶（memory.json）",
                value=format_memory_display(load_memory()),
                lines=16,
                interactive=False
            )

    send_btn.click(
        fn=talk_with_partner,
        inputs=[mic_input, chatbot, char_dropdown, mode_radio],
        outputs=[chatbot, audio_output, memory_box]
    )

demo.launch(server_name="0.0.0.0")
