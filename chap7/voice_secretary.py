# =====================================================================
# 📌 Whisper + GPT-4o 기반 올인원 스마트 회의록 자동 생성기
# =====================================================================
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

load_dotenv()
client = OpenAI()

def transcribe_audio(audio_path: str) -> str:
    """1단계: Whisper API를 이용한 음성 파일 전사"""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"오디오 파일을 찾을 수 없습니다: {audio_path}")

    file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    print(f"🎙️ 오디오 로드: [{os.path.basename(audio_path)}] (크기: {file_size_mb:.2f} MB)")

    print("👂 Whisper API 음성 텍스트 변환(STT) 진행 중...")
    with open(audio_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language="ko"
        )
    return transcript.text

def generate_meeting_minutes(transcript_text: str, output_path: str = "meeting_minutes.md"):
    """2단계: GPT-4o를 이용한 체계적인 마크다운 회의록 작성"""
    print("🧠 GPT-4o 지능형 서기 가동 중... (회의록 구조화 및 액션 아이템 추출)")

    system_prompt = """당신은 대기업 임원실의 수석 총괄 비서관입니다.
제시된 회의 녹취록을 검토하여 모든 참석자가 한눈에 파악할 수 있는 고품질 공식 회의록을 작성하세요.

반드시 다음 서식을 준수하세요:
# 📋 [공식 회의록] 
## 1. 📌 회의 핵심 개요 (안건 및 3줄 핵심 요약)
## 2. 💬 주요 논의 및 결정 사항 (찬반 의견 및 최종 합의점)
## 3. 🎯 후속 조치 과제 (Action Items)
| 우선순위 | 실행 과제 | 담당자 / 조직 | 완료 목표 기한 |
| :---: | :--- | :---: | :---: |
"""

    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"다음 회의 전사 텍스트를 바탕으로 회의록을 작성하라:\n\n{transcript_text}"}
        ]
    )

    minutes_content = response.choices[0].message.content

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(minutes_content)

    print("=" * 60)
    print(f"🎉 공식 회의록 생성 및 저장 완료: {output_path}")
    print("=" * 60)
    return minutes_content

# ── 실행 검증 ────────────────────────────────────────────────
if __name__ == "__main__":
    # 테스트용 오디오 파일 경로
    sample_audio = r"C:\my_ai_project\chap7\data\lsy_audio_2023_58s.mp3"

    if os.path.exists(sample_audio):
        raw_text = transcribe_audio(sample_audio)
        print("\n📝 [Whisper 전사 본문 미리보기]:")
        print(raw_text[:200] + "...\n")
        # 회의록 생성 함수 호출
        # generate_meeting_minutes(raw_text, "05장_스마트회의록_결과.md")
    else:
        print(f"테스트용 오디오 파일이 경로에 없습니다: {sample_audio}")
