# mini_chatdev.py
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 헬퍼 함수: 에이전트 대화 생성
def chat_with_agent(role_name: str, system_prompt: str, user_prompt: str, model="gpt-4o") -> str:
    print(f"\n💬 [{role_name}] 고민 및 검토 중...")
    response = client.chat.completions.create(
        model=model,
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    reply = response.choices[0].message.content
    print(f"[{role_name} 발언 완료]")
    return reply

# 1. 에이전트 페르소나 정의
PROMPTS = {
    "CEO": """당신은 스타트업의 유능한 CEO입니다. 
사용자의 거친 아이디어를 분석하여, 핵심 기능 요구사항(Feature Requirements) 3가지를 명확하게 정의하고 비즈니스 목표를 수립하세요.
답변은 명확하고 간결한 개조식으로 작성하세요.""",

    "CTO": """당신은 냉철한 최고기술책임자(CTO)입니다. 
CEO의 요구사항을 충족하기 위한 파이썬 모듈 구조, 사용할 표준 라이브러리, 데이터 구조 설계도를 작성하세요.
실제 코딩은 하지 말고, 아키텍처와 함수 시그니처 설계만 제시하세요.""",

    "Programmer": """당신은 버그 없는 완벽한 파이썬 코드를 작성하는 수석 개발자(Senior Python Developer)입니다.
CTO의 아키텍처 설계를 바탕으로 바로 실행 가능한 단일 파이썬 파일의 완전한 전체 코드를 작성하세요.
생략(// TODO 등)하지 말고 반드시 모든 로직을 완전하게 구현하세요. 코드 블록(```python ... ```)으로 감싸 출력하세요.""",

    "Reviewer": """당신은 까다로운 수석 코드 리뷰어(Code Reviewer)입니다.
작성된 코드를 엄격히 검토하여, 구문 오류(Syntax Error), 엣지 케이스 처리, 코드 가독성을 분석하고 최종 승인 여부(APPROVED 여부) 및 검토 의견을 제시하세요."""
}

# 2. ChatDev 폭포수 오케스트레이션 파이프라인
def run_chatdev_pipeline(user_idea: str):
    print("=" * 70)
    print(f"🚀 [Mini-ChatDev 가상 소프트웨어 개발사 가동]")
    print(f"🎯 의뢰 과업: '{user_idea}'")
    print("=" * 70)

    # Phase 1: 기획 단계 (CEO)
    print("\n[Phase 1] 제품 기획 및 요구사항 명세")
    ceo_plan = chat_with_agent(
        "CEO (최고경영자)",
        PROMPTS["CEO"],
        f"고객 의뢰 과업: '{user_idea}'. 이에 대한 3대 핵심 기능과 요구 스펙을 정의해 주세요."
    )
    print(f"\n📋 [CEO 기획안]:\n{ceo_plan}\n")

    # Phase 2: 기술 설계 단계 (CTO)
    print("-" * 70)
    print("[Phase 2] 시스템 아키텍처 및 모듈 설계")
    cto_design = chat_with_agent(
        "CTO (기술총괄)",
        PROMPTS["CTO"],
        f"CEO 기획안:\n{ceo_plan}\n\n위 스펙을 단일 파이썬 스크립트로 구현하기 위한 아키텍처와 함수 설계를 작성해 주세요."
    )
    print(f"\n📐 [CTO 아키텍처 설계]:\n{cto_design}\n")

    # Phase 3: 프로그래밍 구현 단계 (Programmer)
    print("-" * 70)
    print("[Phase 3] 풀 소스코드 구현")
    code_output = chat_with_agent(
        "Programmer (수석 개발자)",
        PROMPTS["Programmer"],
        f"CTO 설계안:\n{cto_design}\n\n위 설계에 맞춰 100% 동작하는 완전한 파이썬 코드를 작성해 주세요."
    )
    print(f"\n💻 [Programmer 구현 코드]:\n{code_output}\n")

    # Phase 4: 코드 리뷰 및 품질 검증 단계 (Reviewer)
    print("-" * 70)
    print("[Phase 4] 코드 품질 심사 및 릴리즈 승인")
    review_output = chat_with_agent(
        "Reviewer (수석 리뷰어)",
        PROMPTS["Reviewer"],
        f"검토할 코드:\n{code_output}\n\n위 코드를 분석하고 승인 여부(APPROVED)와 품질 평가를 내려주세요."
    )
    print(f"\n🧐 [Reviewer 심사 결과]:\n{review_output}\n")

    print("=" * 70)
    print("🎉 [Mini-ChatDev 가상 개발 프로젝트 성공적 릴리즈 완료!]")
    print("=" * 70)

if __name__ == "__main__":
    task = "터미널에서 실시간으로 할 일(TODO)을 등록, 완료 체크, 카테고리별 조회할 수 있는 CLI 투두 매니저"
    run_chatdev_pipeline(task)
