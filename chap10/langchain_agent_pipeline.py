# =====================================================================
# 📌 LangChain v0.2+ 최신 표준 LCEL 및 자율 도구 실행 에이전트
# =====================================================================
import os
import sys
from dotenv import load_dotenv

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ── 1. LCEL 기본 체인 실습 (요약 및 전문 컨설팅 체인) ────────────
print("=" * 60)
print("🚀 [1단계] LCEL 파이프 연산자(|) 기반 체인 실행")
print("=" * 60)

prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 {role} 전문가입니다. 질문에 대해 핵심만 2문장으로 답하세요."),
    ("user", "{question}")
])

model = ChatOpenAI(model="gpt-4o", temperature=0.3)
parser = StrOutputParser()

# 체인 합성: Prompt -> Model -> Output Parser
chain = prompt | model | parser

response = chain.invoke({
    "role": "핀테크 보안",
    "question": "API 키를 소스코드에 하드코딩하면 안 되는 핵심 이유는?"
})

print("💡 체인 실행 결과:")
print(response)
print("=" * 60)

# ── 2. @tool 데코레이터를 이용한 에이전트 도구 구축 ────────────
print("\n" + "=" * 60)
print("⚡ [2단계] 도구 바인딩(Tool Binding) 자율 실행 테스트")
print("=" * 60)

@tool
def get_flight_ticket_price(destination: str) -> str:
    """특정 목적지(도시명)의 최저가 왕복 항공권 가격을 실시간 조회합니다."""
    mock_prices = {
        "도쿄": "320,000원 (제주항공, 왕복)",
        "파리": "1,150,000원 (에어프랑스, 왕복)",
        "뉴욕": "1,450,000원 (대한항공, 왕복)"
    }
    return mock_prices.get(destination, f"{destination} 노선은 현재 매진되었습니다.")

tools = [get_flight_ticket_price]

# 모델에 도구 바인딩 (OpenAI Tools 호환)
model_with_tools = model.bind_tools(tools)

# 사용자가 항공권 가격을 묻는 쿼리 전달
user_query = "일본 도쿄 왕복 비행기 표 얼마 정도 해?"
ai_msg = model_with_tools.invoke(user_query)

print("🤖 모델의 도구 호출 결정(tool_calls):")
print(ai_msg.tool_calls)

# 도구 실행 및 결과 확인
for tool_call in ai_msg.tool_calls:
    if tool_call["name"] == "get_flight_ticket_price":
        result = get_flight_ticket_price.invoke(tool_call["args"])
        print(f"✈️ 도구 실행 반환값: {result}")

print("=" * 60)
print("✨ 랭체인 오케스트레이션 파이프라인 검증 완료!")
