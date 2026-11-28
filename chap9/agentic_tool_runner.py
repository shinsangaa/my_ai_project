# =====================================================================
# 📌 OpenAI 최신 Function Calling 자율 에이전트 완벽 구현
# =====================================================================
import os
import sys
import json
import datetime
import pytz # 타임존 (세계시간 확인)
from dotenv import load_dotenv
from openai import OpenAI

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── 1. 실제 파이썬 로컬 함수 정의 ──────────────────────────────
def get_current_time(timezone_str: str) -> str:
    """특정 타임존의 현재 시간 반환"""
    try:
        tz = pytz.timezone(timezone_str)
        now = datetime.datetime.now(tz)
        return json.dumps({
            "timezone": timezone_str,
            "current_time": now.strftime("%Y-%m-%d %H:%M:%S")
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"잘못된 타임존입니다: {str(e)}"})

def get_stock_price(ticker: str) -> str:
    """모의 주식 실시간 시세 데이터 반환"""
    mock_db = {
        "NVDA": {"name": "엔비디아", "price": "$138.25", "change": "+3.4%"},
        "AAPL": {"name": "애플", "price": "$232.10", "change": "+0.8%"},
        "005930": {"name": "삼성전자", "price": "61,200원", "change": "-0.5%"}
    }
    ticker_upper = ticker.upper() # (주식코드명은 모두 대문자라서 대문자로 변환)
    data = mock_db.get(ticker_upper, {"error": "지원하지 않는 티커입니다."})
    return json.dumps(data, ensure_ascii=False)

# 함수 이름을 실제 파이썬 함수 객체로 매핑
TOOL_MAP = {
    "get_current_time": get_current_time,
    "get_stock_price": get_stock_price
}

# ── 2. OpenAI Tools 스키마 명세 ────────────────────────────────
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "특정 지역(타임존)의 현재 날짜와 시각을 조회합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone_str": {
                        "type": "string",
                        "description": "올바른 IANA 타임존 문자열 (예: Asia/Seoul, America/New_York, Europe/London)"
                    }
                },
                "required": ["timezone_str"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "주요 기업의 실시간 주식 가격 및 등락률을 조회합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "조회할 주식의 티커 심볼 (예: NVDA, AAPL, 005930)"
                    }
                },
                "required": ["ticker"]
            }
        }
    }
]

# ── 3. 에이전틱 루프 실행 엔진 ────────────────────────────────
def run_agentic_conversation(user_query: str):
    print("=" * 60)
    print(f"👤 사용자 요청: {user_query}")
    print("=" * 60)

    messages = [
        {"role": "system", "content": "당신은 도구를 적재적소에 활용하는 최고 수준의 자율 실행 비서입니다."},
        {"role": "user", "content": user_query}
    ]

    # 1차 호출: 모델에게 질문과 도구 목록 제시
    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.0,
        messages=messages,
        tools=tools,
        tool_choice="auto"  # 모델이 도구 사용 여부를 자율 판단
    )

    response_message = response.choices[0].message
    tool_calls = response_message.tool_calls # (어떤 tool 사용했는지 확인)

    # 모델이 도구를 호출하기로 결정했는지 점검
    if tool_calls:
        print(f"⚙️ 모델이 도구 호출을 결정했습니다! (호출된 도구 개수: {len(tool_calls)}개)")
        messages.append(response_message)  # 1차 응답을 대화에 누적

        for tool_call in tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments) # (json.dump를 풀어줌)
            print(f"  • 도구 실행: [{func_name}] | 전달 인자: {func_args}")

            # 실제 파이썬 함수 실행
            function_to_call = TOOL_MAP.get(func_name)
            if function_to_call:
                tool_output = function_to_call(**func_args) # (json에서 만든 파라미터값 전달)
            else:
                tool_output = json.dumps({"error": "알 수 없는 함수입니다."})

            print(f"  • 실행 결과 반환: {tool_output}")

            # 실행 결과를 tool 역할 메시지로 누적
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": func_name,
                "content": tool_output
            })

        # 2차 호출: 도구 실행 결과를 바탕으로 최종 자연어 답변 도출
        final_response = client.chat.completions.create(
            model="gpt-4o",
            temperature=0.3,
            messages=messages
        )
        final_answer = final_response.choices[0].message.content
        print("-" * 60)
        print("🤖 [AI 최종 종합 답변]:")
        print(final_answer)
        print("=" * 60)
        return final_answer
    else:
        # 도구가 필요 없는 일반 질문인 경우
        print("💬 도구 호출 없이 즉시 답변:")
        print(response_message.content)
        return response_message.content

# ── 실행 검증 ────────────────────────────────────────────────
if __name__ == "__main__":
    # 질문 1: 뉴욕 시간 조회
    run_agentic_conversation("지금 미국 뉴욕은 몇 시인가요?")

    # 질문 2: 주가 조회
    run_agentic_conversation("엔비디아 주가 좀 확인해줄래?")
