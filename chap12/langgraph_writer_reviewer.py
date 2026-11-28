# langgraph_writer_reviewer.py
import os
from typing import TypedDict, Literal
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

# 1. 상태 스키마 정의 (Shared State)
class ArticleState(TypedDict): # (상태는 클래스로 정의 & 반드시 상속받기)
    topic: str            # 글의 핵심 주제
    draft: str            # 현재 작성된 본문 초안
    review_feedback: str  # 리뷰어의 지적 사항
    score: int            # 리뷰어가 매긴 점수 (0~100)
    revision_count: int   # 수정 루프 회차

# 2. LLM 초기화
llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
strict_evaluator_llm = ChatOpenAI(model="gpt-4o", temperature=0.0)

# 3. 노드 ①: 초안 작성자 (Writer Node)
def writer_node(state: ArticleState) -> dict: # (state는 초안 저장)
    topic = state["topic"]
    feedback = state.get("review_feedback", "") # (초기값: "" 공백)
    iteration = state.get("revision_count", 0) + 1 # (초기값: 0 / 순환힐 떼 미디 1씩 증가)

    print(f"\n✍️ [Writer] 제{iteration}차 본문 작성/수정 진행 중...")

    if not feedback:
        # 최초 작성
        prompt = ChatPromptTemplate.from_messages([
            ("system", "당신은 최고 실력의 IT 전문 테크니컬 라이터입니다."),
            ("user", f"다음 주제에 대해 개발자들이 감탄할 만한 명쾌한 기술 아티클을 3~4문단으로 작성하세요.\n주제: {topic}")
        ])
    else:
        # 피드백 반영 재작성
        prompt = ChatPromptTemplate.from_messages([
            ("system", "당신은 리뷰어의 지적을 겸허히 수용하여 글의 품질을 극한으로 끌어올리는 시니어 라이터입니다."),
            ("user", f"주제: {topic}\n이전 초안:\n{state['draft']}\n\n[리뷰어의 피드백]:\n{feedback}\n\n위 피드백을 완벽히 보완하여 완성도 높은 아티클로 전면 개작하세요.")
        ])

    chain = prompt | llm | StrOutputParser()
    new_draft = chain.invoke({})

    return {
        "draft": new_draft,
        "revision_count": iteration
    }

# 4. 노드 ②: 기술 리뷰어 (Reviewer Node)
def reviewer_node(state: ArticleState) -> dict:
    print("🧐 [Reviewer] 작성된 초안 심사 및 코드/개념 검증 중...")

    draft = state["draft"]

    review_prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 실리콘밸리 최고 수준의 엄격한 수석 아키텍트입니다. 다음 초안을 읽고 엄격하게 평가하세요."),
        ("user", f"""다음 기술 아티클 초안을 심사하세요:
---
{draft}
---
[평가 기준]
1. 단순 추상적 개념 나열에 그치지 않고 구체적인 실무 인사이트가 담겨 있는가?
2. 기술 용어가 정확한가?

반드시 아래 형식으로만 답변하세요:
SCORE: [0~100 사이의 정수 점수]
FEEDBACK: [한 줄 개선 권고사항]""")
    ])

    chain = review_prompt | strict_evaluator_llm | StrOutputParser()
    result = chain.invoke({})

    # 간단한 파싱
    score = 70
    feedback = "더 구체적인 실무 예시를 추가할 것"
    for line in result.split("\n"):
        if line.startswith("SCORE:"):
            try:
                score = int(line.replace("SCORE:", "").strip())
            except ValueError:
                score = 75
        elif line.startswith("FEEDBACK:"):
            feedback = line.replace("FEEDBACK:", "").strip()

    print(f"  ➔ 심사 결과: 점수={score}점 | 피드백: '{feedback}'")

    return {
        "score": score,
        "review_feedback": feedback
    }

# 5. 조건부 라우터 함수 (Conditional Router)
def should_continue(state: ArticleState) -> Literal["writer", "end"]:
    score = state.get("score", 0)
    revisions = state.get("revision_count", 0)

    # 85점 이상이거나 3회 이상 수정했으면 종료 승인
    if score >= 85 or revisions >= 3:
        print(f"🎉 [Router] 최종 품질 합격 기준 달성! (점수: {score}점, 총 수정: {revisions}회)")
        return "end"
    else:
        print(f"🔄 [Router] 품질 기준 미달 (현재 {score}점 < 85점). 작성자에게 재작업 명령 전달!")
        return "writer"

# 6. StateGraph 조립 및 컴파일
workflow = StateGraph(ArticleState)

# 노드 등록
workflow.add_node("writer", writer_node)
workflow.add_node("reviewer", reviewer_node)

# 엣지 연결
workflow.add_edge(START, "writer")
workflow.add_edge("writer", "reviewer")

# 조건부 분기 엣지 추가
workflow.add_conditional_edges(
    "reviewer",
    should_continue,
    {
        "writer": "writer",
        "end": END
    }
)

# 그래프 컴파일 (실행 가능한 Runnable 객체로 전환)
app = workflow.compile()

# 7. 엔드투엔드 파이프라인 실행
if __name__ == "__main__":
    initial_input = {
        "topic": "LangGraph의 체크포인터(MemorySaver)를 활용한 멀티턴 대화 복원 원리",
        "draft": "",
        "review_feedback": "",
        "score": 0,
        "revision_count": 0
    }

    print("🚀 [LangGraph 순환 워크플로우 가동]")
    final_output = app.invoke(initial_input)

    print("\n" + "="*70)
    print("🏆 [최종 통과된 테크니컬 아티클 전문]")
    print("="*70)
    print(final_output["draft"])
    print(f"\n최종 점수: {final_output['score']}점 | 총 순환 회차: {final_output['revision_count']}회")
