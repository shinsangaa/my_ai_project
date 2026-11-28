# rag_enterprise_assistant.py
import os
from dotenv import load_dotenv

# LangChain v0.2+ 최신 표준 임포트
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma

# 1. 환경 변수 로드
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# 2. 기업 사내 규정 원본 데이터 준비 (현업 실무 문서)
company_handbook = """
[당목담글 테크놀로지 2026 임직원 복무 및 복리후생 규정]

제1장 총칙 및 근태
제1조 (시차출퇴근제) 모든 정규직 임직원은 오전 8시부터 11시 사이에 자유롭게 출근하여 8시간을 근무한 후 퇴근할 수 있는 자율 시차출퇴근제를 적용한다.
제2조 (원격근무) 주 2회에 한하여 사전 부서장 승인 하에 재택근무가 가능하다. 단, 신규 입사자의 온보딩 기간(입사 후 3개월)에는 주 1회로 제한된다.

제2장 여비교통비 및 출장 규정
제10조 (국내 출장 숙박비) 국내 출장 시 숙박비는 1박당 실비 최대 12만 원 한도로 실비 정산한다. 서울/제주 지역은 최대 15만 원까지 인정한다.
제11조 (일비 및 식대) 출장 기간 중 일비는 1일 3만 원, 식대는 1일 3식 기준 최대 4만 원(영수증 증빙 필수)을 지원한다.

제3장 교육 및 자기계발 지원
제20조 (도서구입비) 업무 및 AI/기술 역량 강화를 위한 도서 구입비는 월 10만 원 한도 내에서 100% 법인카드로 지원된다.
제21조 (자격증 및 컨퍼런스) 글로벌 IT 컨퍼런스 참가비 및 클라우드/AI 공인 자격증 응시료는 연간 최대 200만 원까지 회사에서 전액 지원한다.
"""

# 3. 문서 객체 생성 및 청킹 (RecursiveCharacterTextSplitter)
print("📦 [1단계] 문서 청킹 및 임베딩 준비 중...")
raw_docs = [Document(page_content=company_handbook, metadata={"source": "2026_취업규칙_v1.2"})]

# 문맥을 보존하기 위해 chunk_size=300, chunk_overlap=50 설정
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)
split_docs = splitter.split_documents(raw_docs)
print(f"  ➔ 총 {len(split_docs)}개의 정밀 청크로 분할 완료!")

# 4. 임베딩 모델 및 Chroma 인메모리 벡터 DB 구축
print("🔍 [2단계] OpenAI 임베딩 및 ChromaDB 인덱싱...")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    collection_name="company_rules"
)

# 유사도 검색기(Retriever) 생성: 상위 2개 청크 추출
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 5. RAG 전용 프롬프트 템플릿 설계 (환각 방지 앵커링)
rag_prompt_template = """당신은 당목담글 테크놀로지의 공식 사내 인사 규정 안내 AI 비서입니다.
아래 제공된 [사내 규정 발췌문]을 바탕으로만 정확하고 친절하게 답변하세요.
제공된 규정에 명시되지 않은 내용은 상상해서 답하지 말고, '해당 사항은 사내 규정에 명시되어 있지 않으므로 인사팀에 직접 문의하시기 바랍니다'라고 솔직하게 안내하세요.

[사내 규정 발췌문]:
{context}

질문: {question}

공식 답변:"""

prompt = ChatPromptTemplate.from_template(rag_prompt_template)
llm = ChatOpenAI(model="gpt-4o", temperature=0.0)

# 검색된 다중 문서들을 하나의 텍스트로 합치는 헬퍼 함수
def format_docs(docs):
    return "\n\n".join(f"[{doc.metadata.get('source', '문서')}]: {doc.page_content}" for doc in docs)

# 6. LCEL 기반 선언적 RAG 파이프라인 조립
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 7. 질의응답 실전 테스트
test_questions = [
    "제주도로 출장 갈 때 1박당 호텔 숙박비는 얼마까지 지원되나요?",
    "입사한 지 한 달 된 신입사원인데 이번 주에 재택근무를 2번 할 수 있나요?",
    "회사에서 대학원 등록금도 전액 지원해 주나요?"  # 규정에 없는 내용 (환각 방지 테스트)
]

print("\n🚀 [3단계] RAG 챗봇 질의응답 실행\n" + "="*60)
for q in test_questions:
    print(f"\n🙋 질문: {q}")
    response = rag_chain.invoke(q)
    print(f"🤖 AI 비서 답변:\n{response}")
    print("-" * 60)
